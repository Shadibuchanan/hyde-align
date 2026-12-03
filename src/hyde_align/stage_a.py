import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
from collections import Counter
from pathlib import Path
from time import perf_counter
from .artifacts import write_jsonl
from .utils import check_config, get, latency, post, read_jsonl
PRICE_PER_MILLION_INPUT_TOKENS = 0.042
CHECKS = {'entities': 'Do the entities mentioned in the question stay the same in the passage, without swapping any of them out? Just check the match, not whether the facts are right.', 'comparison': 'If the question compares things, does the passage compare the same things on the same point? If there is no comparison, this check passes. Do not fact-check the passage.', 'restrictions': 'Does the passage keep the limits in the question, like dates, numbers, negatives, first, only, or most? If the question has no limits, this passes. Ignore whether the facts are correct.', 'conditions': 'If the question mentions a dataset, split, model, setting, or metric, does the passage keep those details? If none are mentioned, this passes. Do not judge factual accuracy.', 'addresses': 'Does the passage give the kind of answer the question is looking for? Do not check whether the answer is actually true.'}
REQUIREMENTS = ['entities', 'comparison', 'restrictions', 'conditions']

def judge(url, headers, model, question, passage, attempts):
    payload = {'model': model, 'state': {'question': question, 'passage': passage}, 'questions': {name: {'type': 'noul', 'instructions': text} for name, text in CHECKS.items()}}
    clock_start = perf_counter()
    for try_number in range(1, attempts + 1):
        try:
            return {'response': post(url + '/systemone', payload, headers, timeout=120), 'attempts': try_number, 'seconds': perf_counter() - clock_start}
        except urllib.error.HTTPError as error:
            error_details = f"HTTP {error.code}: {error.read().decode('utf-8', 'replace')[:300]}"
            if error.code not in (429, 529):
                break
        except OSError as error:
            error_details = repr(error)
        if try_number < attempts:
            time.sleep(2 ** try_number)
    return {'error': error_details, 'attempts': try_number, 'seconds': perf_counter() - clock_start}

def main(argv=None):
    cli = argparse.ArgumentParser(description='Run the first Stage A Jev checks on saved HyDE passages.')
    cli.add_argument('--hyde', required=True, type=Path, help='folder with hyde.jsonl and hyde_config.json')
    cli.add_argument('--output', required=True, type=Path)
    cli.add_argument('--model', default='jev-1.14.0')
    cli.add_argument('--url', default='https://api.typesafe.ai/v1')
    cli.add_argument('--violation', type=float, default=0.3)
    cli.add_argument('--accept', type=float, default=0.7)
    cli.add_argument('--attempts', type=int, default=5)
    options = cli.parse_args(argv)
    api_key = os.environ.get('TYPESAFE_API_KEY') or sys.exit('set TYPESAFE_API_KEY before running this')
    headers = {'Authorization': f'Bearer {api_key}'}
    available_models = get(options.url + '/models', headers)
    options.output.mkdir(parents=True, exist_ok=True)
    (options.output / 'models.json').write_text(json.dumps(available_models, indent=2), encoding='utf-8')
    generation_rows = read_jsonl(options.hyde / 'hyde.jsonl')
    generation_settings = json.loads((options.hyde / 'hyde_config.json').read_text(encoding='utf-8'))
    judge_settings = {'model': options.model, 'url': options.url, 'checks': CHECKS, 'requirement_checks': REQUIREMENTS, 'state': {'question': 'the question from the dataset', 'passage': 'one passage saved in the HyDE cache'}, 'violation_at_or_below': options.violation, 'uncertain_below': options.accept, 'attempts': options.attempts, 'retry': 'retry 429, 529, and connection errors, doubling the wait each time', 'selection': 'drop a passage if any required check is at or below the cutoff; keep the others; use the original question if none are left', 'price_per_million_input_tokens': PRICE_PER_MILLION_INPUT_TOKENS, 'hyde': generation_settings}
    check_config(options.output / 'stage_a_config.json', judge_settings)
    results_file = options.output / 'judgments.jsonl'
    completed_pairs = {(record['question_id'], record['passage_index']) for record in read_jsonl(results_file) if 'response' in record}
    with results_file.open('a', encoding='utf-8') as writer:
        for record in generation_rows:
            for passage_position, passage in enumerate(record['passages']):
                if (record['question_id'], passage_position) in completed_pairs or not passage.strip():
                    continue
                judgment_result = judge(options.url, headers, options.model, record['question'], passage, options.attempts)
                writer.write(json.dumps({'question_id': record['question_id'], 'passage_index': passage_position, **judgment_result}, ensure_ascii=False) + '\n')
                writer.flush()
    saved_history = read_jsonl(results_file)
    judgment_lookup = {(record['question_id'], record['passage_index']): record for record in saved_history}
    outcomes, filtered_rows, check_values = ([], [], {name: [] for name in CHECKS})
    for record in generation_rows:
        retained_passages = []
        for passage_position, passage in enumerate(record['passages']):
            assessment = judgment_lookup.get((record['question_id'], passage_position))
            if assessment is None:
                continue
            outcome = {'question_id': record['question_id'], 'passage_index': passage_position}
            if 'error' in assessment:
                outcome.update({'decision': 'kept_unjudged', 'error': assessment['error']})
            else:
                measured_scores = {name: assessment['response']['answers'][name]['noul'] for name in CHECKS}
                for name, value in measured_scores.items():
                    check_values[name].append(value)
                rejected_checks = [name for name in REQUIREMENTS if measured_scores[name] <= options.violation]
                borderline_checks = [name for name in REQUIREMENTS if options.violation < measured_scores[name] < options.accept]
                decision_name = 'dropped' if rejected_checks else 'kept_uncertain' if borderline_checks else 'kept'
                outcome.update({'decision': decision_name, 'nouls': measured_scores, 'violations': rejected_checks, 'uncertain': borderline_checks})
            if outcome['decision'] != 'dropped':
                retained_passages.append(passage)
            outcomes.append(outcome)
        filtered_rows.append({'question_id': record['question_id'], 'question': record['question'], 'passages': retained_passages})
    write_jsonl(options.output / 'decisions.jsonl', outcomes)
    write_jsonl(options.output / 'hyde.jsonl', filtered_rows)
    (options.output / 'hyde_config.json').write_text(json.dumps({**generation_settings, 'stage_a': judge_settings}, indent=2), encoding='utf-8')
    successful_calls = [record for record in judgment_lookup.values() if 'response' in record]
    total_input_tokens = sum((record['response']['usage']['input_tokens'] for record in successful_calls))
    report = {'model_requested': options.model, 'models_answered': sorted({record['response']['model'] for record in successful_calls}), 'questions': len(generation_rows), 'passages_judged': len(successful_calls), 'passages_unjudged': len(judgment_lookup) - len(successful_calls), 'failed_calls': sum(('error' in record for record in saved_history)), 'retried_calls': sum((record['attempts'] > 1 for record in saved_history)), 'decisions': dict(Counter((record['decision'] for record in outcomes))), 'questions_using_question_fallback': sum((not record['passages'] for record in filtered_rows)), 'mean_noul': {name: statistics.mean(measured_scores) for name, measured_scores in check_values.items() if measured_scores}, 'at_or_below_violation': {name: sum((value <= options.violation for value in measured_scores)) for name, measured_scores in check_values.items()}, 'uncertain': {name: sum((options.violation < value < options.accept for value in measured_scores)) for name, measured_scores in check_values.items()}, 'input_tokens': total_input_tokens, 'output_tokens': sum((record['response']['usage']['output_tokens'] for record in successful_calls)), 'cost_usd': total_input_tokens * PRICE_PER_MILLION_INPUT_TOKENS / 1000000, **latency((record['seconds'] for record in saved_history))}
    (options.output / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
if __name__ == '__main__':
    main()
