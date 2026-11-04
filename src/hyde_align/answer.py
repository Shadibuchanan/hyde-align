import argparse
import json
import re
import statistics
import string
from collections import Counter
from pathlib import Path
from time import perf_counter
from .hyde import GEMMA, GEMMA_REVISION
from .utils import check_config, get, latency, load_selected, post, read_jsonl
PROMPTS = {'musique': 'Answer using just the paragraphs below. Keep it short. In citations, put the labels of the paragraphs that back up your answer. If they do not give enough information to answer, set insufficient to true.\n\n{context}\n\nQuestion: {question}', 'qasper': 'Answer using just the paragraphs below. Keep it short, and for yes/no questions say Yes or No. In citations, put the labels of the paragraphs that back up your answer. If they do not give enough information to answer, set insufficient to true.\n\n{context}\n\nQuestion: {question}'}
SCHEMA = {'type': 'object', 'properties': {'answer': {'type': 'string'}, 'citations': {'type': 'array', 'items': {'type': 'string'}}, 'insufficient': {'type': 'boolean'}}, 'required': ['answer', 'citations', 'insufficient']}

def normalize(text):
    text = ''.join((ch for ch in text.lower() if ch not in string.punctuation))
    text = re.sub('\\b(a|an|the)\\b', ' ', text)
    return ' '.join(text.split())

def token_f1(prediction, reference):
    predicted, gold = (normalize(prediction).split(), normalize(reference).split())
    common = sum((Counter(predicted) & Counter(gold)).values())
    if common == 0:
        return 0.0
    precision, recall = (common / len(predicted), common / len(gold))
    return 2 * precision * recall / (precision + recall)

def scores(rows):
    return {'questions': len(rows), 'f1': statistics.mean((row['f1'] for row in rows)), 'exact_match': statistics.mean((row['exact_match'] for row in rows))}

def main(argv=None):
    cli = argparse.ArgumentParser(description='Answer questions from the top retrieved paragraphs and check the scores.')
    cli.add_argument('--run', required=True, type=Path)
    cli.add_argument('--output', required=True, type=Path)
    cli.add_argument('--url', default='http://127.0.0.1:8000')
    cli.add_argument('--model', default=GEMMA)
    cli.add_argument('--revision', default=GEMMA_REVISION)
    cli.add_argument('--max-paragraphs', type=int, default=10)
    cli.add_argument('--token-budget', type=int, default=4096)
    cli.add_argument('--max-tokens', type=int, default=256)
    options = cli.parse_args(argv)
    replay_info = json.loads((options.run / 'reproduce.json').read_text(encoding='utf-8'))
    dataset_name = replay_info.get('benchmark', 'musique')
    group_field = 'answer_type' if dataset_name == 'qasper' else 'hop'
    records_by_id = {row['id']: row for row in load_selected(dataset_name, replay_info['input_path'], options.run / 'manifest.json')}
    candidates_by_id = {(row['question_id'], row['idx']): row for row in read_jsonl(options.run / 'candidates.jsonl')}
    retrieved_rows = read_jsonl(options.run / 'rankings.jsonl')
    method_names = list(dict.fromkeys((row['method'] for row in retrieved_rows)))
    run_settings = {'run': str(options.run.resolve()), 'run_config_sha256': retrieved_rows[0]['config_sha256'], 'benchmark': dataset_name, 'model': options.model, 'revision': options.revision, 'vllm_version': get(options.url + '/version')['version'], 'prompt': PROMPTS[dataset_name], 'schema': SCHEMA, 'temperature': 0, 'max_tokens': options.max_tokens, 'max_paragraphs': options.max_paragraphs, 'token_budget': options.token_budget, 'packing': 'go through the paragraphs in rank order and stop when the next one will not fit in the token budget', 'hypothetical_passages_in_context': False, 'scoring': 'use SQuAD normalization, score against all references and take the best F1 and exact match, with insufficient answers counted as empty'}
    options.output.mkdir(parents=True, exist_ok=True)
    check_config(options.output / 'answer_config.json', run_settings)
    for method_name in method_names:
        destination = options.output / f'{method_name}.jsonl'
        completed_ids = {row['question_id'] for row in read_jsonl(destination)}
        with destination.open('a', encoding='utf-8') as writer:
            for retrieval_row in retrieved_rows:
                if retrieval_row['method'] != method_name or retrieval_row['question_id'] in completed_ids:
                    continue
                row = records_by_id[retrieval_row['question_id']]
                source_details, passage_blocks, token_total = ([], [], 0)
                for position, ranked_item in enumerate(retrieval_row['ranking'][:options.max_paragraphs], 1):
                    source_record = candidates_by_id[row['id'], ranked_item['idx']]
                    passage_block = f"[P{len(passage_blocks) + 1}] {source_record['title'] or ''}\n{source_record['text']}"
                    block_tokens = post(options.url + '/tokenize', {'model': options.model, 'prompt': passage_block, 'add_special_tokens': False})['count']
                    if token_total + block_tokens > options.token_budget:
                        break
                    token_total += block_tokens
                    passage_blocks.append(passage_block)
                    source_details.append({'label': f'P{len(passage_blocks)}', 'rank': position, 'paragraph_id': source_record['paragraph_id'], 'document': row.get('paper_id', source_record['title']), 'title': source_record['title'], 'text': source_record['text']})
                clock_start = perf_counter()
                completion = post(options.url + '/v1/chat/completions', {'model': options.model, 'temperature': 0, 'max_tokens': options.max_tokens, 'messages': [{'role': 'user', 'content': PROMPTS[dataset_name].format(context='\n\n'.join(passage_blocks), question=row['question'])}], 'response_format': {'type': 'json_schema', 'json_schema': {'name': 'answer', 'schema': SCHEMA}}})
                elapsed = perf_counter() - clock_start
                raw_answer = completion['choices'][0]['message']['content']
                try:
                    parsed_answer = json.loads(raw_answer)
                except ValueError:
                    parsed_answer = {'answer': '', 'citations': [], 'insufficient': True}
                label_index = {paragraph['label']: paragraph for paragraph in source_details}
                citation_labels = [str(label).strip().strip('[]').upper() for label in parsed_answer['citations']]
                prediction = '' if parsed_answer['insufficient'] else parsed_answer['answer']
                gold_answers = [row['answer'], *row['answer_aliases']] if dataset_name == 'musique' else row['answers']
                writer.write(json.dumps({'question_id': row['id'], 'method': method_name, group_field: row['answer_type'] if dataset_name == 'qasper' else len(row['question_decomposition']), 'question': row['question'], 'answer': parsed_answer['answer'], 'insufficient': parsed_answer['insufficient'], 'prediction': prediction, 'references': gold_answers, 'f1': max((token_f1(prediction, reference) for reference in gold_answers)), 'exact_match': max((float(normalize(prediction) == normalize(reference)) for reference in gold_answers)), 'citations': [label_index[label] for label in citation_labels if label in label_index], 'invalid_citations': [label for label in citation_labels if label not in label_index], 'context': [{name: value for name, value in paragraph.items() if name != 'text'} for paragraph in source_details], 'context_tokens': token_total, 'raw_output': raw_answer, 'finish_reason': completion['choices'][0]['finish_reason'], 'prompt_tokens': completion['usage']['prompt_tokens'], 'completion_tokens': completion['usage']['completion_tokens'], 'seconds': elapsed}, ensure_ascii=False) + '\n')
                writer.flush()
    report = {}
    for method_name in method_names:
        rows = read_jsonl(options.output / f'{method_name}.jsonl')
        report[method_name] = {**scores(rows), 'insufficient': statistics.mean((row['insufficient'] for row in rows)), 'with_valid_citation': statistics.mean((bool(row['citations']) for row in rows)), 'context_paragraphs': statistics.mean((len(row['context']) for row in rows)), 'stopped_at_max_tokens': sum((row['finish_reason'] == 'length' for row in rows)), 'prompt_tokens': sum((row['prompt_tokens'] for row in rows)), 'completion_tokens': sum((row['completion_tokens'] for row in rows)), **latency((row['seconds'] for row in rows)), 'per_' + group_field: {str(group): scores([row for row in rows if row[group_field] == group]) for group in sorted({row[group_field] for row in rows})}}
    (options.output / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
if __name__ == '__main__':
    main()
