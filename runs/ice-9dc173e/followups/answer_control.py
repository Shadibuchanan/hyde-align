"""Paired answer and gold-support controls. Uses only the local vLLM endpoint."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics
import string
import subprocess
import time
from urllib.request import Request, urlopen

PIN = '9dc173e6c73febdfb0e7d18483685bfad68041a2'
CANONICAL_SHA256 = 'b01f2e723726dc7c41b24befc8e8d1d4268ffde61e1f5a808e9f5547bdd50504'


def canonical(root):
    archived = Path(__file__).with_name('canonical_answer_9dc173e.py.txt')
    if archived.exists():
        source = archived.read_text(encoding='utf-8')
    else:
        source = subprocess.check_output(['git', 'show', PIN + ':src/hyde_align/answer.py'], cwd=root).decode()
    source = source.replace('\r\n', '\n')
    if sha(source) != CANONICAL_SHA256:
        raise ValueError('canonical answer.py source digest differs')
    tree = ast.parse(source)
    selected = [n for n in tree.body if
                isinstance(n, ast.FunctionDef) and n.name in ('normalize', 'token_f1') or
                isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ('PROMPTS', 'SCHEMA') for t in n.targets)]
    scope = dict(Counter=Counter, re=re, string=string)
    exec(compile(ast.Module(body=selected, type_ignores=[]), '<canonical-answer>', 'exec'), scope)
    return scope, sha(source)


def sha(value):
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False))


def read(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def indexed(rows, method=None):
    result = {}
    for row in rows:
        if method is not None and row.get('method') != method:
            continue
        qid = row['question_id']
        if qid in result:
            raise ValueError('duplicate question ' + qid)
        result[qid] = row
    return result


def api(url, payload=None):
    request = Request(url, data=None if payload is None else json.dumps(payload).encode(),
                      headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=300) as response:
        return json.load(response)


def block(source, label):
    return f"[{label}] {source['title'] or ''}\n{source['text']}"


def context_bytes(context):
    return '\n\n'.join(block(p, 'P' + str(i)) for i, p in enumerate(context, 1))


def pack(ranking, candidates, config, count, paper=None):
    context, total = [], 0
    for position, item in enumerate(ranking[:config['max_paragraphs']], 1):
        source = candidates[item['idx']]
        if source['paragraph_id'] != item['paragraph_id']:
            raise ValueError('ranking paragraph identity mismatch')
        label = 'P' + str(len(context) + 1)
        tokens = count(block(source, label))
        if total + tokens > config['token_budget']:
            break
        total += tokens
        context.append(dict(label=label, rank=position, paragraph_id=source['paragraph_id'],
                            document=paper or source['title'], title=source['title'], text=source['text']))
    return context, total


def parse_output(raw):
    try:
        parsed = json.loads(raw)
        valid = (isinstance(parsed, dict) and isinstance(parsed.get('answer'), str)
                 and isinstance(parsed.get('citations'), list)
                 and isinstance(parsed.get('insufficient'), bool))
    except (ValueError, TypeError):
        valid = False
    if not valid:
        return {'answer': '', 'citations': [], 'insufficient': True}, True
    return parsed, False


def score(prediction, references, code):
    return dict(f1=max(code['token_f1'](prediction, r) for r in references),
                exact_match=max(float(code['normalize'](prediction) == code['normalize'](r)) for r in references))


def generate(question, context, tokens, saved, config, code, url):
    prompt = config['prompt'].format(context=context_bytes(context), question=question)
    start = time.perf_counter()
    completion = api(url + '/v1/chat/completions', dict(
        model=config['model'], temperature=config['temperature'], max_tokens=config['max_tokens'],
        messages=[{'role': 'user', 'content': prompt}],
        response_format={'type': 'json_schema', 'json_schema': {'name': 'answer', 'schema': config['schema']}}))
    choice = completion['choices'][0]
    raw = choice['message']['content']
    parsed, invalid = parse_output(raw)
    prediction = '' if parsed['insufficient'] else parsed['answer']
    labels = [str(label).strip().strip('[]').upper() for label in parsed['citations']]
    by_label = {p['label']: p for p in context}
    return dict(question=question, answer=parsed['answer'], insufficient=parsed['insufficient'],
                prediction=prediction, references=saved['references'], **score(prediction, saved['references'], code),
                citations=[by_label[l] for l in labels if l in by_label],
                invalid_citations=[l for l in labels if l not in by_label], invalid_json=invalid,
                context=context, context_tokens=tokens, raw_output=raw,
                finish_reason=choice['finish_reason'], prompt_tokens=completion['usage']['prompt_tokens'],
                completion_tokens=completion['usage']['completion_tokens'], seconds=time.perf_counter() - start,
                completion=completion)


def load_dataset(root, dataset, code):
    raw_dir = root / 'runs' / (dataset + '-comparison-7417094')
    comparison = root / 'runs' / ('full-' + dataset + '-comparison.json')
    info = json.loads(comparison.read_text())
    filtered_dir = root / info['filtered_run']
    answer_dir = root / 'runs' / (dataset + '-answers')
    paths = [comparison, answer_dir / 'answer_config.json', answer_dir / 'hyde.jsonl',
             raw_dir / 'questions.jsonl', raw_dir / 'rankings.jsonl', raw_dir / 'per_question.jsonl',
             raw_dir / 'candidates.jsonl', filtered_dir / 'rankings.jsonl', filtered_dir / 'per_question.jsonl']
    config = json.loads(paths[1].read_text())
    if config['prompt'] != code['PROMPTS'][dataset] or config['schema'] != code['SCHEMA']:
        raise ValueError('saved prompt/schema differ from canonical code')
    if config['temperature'] != 0 or config['benchmark'] != dataset:
        raise ValueError('unexpected saved generation settings')
    if config['model'] != 'google/gemma-3-4b-it' or config['revision'] != '093f9f388b31de276ce2de164bdc2081324b9767':
        raise ValueError('saved model/revision differ from pinned Gemma')
    saved = indexed(read(paths[2]))
    questions = indexed(read(paths[3]))
    raw = indexed(read(paths[4]), 'hyde')
    gold = indexed(read(paths[5]), 'hyde')
    filtered = indexed(read(paths[7]), 'hyde')
    filtered_gold = indexed(read(paths[8]), 'hyde')
    for name, rows in [('questions', questions), ('raw', raw), ('gold', gold), ('filtered', filtered), ('filtered_gold', filtered_gold)]:
        if set(rows) != set(saved):
            raise ValueError('question cohort differs for ' + name)
    candidates = {qid: {} for qid in saved}
    for row in read(paths[6]):
        if row['question_id'] not in candidates:
            continue
        if sha(row['text']) != row['text_sha256']:
            raise ValueError('candidate text digest mismatch')
        bucket = candidates[row['question_id']]
        if row['idx'] in bucket:
            raise ValueError('duplicate candidate')
        bucket[row['idx']] = row
    plans = []
    for qid, answer in saved.items():
        if answer['question'] != questions[qid]['question'] or not answer['references']:
            raise ValueError('saved answer question/references mismatch')
        if any(p['label'] != 'P' + str(i) for i, p in enumerate(answer['context'], 1)):
            raise ValueError('saved raw paragraph labels differ from canonical packing')
        expected_scores = score(answer['prediction'], answer['references'], code)
        if any(abs(answer[k] - v) > 1e-12 for k, v in expected_scores.items()):
            raise ValueError('saved answer scores differ from canonical scoring')
        if raw[qid]['config_sha256'] != config['run_config_sha256']:
            raise ValueError('raw answer retrieval config mismatch')
        for field in ('manifest_sha256', 'input_sha256'):
            if raw[qid][field] != filtered[qid][field]:
                raise ValueError('raw/filtered source mismatch ' + field)
        sets = gold[qid].get('gold_sets') if dataset == 'qasper' else [gold[qid]['gold_support_idxs']]
        if sets != (filtered_gold[qid].get('gold_sets') if dataset == 'qasper' else [filtered_gold[qid]['gold_support_idxs']]):
            raise ValueError('gold support mismatch')
        if not sets or not sets[0]:
            raise ValueError('empty gold support')
        chosen = sorted(set(sets[0]))
        ranking = [dict(idx=i, paragraph_id=candidates[qid][i]['paragraph_id']) for i in chosen]
        plans.append(dict(question_id=qid, question=questions[qid]['question'], raw=raw[qid]['ranking'],
                          filtered=filtered[qid]['ranking'], gold=ranking, gold_sets=sets,
                          gold_selected_idxs=chosen))
    full_raw = root / info['raw_run'] / 'rankings.jsonl'
    if full_raw.exists():
        full = indexed(read(full_raw), 'hyde')
        if set(full) != set(raw) or any([x['paragraph_id'] for x in full[q]['ranking'][:10]] !=
                                      [x['paragraph_id'] for x in raw[q]['ranking'][:10]] for q in raw):
            raise ValueError('full-comparison raw top ten differ from answer raw')
        paths.append(full_raw)
    return config, saved, candidates, plans, dict(
        files={str(p.relative_to(root)): sha(p.read_bytes()) for p in paths},
        full_comparison_raw_verified=full_raw.exists(),
        full_comparison_raw_declared=info['raw_run'],
        gold_policy='QASPER first eligible annotation in dataset order, unique idx ascending; MuSiQue all support idx ascending. No reference answers in prompts.')


def summarize(rows):
    arms = {}
    for arm in ('raw', 'filtered', 'gold'):
        selected = [r for r in rows if r['arm'] == arm]
        if selected:
            arms[arm] = dict(questions=len(selected), **{
                field: statistics.mean(float(r[field]) for r in selected)
                for field in ('f1', 'exact_match', 'insufficient')},
                stopped_at_max_tokens=sum(r['finish_reason'] == 'length' for r in selected),
                invalid_json=sum(r['invalid_json'] for r in selected),
                reused=sum(r['origin'] != 'generated' for r in selected))
    pairs = {}
    by = {(r['question_id'], r['arm']): r for r in rows}
    for arm in ('filtered', 'gold'):
        paired = [(by[qid, 'raw'], row) for (qid, name), row in by.items()
                  if name == arm and (qid, 'raw') in by]
        if paired:
            pairs[arm + '_vs_raw'] = dict(questions=len(paired),
                em_gains=[b['question_id'] for a, b in paired if b['exact_match'] > a['exact_match']],
                em_losses=[b['question_id'] for a, b in paired if b['exact_match'] < a['exact_match']],
                f1_delta=statistics.mean(b['f1'] - a['f1'] for a, b in paired),
                em_delta=statistics.mean(b['exact_match'] - a['exact_match'] for a, b in paired),
                abstention_delta=statistics.mean(int(b['insufficient']) - int(a['insufficient']) for a, b in paired),
                changed_contexts=sum(a['context_sha256'] != b['context_sha256'] for a, b in paired))
    repeats = [r for r in rows if r['arm'] == 'raw' and r['origin'] == 'generated']
    drift = dict(questions=len(repeats))
    if repeats:
        drift.update(f1_delta=statistics.mean(r['f1'] - r['saved_raw_scores']['f1'] for r in repeats),
                     em_gains=[r['question_id'] for r in repeats if r['exact_match'] > r['saved_raw_scores']['exact_match']],
                     em_losses=[r['question_id'] for r in repeats if r['exact_match'] < r['saved_raw_scores']['exact_match']],
                     abstention_changes=sum(r['insufficient'] != r['saved_raw_scores']['insufficient'] for r in repeats))
    return dict(arms=arms, paired=pairs, fresh_raw_vs_saved_raw=drift,
                gold_context_incomplete=sum(r.get('gold_support_complete_in_context') is False for r in rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--datasets', nargs='+', choices=['musique', 'qasper'], default=['musique', 'qasper'])
    parser.add_argument('--raw-mode', choices=['saved', 'repeat-changed', 'repeat-all'], default='repeat-changed')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--server-config', type=Path)
    args = parser.parse_args(argv)
    code, code_sha = canonical(args.root)
    server = None
    if not args.prepare_only:
        models = api(args.url + '/v1/models')
        server = dict(version=api(args.url + '/version'), models={'data': [
            {key: model.get(key) for key in ('id', 'root', 'parent', 'max_model_len')}
            for model in models['data']]})
    server_details = None if args.server_config is None else args.server_config.read_text()
    for dataset in args.datasets:
        config, saved, candidates, plans, provenance = load_dataset(args.root, dataset, code)
        if server is not None:
            if server['version']['version'] != config['vllm_version']:
                raise ValueError('vLLM version differs from saved generation')
            if config['model'] not in {m['id'] for m in server['models']['data']}:
                raise ValueError('served model differs from saved generation')
        output = args.output / dataset
        output.mkdir(parents=True, exist_ok=True)
        settings = dict(dataset=dataset, answer_config=config, source=provenance, canonical_commit=PIN,
                        canonical_source_sha256=code_sha, raw_mode=args.raw_mode, server=server,
                        server_config=server_details,
                        hardware_caveat='Saved answers may differ on repeated generation across hardware or engine launch flags. Version/model API checks do not prove revision/flags. Record the canonical server launch in --server-config.')
        if args.prepare_only:
            (output / 'preparation.json').write_text(json.dumps(dict(settings=settings, questions=len(plans), plans=plans), indent=2))
            print(dataset, 'prepared', len(plans), 'questions; packing requires live tokenizer')
            continue
        config_path = output / 'control_config.json'
        if config_path.exists() and json.loads(config_path.read_text()) != settings:
            raise ValueError('resume config differs; select a new output directory')
        config_path.write_text(json.dumps(settings, indent=2))
        destination = output / 'answers.jsonl'
        if destination.exists():
            content = destination.read_bytes()
            if content and not content.endswith(b'\n'):
                # Only a final uncommitted append can be discarded after interruption.
                destination.write_bytes(content[:content.rfind(b'\n') + 1])
        completed = read(destination) if destination.exists() else []
        done = {(r['question_id'], r['arm']): r for r in completed}
        if len(done) != len(completed):
            raise ValueError('duplicate completed arm')
        counts = {}
        def count(text):
            if text not in counts:
                counts[text] = api(args.url + '/tokenize', {'model': config['model'], 'prompt': text, 'add_special_tokens': False})['count']
            return counts[text]
        with destination.open('a', encoding='utf-8') as writer:
            for plan in plans:
                qid = plan['question_id']
                old = saved[qid]
                paper = old['context'][0]['document'] if dataset == 'qasper' and old['context'] else None
                packed = {arm: pack(plan[arm], candidates[qid], config, count, paper) for arm in ('raw', 'filtered', 'gold')}
                raw_context, raw_tokens = packed['raw']
                if context_bytes(raw_context) != context_bytes(old['context']) or [p['paragraph_id'] for p in raw_context] != [p['paragraph_id'] for p in old['context']] or raw_tokens != old['context_tokens']:
                    raise ValueError('saved raw packed bytes/order/token count mismatch for ' + qid)
                changed = context_bytes(packed['filtered'][0]) != context_bytes(raw_context)
                for arm in ('raw', 'filtered', 'gold'):
                    context, tokens = packed[arm]
                    context_sha = sha(context_bytes(context))
                    if (qid, arm) in done:
                        if done[qid, arm]['context_sha256'] != context_sha or done[qid, arm]['source_plan_sha256'] != digest(plan):
                            raise ValueError('resumed context differs')
                        continue
                    repeat = args.raw_mode == 'repeat-all' or (args.raw_mode == 'repeat-changed' and changed)
                    reuse = arm in ('raw', 'filtered') and not repeat and context_bytes(context) == context_bytes(raw_context)
                    if arm == 'raw' and args.raw_mode == 'saved':
                        reuse = True
                    if reuse:
                        result = dict(old)
                        result['invalid_json'] = parse_output(old['raw_output'])[1]
                        result['origin'] = 'saved_raw_exact_context'
                    elif arm == 'filtered' and context_bytes(context) == context_bytes(raw_context) and (qid, 'raw') in done:
                        result = dict(done[qid, 'raw'])
                        result['origin'] = 'same_prompt_raw_arm'
                    else:
                        result = generate(plan['question'], context, tokens, old, config, code, args.url)
                        result['origin'] = 'generated'
                    result.update(question_id=qid, arm=arm, context_sha256=context_sha,
                                  prompt_sha256=sha(config['prompt'].format(context=context_bytes(context), question=plan['question'])),
                                  source_plan_sha256=digest(plan), gold_sets=plan['gold_sets'],
                                  gold_selected_idxs=plan['gold_selected_idxs'], changed_filtered_context=changed,
                                  saved_raw_scores={k: old[k] for k in ('f1', 'exact_match', 'insufficient')})
                    if arm == 'gold':
                        result['gold_support_complete_in_context'] = len(context) == len(plan['gold_selected_idxs'])
                    writer.write(json.dumps(result, ensure_ascii=False) + '\n')
                    writer.flush()
                    done[qid, arm] = result
                print(dataset, qid, 'complete', flush=True)
        report = summarize(list(done.values()))
        report['complete'] = len(done) == 3 * len(plans)
        (output / 'summary.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
