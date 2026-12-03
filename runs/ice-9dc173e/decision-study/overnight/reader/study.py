"""Rebuild frozen Gemma inputs, validate archived outputs, and stage novel prompts."""
import argparse
import json
import runpy
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
TRAIN = runpy.run_path(str(STUDY / 'panel-reader/reader.py'))
ac = TRAIN['ac']
code, scorer_hash = ac.canonical(HERE)
DATASETS = ('musique', 'qasper')
INPUTS = {'dev': 'validation', 'confirmation': 'confirmation-inputs'}
ARCHIVES = {'dev': 'three-way/7436622/per_question.jsonl', 'confirmation': 'all-ten/outputs/per_question.jsonl'}
SOURCES = {'decision': None, 'oracle': 'gold_repair', 'rerank': 'reranker'}
METRICS = ('f1', 'exact_match', 'insufficient', 'prompt_tokens', 'completion_tokens')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dump(path, value, lines=False):
    text = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in value) if lines else json.dumps(value, indent=2, ensure_ascii=False) + '\n'
    path.with_suffix('.tmp').write_bytes(text.encode())
    path.with_suffix('.tmp').replace(path)


def read_db(path):
    with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as db:
        require(db.execute('PRAGMA quick_check').fetchone() == ('ok',), f'Invalid SQLite {path}')
        return [json.loads(r) for r, in db.execute('SELECT result FROM completions')]


def prepare(sources):
    dev_meta = json.loads((STUDY / 'dev-reader/7431973/provenance.json').read_bytes())
    configs = dev_meta['reader_configs']
    meta = json.loads((STUDY / 'confirmation/results/reader/provenance.json').read_bytes())
    all_meta = json.loads((STUDY / 'all-ten/outputs/provenance.json').read_bytes())
    require(configs == meta['configs'] == all_meta['configs'], 'Archived reader configs differ')
    require(dev_meta['input_sha256']['canonical_scorer'] == scorer_hash, 'Canonical scorer changed')
    rows, plans, tasks, expected = {}, defaultdict(dict), {}, {}
    def add(k, arm, indices):
        ds, q = k[1:]
        require(all(type(i) is int and 0 <= i < 10 for i in indices) and indices == sorted(set(indices)) and len(indices) in (5, 10), f'Invalid paragraph positions {k} {arm}')
        paragraphs = [rows[k]['context'][i] for i in indices]
        text = ac.context_bytes(paragraphs)
        prompt = configs[ds]['prompt'].format(context=text, question=rows[k]['question'])
        ph = ac.sha(prompt)
        task = dict(dataset=ds, question_id=q, prompt_sha256=ph, context_sha256=ac.sha(text), paragraph_ids=[p['paragraph_id'] for p in paragraphs], prompt=prompt, arms=['overnight'])
        key = (ds, q, ph)
        require(tasks.setdefault(key, task) == task and plans[k].setdefault(arm, key) == key, f'Conflicting prompt {k}/{arm}')
        return key
    for cohort, dirname in INPUTS.items():
        prior = {(r['dataset'], r['question_id']): r for r in ac.read(STUDY / ARCHIVES[cohort])}
        require(len(prior) == 120, 'Prior outcome coverage differs')
        for ds in DATASETS:
            path = STUDY / dirname / (ds + '.jsonl')
            sha = dev_meta['input_sha256'][ds + '_contexts'] if cohort == 'dev' else meta['input_sha256'][ds]
            require(ac.sha(path.read_bytes()) == sha, f'Frozen export changed: {path}')
            require(configs[ds]['prompt'] == code['PROMPTS'][ds] and configs[ds]['schema'] == code['SCHEMA'], 'Reader template changed')
            for row in ac.read(path):
                q = row['question_id']
                k = (cohort, ds, q)
                require(k not in rows and row['context'] == sorted(row['context'], key=lambda p: (-p['score'], p['idx'])), 'Invalid candidate order')
                rows[k] = row
                ids = [p['paragraph_id'] for p in row['context']]
                require(len(set(ids)) == len(ids) == 10 and row['group'] == prior[ds,q]['group'], 'Invalid pool or group')
                add(k, 'all_ten', list(range(10)))
                for arm, archived in prior[ds,q].items():
                    if not isinstance(archived, dict):
                        continue
                    name = {'jev':'jev_map','selected_five':'jev_map','panel_five':'gpt_five'}.get(arm, arm)
                    idx = list(range(10)) if arm == 'all_ten' else [ids.index(p) for p in archived['paragraph_ids']]
                    key = add(k, name, idx)
                    require(key[-1] == archived['prompt_sha256'], f'Archived prompt changed {k}/{name}')
                    expected[key] = archived
    require(len(rows) == len({k[1:] for k in rows}) == 240, 'Duplicate question across cohorts')
    for source in sources:
        path = HERE.parent / source / 'selections.jsonl'
        extra = ac.read(path)
        seen = set()
        for row in extra:
            k = row['cohort'], row['dataset'], row['qid']
            arm = row.get('arm', SOURCES[source])
            require(arm and (k, arm) not in seen, f'Duplicate or unnamed selection {source}/{k}')
            seen.add((k, arm))
            add(k, arm, row['indices'])
        for arm in {arm for _, arm in seen}:
            require({k for k,a in seen if a == arm} == rows.keys(), f'Incomplete {source}/{arm}')
    return rows, plans, tasks, expected, configs


def cache_records():
    raw = STUDY / 'dev-reader/7431973/responses.jsonl'
    require(ac.sha(raw.read_bytes()) == json.loads(raw.with_name('complete.json').read_bytes())['responses_sha256'], 'Dev records changed')
    archives = [(raw, 228), (STUDY/'three-way/7436622/new_completions.jsonl', None), (STUDY/'confirmation/results/reader/completions.sqlite3', None), (STUDY/'all-ten/outputs/completions.sqlite3',120)]
    archives.extend((p,None) for p in sorted((HERE/'batches').glob('*/outputs/completions.sqlite3')))
    records = {}
    for path, count in archives:
        local = ac.read(path) if path.suffix == '.jsonl' else read_db(path)
        require(count is None or len(local) == count, f'Incomplete {path}')
        if path.is_relative_to(HERE):
            batch = path.parents[1]
            meta = json.loads(path.with_name('provenance.json').read_bytes())
            require(meta['input_sha256'] == {'batch':ac.sha((batch/'tasks.jsonl').read_bytes()),'configs':ac.sha((batch/'configs.json').read_bytes())}, 'New reader provenance differs')
            valid = {TRAIN['request_key'](r) for r in ac.read(batch/'tasks.jsonl')}
            require(all(TRAIN['request_key'](r) in valid for r in local), 'Unexpected batch response')
        for record in local:
            key = TRAIN['request_key'](record)
            require(key not in records, f'Duplicate saved prompt {key}')
            records[key] = record
    require(len({r['completion']['id'] for r in records.values()}) == len(records), 'Duplicate completion id')
    return records


def outcome(record, task, row, config):
    require(all(record[f] == task[f] for f in ('prompt_sha256','context_sha256','paragraph_ids','dataset','question_id')), 'Prompt metadata differs')
    response = record['completion']
    choice = response['choices'][0]
    require(response['model'] == config['model'] and choice['finish_reason'] in ('stop','length'), 'Unexpected reader response')
    parsed, invalid = ac.parse_output(choice['message']['content'])
    answer = '' if parsed['insufficient'] else parsed['answer']
    return dict(**ac.score(answer, row['references'], code), prediction=answer, insufficient=parsed['insufficient'], invalid_json=invalid, prompt_tokens=response['usage']['prompt_tokens'], completion_tokens=response['usage']['completion_tokens'])


def summarize(scored, plans):
    result = {}
    for cohort in INPUTS:
        for ds in DATASETS:
            local = [(k, r) for k,r in scored.items() if k[:2] == (cohort,ds)]
            groups = sorted({r['group'] for _,r in local})
            rng = np.random.default_rng(20261130)
            draws = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=10000)
            weights = draws[:,[groups.index(r['group']) for _,r in local]].astype(float)
            weights /= weights.sum(axis=1)[:,None]
            arms = sorted(plans[local[0][0]])
            summary = {'n':len(local),'groups':len(groups),'arms':{},'paired':{}}
            for arm in arms:
                available = [r['arms'][arm] for _,r in local if arm in r['arms']]
                summary['arms'][arm] = {'completed':len(available)}
                if len(available) == len(local):
                    summary['arms'][arm].update({m:float(np.mean([r[m] for r in available])) for m in METRICS})
                for ref in sorted({'first_five','jev_map','all_ten','reranker'} & (set(arms) - {arm})):
                    pair = f'{arm}_minus_{ref}'
                    lo, hi, missing = [], [], 0
                    for k,r in local:
                        a, b = r['arms'].get(arm), r['arms'].get(ref)
                        if plans[k][arm] == plans[k][ref]:
                            lo.append(0.); hi.append(0.)
                        else:
                            missing += int(a is None or b is None)
                            lo.append((a['f1'] if a else 0.) - (b['f1'] if b else 1.))
                            hi.append((a['f1'] if a else 1.) - (b['f1'] if b else 0.))
                    value = {'n_unresolved_differences':missing,'f1_identification_bounds':[float(np.mean(lo)),float(np.mean(hi))]}
                    if not missing:
                        value.update(delta=float(np.mean(lo)), ci95=np.quantile(weights@lo,[.025,.975]).tolist(), gains=sum(d > 1e-12 for d in lo), losses=sum(d < -1e-12 for d in lo))
                    summary['paired'][pair] = value
            result[f'{cohort}/{ds}'] = summary
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', nargs='*', choices=sorted(SOURCES), default=[])
    parser.add_argument('--batch', choices=['dev-all-ten','selectors'])
    args = parser.parse_args()
    rows, plans, tasks, expected, configs = prepare(args.sources)
    records = cache_records()
    require(expected.keys() <= records.keys(), 'Archived answer records missing')
    scored, by_key = {}, {}
    for k, row in sorted(rows.items()):
        arms = {}
        for arm, key in plans[k].items():
            if key not in records:
                continue
            if key not in by_key:
                by_key[key] = outcome(records[key],tasks[key],row,configs[k[1]])
                if key in expected:
                    require(all(v == expected[key][m] for m,v in by_key[key].items() if m in expected[key]), f'Archived answer scoring differs {k}/{arm}')
            arms[arm] = by_key[key]
        scored[k] = dict(cohort=k[0],dataset=k[1],qid=k[2],group=row['group'],arms=arms)
    require(expected.keys() <= by_key.keys(), 'Archived scores unverified')
    summary = dict(archived_unique=len(expected), saved_unique=len(records), sources=args.sources, export_sha256={s:ac.sha((HERE.parent/s/'selections.jsonl').read_bytes()) for s in args.sources}, all_unique=len(tasks), missing=len(tasks.keys()-records.keys()), results=summarize(scored,plans))
    dump(HERE/'summary.json',summary)
    dump(HERE/'per_question.jsonl',scored.values(),True)
    print({k:v for k,v in summary.items() if k not in ('results','export_sha256')},flush=True)
    runpy.run_path(str(HERE/'report.py'))['main']()
    if args.batch:
        want = {v['all_ten'] for k,v in plans.items() if k[0] == 'dev'} if args.batch == 'dev-all-ten' else set(tasks)
        for path in (HERE/'batches').glob('*/tasks.jsonl'):
            if path.parent.name != args.batch:
                want -= {TRAIN['request_key'](t) for t in ac.read(path)}
        folder = HERE/'batches'/args.batch
        folder.mkdir(exist_ok=True, parents=True)
        pending = sorted(want-records.keys())
        if (folder/'tasks.jsonl').exists():
            frozen = {TRAIN['request_key'](t) for t in ac.read(folder/'tasks.jsonl')}
            require(set(pending) <= frozen and all(k in want for k in frozen), 'Frozen batch incompatible with new manifest')
        else:
            dump(folder/'tasks.jsonl',(tasks[k] for k in pending),True)
            dump(folder/'configs.json',configs)
        print(f'{args.batch}: {len(pending)} pending',flush=True)

if __name__ == '__main__':
    main()
