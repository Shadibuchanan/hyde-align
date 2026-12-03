"""Compare the entropy gate with uniform random widening at the same count."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

def load(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]


def compare(records, choices):
    qids = [(r['cohort'],r['dataset'],r['qid']) for r in records]
    wide = np.array([len(choices[k]) == 10 for k in qids])
    group_ids, membership = np.unique([r['group'] for r in records],return_inverse=True)
    rng = np.random.default_rng(20261130)
    counts = rng.multinomial(len(group_ids), np.full(len(group_ids),1/len(group_ids)), size=10000)
    weights = counts[:,membership].astype(float)
    weights /= weights.sum(axis=1)[:,None]
    n = len(wide)
    draw = np.random.default_rng(20261201).random((50000,n))
    select = np.argpartition(draw, int(wide.sum())-1,axis=1)[:,:int(wide.sum())]
    out = dict(n=n,n_widened=int(wide.sum()),groups=len(group_ids))
    for m in ('f1','exact_match','insufficient','prompt_tokens','completion_tokens'):
        small = np.array([r['arms']['jev_map'][m] for r in records],dtype=float)
        extra = np.array([r['arms']['all_ten'][m] for r in records],dtype=float) - small
        chosen = np.array([r['arms']['jev_entropy'][m] for r in records],dtype=float)
        if not np.allclose(small + wide * extra, chosen):
            raise ValueError('The entropy gate produced an unexpected answer')
        delta = ((wide - wide.mean())*extra).mean()
        cluster_deltas = weights@(wide*extra) - (weights@wide)*(weights@extra)
        randomized = small.mean() + extra[select].sum(axis=1)/n
        out[m] = dict(gate=float(chosen.mean()), random_expectation=float(small.mean()+wide.mean()*extra.mean()),
                      gate_minus_random=float(delta), cluster_bootstrap_95=np.quantile(cluster_deltas,[.025,.975]).tolist(),
                      uniform_assignment_95=np.quantile(randomized,[.025,.975]).tolist())
        if m == 'f1':
            out[m].update(random_fraction_at_least_gate=float(np.mean(randomized>=chosen.mean()-1e-12)),
                          best_possible_same_count=float(small.mean()+np.sort(extra)[-int(wide.sum()):].sum()/n),
                          widened_gained=int(np.sum(wide & (extra > 1e-12))),widened_lost=int(np.sum(wide & (extra < -1e-12))))
    return out


def main():
    rows = load(HERE/'per_question.jsonl')
    choices = {(r['cohort'],r['dataset'],r['qid']):r['indices'] for r in load(HERE.parent/'decision/selections.jsonl') if r['arm']=='jev_entropy'}
    summaries={}
    lines=['# Does the entropy gate spend its extra reader context on the right questions?', '',
           'The gate sends all ten paragraphs when Jev selection entropy exceeds the median from development. Otherwise it sends the Jev maximum-probability five. The random policy widens the same number of questions per cohort and dataset, drawn uniformly without replacement. Its expected score is available exactly when both potential reader answers are observed on each question.', '',
           '| Cohort | Dataset | Widened | Gate F1 | Random expected F1 | Gate minus random, points (95% CI) | Gate / random mean prompt tokens |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for cohort in ('dev','confirmation'):
        for ds in ('musique','qasper'):
            local = [r for r in rows if (r['cohort'],r['dataset']) == (cohort,ds)]
            if len(local) != 60 or any(not {'all_ten','jev_map','jev_entropy'} <= r['arms'].keys() for r in local):
                continue
            r = compare(local,choices)
            summaries[cohort+'/'+ds] = r
            f = r['f1']; p = r['prompt_tokens']; lo,hi = f['cluster_bootstrap_95']
            lines.append(f"| {cohort} | {ds} | {r['n_widened']}/60 | {f['gate']:.2%} | {f['random_expectation']:.2%} | {100*f['gate_minus_random']:+.2f} ({100*lo:+.2f}, {100*hi:+.2f}) | {p['gate']:.1f} / {p['random_expectation']:.1f} |")
    lines.extend(['','The paired 95% intervals use 10,000 cluster-bootstrap draws grouped by MuSiQue question component or QASPER paper. Each resample matches its own gate widening rate. Matching the count of ten-paragraph prompts allows variation in their token lengths. The JSON also records the central 95% of scores across 50,000 randomized assignments on the fixed questions. This range describes allocation variability.', '', '[Metrics and randomization results](gate.json)'])
    (HERE/'gate.json').write_text(json.dumps(summaries,indent=2)+'\n')
    (HERE/'gate.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

if __name__ == '__main__':
    main()
