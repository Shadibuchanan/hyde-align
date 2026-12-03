"""Measure whether the paragraph labels cited in Gemma answers cover a gold set."""
import json
import re
import runpy
from pathlib import Path
import numpy as np
import study

HERE = Path(__file__).resolve().parent
METRICS = ('answered','citation_complete','exact_and_citation_complete','invalid_citation','input_complete')

def assess(r, task, row, score):
    parsed,_ = study.ac.parse_output(r['completion']['choices'][0]['message']['content'])
    by_id = {p['paragraph_id']:p['idx'] for p in row['context']}
    offered = [by_id[p] for p in task['paragraph_ids']]
    cited, invalid = set(), False
    for label in parsed['citations']:
        match = re.fullmatch(r'P(\d+)|\[P(\d+)\]', label.strip()) if isinstance(label,str) else None
        idx = int(match.group(1) or match.group(2)) if match else 0
        if 1 <= idx <= len(offered):
            cited.add(offered[idx-1])
        else:
            invalid = True
    supports = [set(g) for g in row['gold_sets']]
    study.require(supports and all(supports), 'Empty annotation')
    answered = not parsed['insufficient'] and bool(parsed['answer'].strip())
    covered = bool(answered and any(g <= cited for g in supports))
    return dict(answered=answered,citation_complete=covered,exact_and_citation_complete=bool(covered and score['exact_match']),
                invalid_citation=invalid,input_complete=any(g <= set(offered) for g in supports),offered_source_indices=offered,
                cited_source_indices=sorted(cited),returned_labels=parsed['citations'])


def main():
    meta = json.loads((HERE/'summary.json').read_bytes())
    rows,plans,tasks,_,_ = study.prepare(meta['sources'])
    records = study.cache_records()
    scored = {(r['cohort'],r['dataset'],r['qid']):r for r in study.ac.read(HERE/'per_question.jsonl')}
    out = {}
    for k, r in scored.items():
        arms = {a:assess(records[key],tasks[key],rows[k],r['arms'][a]) for a,key in plans[k].items() if a in r['arms']}
        out[k] = dict(cohort=k[0],dataset=k[1],qid=k[2],group=r['group'],arms=arms)
    summary = {}
    for cohort in study.INPUTS:
        for ds in study.DATASETS:
            subset = [r for k,r in out.items() if k[:2] == (cohort,ds)]
            groups, membership = np.unique([r['group'] for r in subset],return_inverse=True)
            rng = np.random.default_rng(20261130)
            draws = rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000)
            weights = draws[:,membership].astype(float)
            weights /= weights.sum(axis=1)[:,None]
            common = set.intersection(*(set(r['arms']) for r in subset))
            counts = {a:{m:sum(r['arms'][a][m] for r in subset) for m in METRICS} for a in sorted(common)}
            contrasts = {}
            for a in ('jev_map','jev_entropy','jev_marginal','reranker','gold_repair'):
                for b in ('first_five','jev_map','all_ten','reranker'):
                    if a == b or a not in common or b not in common:
                        continue
                    paired = {}
                    for m in ('citation_complete','exact_and_citation_complete'):
                        diff = np.array([int(r['arms'][a][m])-int(r['arms'][b][m]) for r in subset])
                        paired[m] = dict(delta=diff.mean(),ci95=np.quantile(weights@diff,[.025,.975]).tolist(),gains=int(sum(diff>0)),losses=int(sum(diff<0)))
                    contrasts[f'{a}_minus_{b}'] = paired
            summary[f'{cohort}/{ds}'] = dict(counts=counts,paired=contrasts)
    study.dump(HERE/'citations.json',summary)
    study.dump(HERE/'citations_per_question.jsonl',out.values(),True)
    lines=['# Which support did Gemma actually cite?', '',
       'For each answer, map the cited `P1`, `P2`, … labels back to the paragraph IDs shown in that exact prompt. Bracketed paragraph labels such as `[P2]` also resolve. A citation-complete response gives a nonempty answer, declines to abstain, and cites every paragraph in at least one annotated support set. Extra citations are allowed. This outcome measures citation coverage against the benchmark annotations. It does not establish whether the response itself is correct.', '',
       '| Cohort | Dataset | Policy | Complete input | Answered | Complete citations | Exact and complete citations | At least one invalid label |','| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for key,result in summary.items():
        cohort,ds = key.split('/')
        for a,values in result['counts'].items():
            cells = ' | '.join(str(values[m]) for m in ('input_complete','answered','citation_complete','exact_and_citation_complete','invalid_citation'))
            lines.append(f'| {cohort} | {ds} | {a} | {cells} |')
    lines += ['', 'Each displayed row covers 60 questions. The table omits policies with pending reader responses. A passage can legitimately support an answer despite being absent from the benchmark annotations. This exploratory analysis uses the same 10,000 paired group bootstrap draws as the answer analysis.', '', '[Counts and paired differences](citations.json) · [Question-level resolved citations](citations_per_question.jsonl)']
    runpy.run_path(str(HERE/'multihop.py'))['main']()
    hop_stats = json.loads((HERE/'multihop_citations.json').read_bytes())
    lines.extend(['', '## Did Gemma cite the earlier steps of a MuSiQue question?', '',
        'MuSiQue provides an ordered decomposition and a supporting paragraph for each step. The following counts condition on Jev selecting all required support and Gemma returning a nonempty answer without abstaining. A final-only case cites the last step and none of the distinct earlier support paragraphs. Additional citations outside the annotations can also appear.', '',
        '| Cohort | Complete inputs | Answered among complete | Cited final only | Cited every step |','| --- | ---: | ---: | ---: | ---: |'])
    for cohort,total in hop_stats.items():
        v=total['jev_map']; cat=v['category_counts']
        lines.append(f"| {cohort} | {v['complete_inputs']} | {v['answered_complete_inputs']} | {cat.get('final_only',0)} | {cat.get('all_hops',0)} |")
    lines.extend(['','[Counts for each citation pattern](multihop_citations.json)'])
    (HERE/'citations.md').write_bytes(('\n'.join(lines)+'\n').encode())

if __name__ == '__main__':
    main()
