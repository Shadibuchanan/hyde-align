"""Trace mapped MuSiQue citations to the final and earlier annotated hops."""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]

def load(path):
    with path.open(encoding='utf8') as f:
        return [json.loads(line) for line in f]

def main():
    source = {r['id']:r for r in load(STUDY/'validation/musique_ans_v1.0_dev.jsonl')}
    annotations = {}
    for cohort,folder in [('dev','validation'),('confirmation','confirmation-inputs')]:
        for r in load(STUDY/folder/'musique.jsonl'):
            hops = [hop['paragraph_support_idx'] for hop in source[r['question_id']]['question_decomposition']]
            if {frozenset(s) for s in r['gold_sets']} != {frozenset(hops)}:
                raise ValueError('Raw MuSiQue decomposition does not reproduce the frozen supports')
            annotations[cohort,r['question_id']] = hops
    receipts = load(HERE/'citations_per_question.jsonl')
    result = {}
    for cohort in ('dev','confirmation'):
        subset = [r for r in receipts if r['cohort'] == cohort and r['dataset'] == 'musique']
        common = set.intersection(*(set(r['arms']) for r in subset))
        result[cohort] = {}
        for arm in sorted(common):
            stats, bins, required, cited = Counter(),Counter(),Counter(),Counter()
            for r in subset:
                h = annotations[cohort,r['qid']]
                a = r['arms'][arm]
                if not a['input_complete']:
                    continue
                stats['complete_inputs'] += 1
                if not a['answered']:
                    continue
                stats['answered_complete_inputs'] += 1
                given = set(a['cited_source_indices'])
                need = set(h)
                required[len(need)] += 1
                cited[len(given)] += 1
                earlier = need - {h[-1]}
                final = h[-1] in given
                if not earlier:
                    raise ValueError('Question has no distinct bridge support')
                if need <= given:
                    bins['all_hops'] += 1
                elif final and given.isdisjoint(earlier):
                    bins['final_only'] += 1
                elif final:
                    bins['final_and_some_earlier'] += 1
                elif not earlier.isdisjoint(given):
                    bins['some_earlier_without_final'] += 1
                else:
                    bins['no_annotated_support'] += 1
            if sum(bins.values()) != stats['answered_complete_inputs']:
                raise ValueError('Incomplete citation partition')
            result[cohort][arm] = dict(**stats,category_counts=dict(bins),required_gold_paragraphs=dict(sorted(required.items())),cited_distinct_paragraphs=dict(sorted(cited.items())))
    (HERE/'multihop_citations.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__ == '__main__':
    main()
