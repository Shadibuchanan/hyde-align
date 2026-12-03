"""Rebuild final matched and unresolved counts from the raw fresh checkpoints."""
import json
from cohort import HERE,read,write
import analysis
import pipeline

def run():
    tasks,rows,_=pipeline.prepare()
    chosen=analysis.cache(HERE/'selector.sqlite3');state=json.loads((HERE/'progress.json').read_bytes()).get('status')
    if (HERE/'answer-frozen.json').exists():
        work,config,scorer=pipeline.reader_plan(tasks,rows,chosen)
        analysis.answers(work,analysis.cache(HERE/'answer.sqlite3'),config,scorer,pipeline.ac,state)
    else:
        valid={ds:sum(t['dataset']==ds for t in tasks) for ds in ('musique','qasper')}
        selected={ds:sum(t['dataset']==ds and t['body_sha256'] in chosen for t in tasks) for ds in valid}
        summary=dict(status=state,eligible_question_blocks=len(tasks),selector_receipts=len(chosen),missing_selector=len(tasks)-len(chosen),
            planned_question_blocks=0,completed_question_blocks=0,physical_receipts=0,unresolved_reader_with_selection=len(chosen),
            datasets={ds:dict(eligible=n,missing_selector=n-selected[ds],unresolved_all_eligible=n,n=0,arms={},paired={}) for ds,n in valid.items()})
        write(HERE/'answer-summary.json',summary)
        (HERE/'reader-results.md').write_text(f'# Fresh Qwen reader comparison\n\nThe fresh stage recorded {len(chosen)}/{len(tasks)} selector decisions and zero complete three-arm reader blocks. Its terminal state is {state}. Unresolved questions contribute no score.\n',encoding='utf8')

if __name__=='__main__':run()
