"""Reconstruct fresh answer outcomes from persisted receipts without contacting a model."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import analysis
import pipeline
from cohort import HERE,digest
from requests_frozen import prepare


def verify_db(path,tag):
    if not path.exists():return {}
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        assert db.execute('PRAGMA quick_check').fetchone()==('ok',)
        assert dict(db.execute('SELECT * FROM info'))['protocol']==digest(HERE/tag)
    return analysis.cache(path)

def main():
    tasks,rows,_=prepare();selected=verify_db(HERE/'selector.sqlite3','requests-frozen.json')
    assert selected.keys()<={t['body_sha256'] for t in tasks}
    print(f'{len(selected)} of {len(tasks)} fresh selector receipts available')
    if not (HERE/'answer-frozen.json').exists():
        print('The conditional answer manifest has not been released.');return
    work,cfg,scorer=pipeline.reader_plan(tasks,rows,selected)
    saved=verify_db(HERE/'answer.sqlite3','answer-frozen.json');goal={t['prompt_hash'] for t in work};assert saved.keys()<=goal
    finished=saved.keys()==goal
    published=json.loads((HERE/'answer-summary.json').read_bytes()) if (HERE/'answer-summary.json').exists() else {}
    state=published.get('status','complete' if finished else 'partial')
    with TemporaryDirectory() as folder:
        location=analysis.HERE;analysis.HERE=Path(folder)
        try:
            analysis.answers(work,saved,cfg,scorer,pipeline.ac,state)
            result=json.loads((analysis.HERE/'answer-summary.json').read_bytes());print(f"{len(saved)}/{len(goal)} raw reader completions rebuilt; {result['completed_question_blocks']}/{result['planned_question_blocks']} complete three-arm blocks.")
            if published and (finished or state=='released-partial'):
                for k in ('completed_question_blocks','physical_receipts','planned_question_blocks','arms'):
                    if k in result:assert result[k]==published[k]
                for ds in result['datasets']:
                    for k,v in result['datasets'][ds].items():assert published['datasets'][ds][k]==v
                assert (analysis.HERE/'answer-per-question.jsonl').read_bytes()==(HERE/'answer-per-question.jsonl').read_bytes()
                print('All published answer statistics and per-question predictions reproduced exactly.')
        finally:analysis.HERE=location

if __name__=='__main__':main()
