"""Check the throughput rule and subset reader manifest using no model calls."""
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import shutil
import resource_schedule as schedule
import pipeline
from cohort import HERE,read,write
from requests_frozen import prepare

def main():
    t=schedule.handoff.SWITCH+timedelta(minutes=2)
    with patch.object(schedule.handoff,'utc',return_value=t):
        slow={str(i):{'seconds':300,'completed_utc':t.isoformat()} for i in range(6)}
        fast={str(i):{'seconds':12,'completed_utc':t.isoformat()} for i in range(6)}
        assert not schedule.keep_selecting(slow,106) and schedule.keep_selecting(fast,106)
    tasks,rows,_=prepare()
    with TemporaryDirectory() as root:
        target=Path(root)/'fresh';target.mkdir();(target.parent/'student').mkdir()
        for f in ('bge_scores.jsonl','reader-protocol.md'):shutil.copyfile(HERE/f,target/f)
        shutil.copyfile(HERE.parent/'student/fresh-selections.jsonl',target.parent/'student/fresh-selections.jsonl')
        done={x['body_sha256']:{'indices':list(range(5))} for x in tasks[:6]}
        schedule.record_prefix(tasks,done,target)
        with patch.object(pipeline,'HERE',target):
            work,config,scorer=pipeline.reader_plan(tasks,rows,done)
        assert len(work)==18 and len({x['qid'] for x in work})==6
        original=pipeline.analysis.HERE
        try:
            pipeline.analysis.HERE=target
            pipeline.analysis.answers(work,{},config,scorer,pipeline.ac,'released-partial')
            import json
            s=json.loads((target/'answer-summary.json').read_bytes())
            assert s['eligible_question_blocks']==106 and s['completed_question_blocks']==0
            assert s['missing_selector']==100 and s['unresolved_reader_with_selection']==6
        finally:pipeline.analysis.HERE=original
    print('Slow/healthy routing, six-question subset, and 106-question missingness reporting verified.')

if __name__=='__main__':main()
