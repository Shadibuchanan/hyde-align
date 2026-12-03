"""Exercise fresh answer scoring, identical-prompt reuse and matched-prefix truncation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import analysis
from cohort import HERE
import sys
sys.path.insert(0,str(HERE.parent/'second-reader'))
from experiment import plan,ac


def main():
    _,cfg,scorer=plan();tasks=[];receipts={}
    for n in range(6):
        ds=('musique','qasper')[n%2];qid='fixture-'+str(n)
        for arm in ('qwen','bge','student'):
            h=ac.sha(qid+('shared' if arm in ('qwen','student') else arm));answer='alpha' if arm!='bge' else 'beta'
            task=dict(dataset=ds,qid=qid,group='g'+str(n),hop=2 if ds=='musique' else None,arm=arm,prompt_hash=h,refs=['alpha'],indices=list(range(5)));tasks.append(task)
            score=dict(**ac.score(answer,task['refs'],scorer),prediction=answer,invalid_json=False,insufficient=False,prompt_tokens=10,completion_tokens=3)
            raw=dict(model=cfg['weight_file'],usage=dict(prompt_tokens=10,completion_tokens=3),choices=[dict(finish_reason='stop',message=dict(content=json.dumps(dict(answer=answer,insufficient=False,citations=[]))))]);receipts[h]=dict(prompt_hash=h,score=score,receipt=raw)
    with TemporaryDirectory() as tmp:
        analysis.HERE=Path(tmp);analysis.answers(tasks,receipts,cfg,scorer,ac,'fixture');s=json.loads((analysis.HERE/'answer-summary.json').read_bytes())
        assert s['completed_question_blocks']==6 and s['physical_receipts']==12
        for v in s['datasets'].values():
            assert v['paired']['qwen_minus_bge']['f1']['delta']==1 and v['paired']['qwen_minus_student']['f1']['ci95']==[0,0]
        receipts.pop(tasks[7]['prompt_hash']);analysis.answers(tasks,receipts,cfg,scorer,ac,'fixture');s=json.loads((analysis.HERE/'answer-summary.json').read_bytes());assert s['completed_question_blocks']==2
    print('Verified three-arm matched-prefix scoring, shared requests, and cluster intervals using isolated synthetic fixtures.')
if __name__=='__main__':main()
