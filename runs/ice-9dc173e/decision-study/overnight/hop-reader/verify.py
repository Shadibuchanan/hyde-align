"""Exercise the published contrasts and partial-prefix scoring with synthetic receipts."""
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import json
import runner


def main():
    tasks,config,scorer=runner.freeze()
    if len(tasks)!=120 or len({r['prompt_hash'] for r in tasks})!=117:
        raise ValueError('Unexpected experimental counts')
    for offset in range(0,120,6):
        if {r['hop_count'] for r in tasks[offset:offset+6]}!={2,3,4}:
            raise ValueError('Unbalanced deterministic prefix')
    old,new={},{}
    with TemporaryDirectory() as directory:
        runner.HERE=Path(directory)
        for i,t in enumerate(tasks[:6]):
            def result(h,answer,cited):
                choice=dict(finish_reason='stop',message={'content':json.dumps({'answer':answer,'citations':cited,'insufficient':False})})
                raw=dict(model=config['weight_file'],usage={'prompt_tokens':100,'completion_tokens':10},choices=[choice])
                score=dict(**runner.ac.score(answer,t['refs'],scorer),prediction=answer,invalid_json=False,insufficient=False,prompt_tokens=100,completion_tokens=10)
                return dict(prompt_hash=h,receipt=raw,score=score)
            old[t['vanilla_hash']]=result(t['vanilla_hash'],'unmatched_randomstring',[])
            pred=next(r for r in t['refs'] if scorer['normalize'](r)) if t['vanilla_arm']=='jev_map' else 'unmatched_randomstring'
            new[t['prompt_hash']]=result(t['prompt_hash'],pred,['P1','[P2]','P3','P4','P5'])
        full=runner.summarize(tasks,old,new,config,scorer,'fixture')
        report=json.loads((runner.HERE/'summary.json').read_bytes())
        assert full==3 and report['hop_counts']=={'2':1,'3':1,'4':1}
        assert math.isclose(report['contrasts']['average']['f1']['delta'],.5) and math.isclose(report['contrasts']['interaction']['f1']['delta'],1)
        for r in runner.ac.read(runner.HERE/'per_question.jsonl'):
            for arm,a in r['arms'].items():
                if arm.endswith('_hop'):
                    assert a['distinct_citations']==5
        new.pop(tasks[3]['prompt_hash'])
        assert runner.summarize(tasks,old,new,config,scorer,'fixture')==1
    print('Four-arm scoring, paired F1 interaction, citation labels and partial-prefix truncation verified on isolated fixtures.')

if __name__=='__main__':
    main()
