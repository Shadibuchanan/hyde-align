"""Exercise the fresh worker's request, fallback, resume and three-arm input paths offline."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import pipeline
from cohort import HERE,read,write
from requests_frozen import prepare


def main():
    tasks,rows,original=prepare();results=read(HERE/'minilm_scores.jsonl');by={(r['dataset'],r['qid']):r for r in results}
    student=HERE.parent/'student/fresh-selections.jsonl'
    with TemporaryDirectory() as tmp:
        original_here=pipeline.HERE;root=Path(tmp)/'fresh';root.mkdir();pipeline.HERE=root
        try:
            for file in ('requests-frozen.json','reader-protocol.md'):shutil.copyfile(HERE/file,root/file)
            (root.parent/'student').mkdir();shutil.copyfile(student,root.parent/'student/fresh-selections.jsonl')
            initial=tasks[0];desired=by[initial['dataset'],initial['qid']]['indices']
            shown={initial['displayed_positions'].index(i)+1 for i in desired}
            chosen=next(k for k,v in original['jev'].OPTIONS.items() if set(v)==shown);calls=[]
            def stub(url,body,timeout):
                calls.append(body);content=json.dumps({'evidence_set':chosen}) if len(calls)==1 else '{}'
                return dict(model=original['MODEL'],choices=[dict(finish_reason='stop',message=dict(content=content))],usage=dict(prompt_tokens=25,completion_tokens=10))
            pipeline.api=stub
            first=pipeline.select('isolated_fixture',tasks[:2],original)
            resumed=pipeline.select('isolated_fixture',tasks[:2],original)
            assert first==resumed and len(calls)==2 and not first[tasks[0]['body_sha256']]['fallback']
            assert first[tasks[1]['body_sha256']]['indices']==[0,1,2,3,4] and first[tasks[1]['body_sha256']]['fallback']
            write(root/'minilm_scores.jsonl',results)
            original_analysis=pipeline.analysis.HERE
            pipeline.analysis.HERE=root
            try:
                outcome=pipeline.analysis.evidence()
                parsed={(r['dataset'],r['qid']):r for r in read(root/'evidence-per-question.jsonl')}
                for t,ref in zip(tasks[:2],('minilm','first_five')):
                    r=parsed[t['dataset'],t['qid']];assert r['arms']['qwen']==r['arms'][ref]
                assert sum(s['qwen_observed'] for s in outcome.values())==2
            finally:pipeline.analysis.HERE=original_analysis
            write(root/'bge_scores.jsonl',results)
            synthetic={t['body_sha256']:{'indices':by[t['dataset'],t['qid']]['indices']} for t in tasks}
            planned,config,scorer=pipeline.reader_plan(tasks,rows,synthetic)
            assert len(planned)==318 and len({t['qid'] for t in planned})==106
            for i in range(0,len(planned),3):
                block={t['arm']:t for t in planned[i:i+3]};assert block['qwen']['prompt_hash']==block['bge']['prompt_hash']
                assert len({tuple(t['refs']) for t in block.values()})==1
            print('Two independent fixture selections, persisted fallback and resume, and 318 matched fresh reader inputs verified in a temporary directory.')
        finally:pipeline.HERE=original_here

if __name__=='__main__':main()
