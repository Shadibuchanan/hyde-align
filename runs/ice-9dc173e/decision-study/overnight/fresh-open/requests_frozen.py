"""Materialize fresh blinded selection requests using the original Qwen policy."""
from collections import Counter,defaultdict
import hashlib
import json
import runpy
from cohort import DS,HERE,STUDY,digest,read,write

ORIGINAL=HERE.parent/'local-selector'
SALT='fresh-open-balanced-order-v1/'


def prepare():
    old=runpy.run_path(str(ORIGINAL/'design.py'));base=json.loads((ORIGINAL/'frozen.json').read_bytes());jev=old['jev']
    assert base['schema']==old['SCHEMA'] and base['instructions']==old['SYSTEM']
    def make(ds,row,cohort):
        ctx=row['context'];q=row['question_id']
        order=sorted(range(10),key=lambda i:jev.sha('panel-v1/'+ds+'/'+q+'/'+ctx[i]['paragraph_id']))
        state=json.dumps(dict(question=row['question'],paragraphs=[dict(label=j,title=ctx[i]['title'],text=ctx[i]['text']) for j,i in enumerate(order,1)]),ensure_ascii=False)
        body=dict(model=old['MODEL'],seed=9137,temperature=0,max_tokens=64,messages=[dict(role='system',content=old['SYSTEM']),dict(role='user',content=state)],response_format={'type':'json_schema','json_schema':{'name':'selection','schema':old['SCHEMA']}})
        return dict(cohort=cohort,dataset=ds,qid=q,body=body,body_sha256=jev.sha(json.dumps(body)),displayed_positions=order)
    controls=read(ORIGINAL/'tasks.jsonl')
    for ds in DS:
        tested=next(t for t in controls if t['cohort']=='dev' and t['dataset']==ds)
        row=next(r for r in read(STUDY/'validation'/(ds+'.jsonl')) if r['question_id']==tested['qid'])
        actual=make(ds,row,'dev');assert all(actual[k]==tested[k] for k in ('body_sha256','displayed_positions'))
    retr=json.loads((HERE/'retrieval-provenance.json').read_bytes());rows={};by_stratum=defaultdict(list);short=[]
    for ds in DS:
        export=HERE/(ds+'.jsonl');assert digest(export)==retr['exports'][ds]['sha256']
        for row in read(export):
            q=row['question_id'];rows[ds,q]=row
            if len(row['context'])<10:short.append([ds,q]);continue
            by_stratum[ds,str(row.get('hop',0))].append(q)
    for (ds,h),qids in by_stratum.items():qids.sort(key=lambda q:hashlib.sha256((SALT+ds+'/'+q).encode()).digest())
    seen=Counter();sizes={s:len(v) for s,v in by_stratum.items()};total=sum(sizes.values());tasks=[]
    for n in range(total):
        stratum=min((s for s in sizes if seen[s]<sizes[s]),key=lambda s:(-(n+1)*sizes[s]+total*seen[s],s))
        ds,_=stratum;q=by_stratum[stratum][seen[stratum]];seen[stratum]+=1;tasks.append(make(ds,rows[ds,q],'fresh'))
    manifest=[{k:v for k,v in t.items() if k!='body'} for t in tasks]
    protocol=dict(group_freeze_sha256=digest(HERE/'frozen.json'),retriever_sha256=digest(HERE/'retrieval-provenance.json'),selector_template_sha256=digest(ORIGINAL/'frozen.json'),reader_protocol_sha256=digest(HERE/'reader-protocol.md'),core_reader_sha256=digest(HERE.parent/'second-reader/protocol.json'),
                  request_manifest_sha256=jev.sha(json.dumps(manifest,sort_keys=True)),options=252,selector_order_salt=SALT,short_pools=short,eligible_requests=total,model=old['MODEL'],model_revision='91cad51170dc346986eccefdc2dd33a9da36ead9')
    if (HERE/'requests-frozen.json').exists():
        assert json.loads((HERE/'requests-frozen.json').read_bytes())==protocol and read(HERE/'tasks.jsonl')==manifest
    else:
        write(HERE/'tasks.jsonl',manifest);write(HERE/'requests-frozen.json',protocol)
    return tasks,rows,old

if __name__=='__main__':
    tasks,_,_=prepare();print(f'{len(tasks)} blinded selector requests')
