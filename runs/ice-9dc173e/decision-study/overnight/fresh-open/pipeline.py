"""Drive fresh selection and conditional reader comparisons on one serial local backend."""
from contextlib import closing
from datetime import datetime, timezone
import ctypes
import json
import msvcrt
import os
import sqlite3
import sys
import time
from cohort import HERE, DS, read, write, digest
from requests_frozen import ORIGINAL,prepare
import analysis

CORE=HERE.parent/'second-reader'
sys.path.insert(0,str(CORE))
from worker import api,remaining,server,verify_runtime,generate
from experiment import plan,ac


def status(state,**extra):
    write(HERE/'progress.json',dict(status=state,pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat(),deadline_utc='2026-12-01T16:04:00+00:00',fresh_boundary_utc='2026-12-01T13:05:00+00:00',**extra))

def wait_for(when,state):
    baseline_state=None
    while remaining()>0 and not when():
        if state=='queued_after_previous_qwen_selector':
            present=tuple((HERE/(m+'_scores.jsonl')).exists() for m in ('minilm','bge'))
            if baseline_state!=present:
                analysis.evidence();baseline_state=present
        status(state);time.sleep(max(0,min(45,remaining())))
    return remaining()>0

def ready():
    path=ORIGINAL/'progress.json'
    if not path.exists():return False
    state=json.loads(path.read_bytes())
    if state['status']!='complete':return False
    assert state['responses']==240 and len(analysis.cache(ORIGINAL/'checkpoint.sqlite3'))==240
    return True

def init_db(db,identity):
    db.execute('CREATE TABLE IF NOT EXISTS info(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
    db.execute('CREATE TABLE IF NOT EXISTS completions(prompt TEXT PRIMARY KEY,value TEXT NOT NULL)')
    db.execute("INSERT OR IGNORE INTO info VALUES('protocol',?)",(identity,));db.commit()
    if dict(db.execute('SELECT * FROM info'))['protocol']!=identity:raise ValueError('Checkpoint protocol differs')

def select(url,tasks,original,keep_going=None):
    dbpath=HERE/'selector.sqlite3';pin=digest(HERE/'requests-frozen.json')
    with closing(sqlite3.connect(dbpath)) as db:
        init_db(db,pin);completed=analysis.cache(dbpath)
        for t in tasks:
            h=t['body_sha256']
            if h in completed:continue
            if keep_going is not None and not keep_going(completed):break
            if remaining()<=0:break
            status('selecting',qid=t['qid'],observed=len(completed),target=len(tasks));start=time.monotonic();receipt=api(url+'/v1/chat/completions',t['body'],timeout=360);choice=receipt['choices'][0]
            assert choice['finish_reason'] in ('length','stop') and receipt['model']==original['MODEL']
            try:labels=list(original['jev'].OPTIONS[json.loads(choice['message']['content'])['evidence_set']])
            except (KeyError,ValueError,TypeError):labels=[]
            indices=sorted(t['displayed_positions'][j-1] for j in labels) if labels else list(range(5));v=dict(body_sha256=h,labels=labels,indices=indices,fallback=not labels,receipt=receipt,seconds=time.monotonic()-start,completed_utc=datetime.now(timezone.utc).isoformat())
            db.execute('INSERT INTO completions VALUES (?,?)',(h,json.dumps(v)));db.commit();completed[h]=v
            write(HERE/'selections.jsonl',[dict(cohort='fresh',dataset=x['dataset'],qid=x['qid'],indices=completed[x['body_sha256']]['indices']) for x in tasks if x['body_sha256'] in completed]);print('selection',len(completed),'/',len(tasks),flush=True)
            if len(completed)%12==0 and keep_going is None:analysis.evidence()
    return completed

def reader_plan(tasks,rows,chosen):
    prefix_path=HERE/'reader-prefix.json'
    if prefix_path.exists():
        prefix=json.loads(prefix_path.read_bytes())
        assert prefix['body_hashes']==[t['body_sha256'] for t in tasks[:len(prefix['body_hashes'])]]
        tasks=tasks[:len(prefix['body_hashes'])]
    bge_file=HERE/'bge_scores.jsonl';student_file=HERE.parent/'student/fresh-selections.jsonl'
    bge={(t['dataset'],t['qid']):t['indices'] for t in read(bge_file)};student={(t['dataset'],t['qid']):t['arms']['full'] for t in read(student_file)}
    _,config,scorer=plan();out=[];physical={}
    for t in tasks:
        k=t['dataset'],t['qid'];r=rows[k];ds,q=k
        arms={'qwen':chosen[t['body_sha256']]['indices'],'bge':bge[k],'student':student[k]}
        for arm in sorted(arms,key=lambda a:ac.sha('fresh-open-reader-arm-v1/'+q+'/'+a)):
            indices=arms[arm];assert len(indices)==5 and indices==sorted(set(indices)) and all(0<=i<10 for i in indices)
            ctx=ac.context_bytes([r['context'][i] for i in indices]);p=scorer['PROMPTS'][ds].format(context=ctx,question=r['question']);h=ac.sha(p)
            assert physical.setdefault(h,(ds,q,indices))==(ds,q,indices)
            out.append(dict(dataset=ds,qid=q,group=r['group'],hop=r.get('hop'),arm=arm,indices=indices,prompt=p,prompt_hash=h,refs=r['references']))
    manifest=[{k:v for k,v in t.items() if k not in ('prompt','refs')} for t in out]
    pin=dict(declared_protocol_sha256=digest(HERE/'reader-protocol.md'),core_reader_sha256=digest(CORE/'protocol.json'),selector_sha256=digest(HERE/'selections.jsonl'),bge_sha256=digest(bge_file),student_sha256=digest(student_file),tasks_sha256=ac.digest(manifest),unique_prompts=len(physical),outcomes=len(out),questions=len(tasks))
    if (HERE/'answer-frozen.json').exists():assert json.loads((HERE/'answer-frozen.json').read_bytes())==pin and read(HERE/'answer-tasks.jsonl')==manifest
    else:write(HERE/'answer-tasks.jsonl',manifest);write(HERE/'answer-frozen.json',pin)
    return out,config,scorer

def run_reader(url,tasks,config,scorer,on_request=None):
    dbpath=HERE/'answer.sqlite3'
    with closing(sqlite3.connect(dbpath)) as db:
        init_db(db,digest(HERE/'answer-frozen.json'));completed=analysis.cache(dbpath);total=len({t['prompt_hash'] for t in tasks})
        for i,t in enumerate(tasks):
            h=t['prompt_hash']
            if on_request is not None:on_request(completed,total)
            if remaining()<=0:break
            if h not in completed:
                status('reading',qid=t['qid'],physical_observed=len(completed),physical_target=total);v=generate(url,t,config,scorer);db.execute('INSERT INTO completions VALUES (?,?)',(h,json.dumps(v)));db.commit();completed[h]=v
                print('answer',len(completed),'/',total,flush=True)
            if (i+1)%30==0 and remaining()>300:analysis.answers(tasks,completed,config,scorer,ac,'running')
    state='complete' if len(completed)==total else 'deadline'
    if on_request is None:analysis.answers(tasks,completed,config,scorer,ac,state)
    return state

def main():
    if not wait_for(lambda:(HERE/'retrieval-provenance.json').exists(),'waiting_for_retriever'):
        status('deadline_before_retrieval');return
    tasks,rows,original=prepare();analysis.evidence()
    if not wait_for(ready,'queued_after_previous_qwen_selector'):
        analysis.evidence();status('deadline_before_fresh_selector',questions=len(tasks));return
    verify_runtime();failures=0
    while remaining()>0 and failures<6:
        try:
            terminal=None
            with server() as (url,pid):
                done=select(url,tasks,original);analysis.evidence()
                if len(done)<len(tasks):status('deadline_in_selector',observed=len(done),target=len(tasks));return
                if (HERE/'bge_scores.jsonl').exists() and (HERE.parent/'student/fresh-selections.jsonl').exists():
                    work,config,scorer=reader_plan(tasks,rows,done);state=run_reader(url,work,config,scorer)
                    terminal=(state,len(done),len(work))
            if terminal:
                final_state,selected,planned=terminal
                status(final_state,selector_observed=selected,reader_planned=planned);return
            if not wait_for(lambda:(HERE/'bge_scores.jsonl').exists() and (HERE.parent/'student/fresh-selections.jsonl').exists(),'selector_complete_waiting_for_reader_baselines'):
                status('deadline_before_conditional_reader',selector_observed=len(done));return
        except (AssertionError,OSError,RuntimeError,TimeoutError,ValueError,KeyError) as exc:
            failures+=1;status('retrying',error=repr(exc),attempt=failures);print(repr(exc),flush=True);time.sleep(max(0,min(30,5*failures,remaining())))
    analysis.evidence();status('deadline' if remaining()<=0 else 'blocked',attempts=failures)

if __name__=='__main__':
    with (HERE/'worker.lock').open('ab+') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        awake=ctypes.windll.kernel32.SetThreadExecutionState
        awake.argtypes=[ctypes.c_uint];awake.restype=ctypes.c_uint
        if not awake(0x80000001):print('Windows did not grant the temporary keep-awake request.',flush=True)
        try:
            from resource_schedule import run
            run(sys.modules[__name__])
        finally:awake(0x80000000)
