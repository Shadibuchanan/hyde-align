"""Recover only this study's missing workers and verify their raw outputs at the deadline."""
import os
from datetime import datetime,timezone
import json
import msvcrt
from pathlib import Path

import subprocess
import sys
import time
import psutil
from cohort import HERE,write
import handoff

END=datetime.fromisoformat('2026-12-01T16:04:00+00:00')
CORE=HERE.parent/'second-reader'
VENV=HERE.parent/'rerank/.venv/Scripts/python.exe'


def now():return datetime.now(timezone.utc)

def read_json(path):return json.loads(path.read_bytes()) if path.exists() else {}

def event(kind,**fields):
    record=dict(utc=now().isoformat(timespec='seconds'),event=kind,**fields)
    with (HERE/'supervisor-events.jsonl').open('a',encoding='utf8') as out:out.write(json.dumps(record)+'\n')
    print(record,flush=True)

def exact_python(script,variant=None):
    matches=[];target=(HERE/script).resolve()
    for proc in psutil.process_iter(['name']):
        if (proc.info['name'] or '').lower() not in ('python.exe','pythonw.exe'):continue
        try:
            argv=proc.cmdline()
            for i,name in enumerate(argv[1:],1):
                if Path(name).name.lower()!=target.name.lower():continue
                candidate=Path(name) if Path(name).is_absolute() else Path(proc.cwd())/name
                if candidate.resolve()==target and (variant is None or argv[i+1:]==[variant]):matches.append(proc);break
        except (psutil.NoSuchProcess,psutil.AccessDenied,OSError):continue
    return matches

def known_pipeline(identity):
    if not identity:return []
    try:
        proc=psutil.Process(identity['pid'])
        if proc.create_time()!=identity['created']:return []
        args=proc.cmdline()
        if not any((Path(proc.cwd())/arg).resolve()==(HERE/'pipeline.py').resolve()
                   for arg in args[1:] if Path(arg).name.lower()=='pipeline.py'):return []
        return [proc]
    except (psutil.NoSuchProcess,psutil.AccessDenied,OSError):return []

def recover_own_server(last):
    if not last:return
    model=read_json(CORE/'protocol.json')['weight_file'];expected_model=(CORE/'assets'/model).resolve()
    for proc in psutil.process_iter(['name']):
        if (proc.info['name'] or '').lower()!='llama-server.exe':continue
        try:
            if proc.ppid()!=last['pid'] or proc.create_time()<last['created']:continue
            if not Path(proc.exe()).resolve().is_relative_to((CORE/'assets/llama').resolve()):continue
            argv=proc.cmdline();model_index=argv.index('-m')+1
            if Path(argv[model_index]).resolve()!=expected_model:continue
            proc.terminate();proc.wait(timeout=15);event('reaped_orphan_from_confirmed_fresh_worker',pid=proc.pid,parent=last['pid'])
        except (psutil.NoSuchProcess,psutil.AccessDenied,ValueError,IndexError):continue

def launch(script,variant=None):
    tag='pipeline' if variant is None else variant;exe=sys.executable if variant is None else str(VENV)
    with (HERE/(tag+'.log')).open('ab') as log,(HERE/(tag+'-errors.log')).open('ab') as err:
        proc=subprocess.Popen([exe,'-B','-u',str(HERE/script),*([variant] if variant else [])],cwd=HERE,stdout=log,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
    event('launched',role=tag,pid=proc.pid);return proc

def finish(status):
    for script in ('finalize.py','audit.py','analysis.py','replay.py'):
        result=subprocess.run([sys.executable,'-B',str(HERE/script)],cwd=HERE,capture_output=True,text=True,creationflags=subprocess.CREATE_NO_WINDOW)
        event('verified' if result.returncode==0 else 'verification_failed',script=script,returncode=result.returncode,output=(result.stdout if result.returncode==0 else result.stderr)[-600:])
    if not (HERE/'answer-summary.json').exists() and status!='complete':
        planned=read_json(HERE/'requests-frozen.json').get('eligible_requests',106)
        msg=f'# Fresh Qwen reader comparison\n\nThe {status} status was reached before the conditional reader could run. No three-arm answers are available for the {planned} eligible fresh questions.\n\n[Preregistered reader analysis](reader-protocol.md) · [Queue status](progress.json)\n'
        (HERE/'reader-results.md').write_bytes(msg.encode())

def cutoff():
    grace=read_json(HERE/'grace.json')
    if grace and grace.get('ends_utc')==handoff.GRACE.isoformat() and 0<grace.get('reader_outstanding',999)<=2:
        keys=handoff.db_keys(HERE/'answer.sqlite3',HERE/'answer-frozen.json')
        planned=read_json(HERE/'answer-frozen.json').get('unique_prompts',0)
        if planned and 0<=planned-len(keys)<=2:
            return handoff.GRACE
    return handoff.BOUNDARY

def supervise():
    statepath=HERE/'supervisor-state.json';state=read_json(statepath);attempts=state.setdefault('recoveries',{})
    if state.get('handoff_version')!=2:
        state.setdefault('deployment_recovery_history',[]).append(dict(previous_version=state.get('handoff_version'),recoveries=dict(attempts)))
        attempts.clear();state['handoff_version']=2
    while (cutoff()-now()).total_seconds()>17:
        progress=read_json(HERE/'progress.json');current=known_pipeline(state.get('last_pipeline')) or exact_python('pipeline.py')
        if current:
            # The global Python used by the serial worker has one exact process.
            owner=next((p for p in current if p.pid==progress.get('pid')),current[0]);state['last_pipeline']={'pid':owner.pid,'created':owner.create_time()}
        bge_done=(HERE/'bge_scores.jsonl').exists();mini_done=(HERE/'minilm_scores.jsonl').exists()
        terminal=progress.get('status') in ('complete','released-partial')
        jobs=[('bge','rank.py','bge',bge_done),('minilm','rank.py','minilm',mini_done),('pipeline','pipeline.py',None,terminal)]
        for role,script,variant,done in jobs:
            if done:continue
            matches=current if role=='pipeline' else exact_python(script,variant)
            if matches:continue
            if attempts.get(role,0)>=3:continue
            if role=='pipeline':recover_own_server(state.get('last_pipeline'))
            launch(script,variant);attempts[role]=attempts.get(role,0)+1
        state.update(pid=os.getpid(),checked_utc=now().isoformat(timespec='seconds'),phase=progress.get('status'),bge_done=bge_done,minilm_done=mini_done)
        write(statepath,state)
        if terminal and bge_done and mini_done and not current:
            finish(progress['status']);return
        time.sleep(max(0,min(30,(cutoff()-now()).total_seconds()-17)))
    # The worker's requests share this fixed cutoff. Give its context manager time to close.
    for p in exact_python('pipeline.py'):
        try:p.wait(timeout=4)
        except psutil.TimeoutExpired:
            p.terminate();p.wait(timeout=15);event('stopped_own_worker_at_cutoff',pid=p.pid)
    recover_own_server(state.get('last_pipeline'))
    phase=read_json(HERE/'progress.json').get('status','deadline')
    if phase not in ('complete','released-partial'):
        while now()<END and not handoff.publish('fresh_supervisor_time_budget'):
            time.sleep(5)
        if (HERE/'released-partial.json').exists():
            marker=read_json(HERE/'released-partial.json');phase='released-partial'
            write(HERE/'progress.json',dict(status=phase,updated_utc=now().isoformat(),pid=os.getpid(),reason=marker['reason'],
                selector_observed=marker['selector_receipts'],reader_complete_blocks=marker['reader_complete_blocks']))
    finish(phase)
    state.update(phase=phase+'_verified',checked_utc=now().isoformat(timespec='seconds'));write(statepath,state)

if __name__=='__main__':
    with (HERE/'supervisor.lock').open('ab+') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);supervise()
