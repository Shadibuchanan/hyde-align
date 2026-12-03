"""Measure the active fresh server and bound transport waits to the stage window."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import threading
import time
from urllib.error import URLError
import psutil
from cohort import HERE
import handoff

def record(kind,**fields):
    with (HERE/'runtime-events.jsonl').open('a',encoding='utf8') as stream:
        stream.write(json.dumps(dict(utc=handoff.utc().isoformat(),event=kind,**fields))+'\n')

@contextmanager
def guard(p,worker,pid,url):
    process=psutil.Process(pid)
    created=process.create_time()
    model=json.loads((p.CORE/'protocol.json').read_bytes())['weight_file']
    def verify():
        if process.create_time()!=created or process.ppid()!=os.getpid():raise RuntimeError('Fresh server parent identity changed')
        args=process.cmdline()
        if not Path(process.exe()).resolve().is_relative_to(handoff.BINARIES) or Path(args[args.index('-m')+1]).resolve()!=(p.CORE/'assets'/model).resolve():
            raise RuntimeError('Fresh server executable or weights differ')
    verify()
    stop=threading.Event();active={'id':None,'slow':False,'counter':0}
    def promote(reason,**fields):
        verify()
        old=process.nice()
        if old in (psutil.BELOW_NORMAL_PRIORITY_CLASS,psutil.IDLE_PRIORITY_CLASS):
            process.nice(psutil.NORMAL_PRIORITY_CLASS)
        active['slow']=True
        record('fresh_server_scheduling',pid=pid,reason=reason,old=int(old),current=int(process.nice()),**fields)
    def meter():
        while not stop.is_set():
            token=active['id'];wall=time.monotonic()
            try:
                before=process.cpu_times()
                if stop.wait(60):return
                after=process.cpu_times();seconds=after.user+after.system-before.user-before.system
                duration=time.monotonic()-wall
                if token is not None and active['id']==token and seconds<duration*(0.5/60) and not active['slow']:
                    promote('active_request_starvation',wall_seconds=round(duration,2),cpu_seconds=round(seconds,4))
            except (psutil.NoSuchProcess,psutil.AccessDenied,RuntimeError) as exc:
                record('fresh_monitor_stopped',pid=pid,reason=repr(exc));return
    thread=threading.Thread(target=meter,daemon=True)
    base=worker.api
    local=p.api
    prior_partial=(handoff.ARCHIVE/'released-partial.json').is_file()
    timeout_path=HERE/'fresh-timeout.json'
    previous=json.loads(timeout_path.read_bytes()).get('timeout_count',0) if timeout_path.exists() else 0
    prior_timeout=previous>0
    if previous>=2:promote('repeated_verified_fresh_request_timeouts')
    def bounded(endpoint,body=None,timeout=300):
        if endpoint!=url+'/v1/chat/completions':return base(endpoint,body,timeout=timeout)
        active['counter']+=1;active['id']=active['counter']
        limit=1200 if active['slow'] or prior_timeout or prior_partial else timeout
        # The caller's wall budget and the backend's fixed END remain authoritative.
        limit=min(limit,max(.2,worker.remaining()))
        schema=((body or {}).get('response_format') or {}).get('json_schema',{}).get('name')
        if schema=='selection' and (active['slow'] or prior_partial or prior_timeout):
            observed=json.loads((HERE/'progress.json').read_bytes()).get('observed',0)
            until_switch=(handoff.SWITCH-handoff.utc()).total_seconds()+(1800 if observed<4 else 0)
            if observed and until_switch>0:limit=min(limit,max(.2,until_switch))
        if active['id']==1 or limit>timeout:
            record('fresh_transport_budget',pid=pid,timeout_seconds=round(limit,2),archive_partial=prior_partial,
                   fresh_starvation=active['slow'],prior_timeout=prior_timeout)
        try:return base(endpoint,body,timeout=limit)
        except (TimeoutError,URLError,ConnectionError) as exc:
            from cohort import write
            timed=isinstance(exc,TimeoutError) or isinstance(getattr(exc,'reason',None),TimeoutError)
            if timed:write(timeout_path,dict(pid=pid,utc=handoff.utc().isoformat(),error=repr(exc),timeout_count=previous+1))
            record('fresh_transport_failed',pid=pid,reason=repr(exc));raise
        finally:active['id']=None
    p.api=worker.api=bounded
    thread.start()
    try:yield
    finally:
        stop.set();thread.join(timeout=1);worker.api=base;p.api=local
