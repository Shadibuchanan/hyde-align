"""Reload only the idle fresh scheduling processes after a protocol amendment."""
import json
import os
import subprocess
import sys
import psutil
from cohort import HERE
from supervise import exact_python

def main():
    state=json.loads((HERE/'progress.json').read_bytes())
    if state['status']!='queued_after_previous_qwen_selector':
        raise RuntimeError(f"Fresh worker is not parked: {state['status']}")
    workers=exact_python('pipeline.py');supervisors=exact_python('supervise.py')
    if len(workers)>1 or len(supervisors)>1 or any(p.pid!=state['pid'] for p in workers):
        raise RuntimeError('Duplicate or unexpected process identity')
    ids={p.pid for p in workers}
    if any(p.info['ppid'] in ids and (p.info['name'] or '').lower()=='llama-server.exe' for p in psutil.process_iter(['ppid','name'])):
        raise RuntimeError('Fresh worker has a live model server')
    for p in supervisors+workers:
        try:p.terminate();p.wait(timeout=20)
        except psutil.NoSuchProcess:pass
    if exact_python('pipeline.py') or exact_python('supervise.py'):
        raise RuntimeError('Old fresh workers are still present')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1')
    with (HERE/'supervisor.log').open('ab') as out,(HERE/'supervisor-errors.log').open('ab') as err:
        p=subprocess.Popen([sys.executable,'-B','-u',str(HERE/'supervise.py')],cwd=HERE,env=env,
               stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
    print(f'Replaced parked fresh supervisor with PID {p.pid}')

if __name__=='__main__':main()
