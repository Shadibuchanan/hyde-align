"""Retry PACE, dispatch immutable batches, collect terminal checkpoints, and rescore."""
import argparse
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
ROOT = 'scratch/hyde-align/milestone-9dc173e'
REL = 'runs/ice-9dc173e/decision-study/overnight/reader'
OPTIONS = ['-o','BatchMode=yes','-o','ConnectTimeout=8','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=2']
SOURCES = ('decision','oracle','rerank')


def ssh(command, data=None):
    p = subprocess.run(['ssh',*OPTIONS,'pace-ice',command], input=data, capture_output=True, timeout=90)
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors='replace').strip() or f'SSH returned {p.returncode}')
    return p.stdout


def log(message):
    print(dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),message,flush=True)


def stage(batch):
    folder = HERE/'batches'/batch
    state = folder/'collector.json'
    saved = json.loads(state.read_bytes()) if state.exists() else {}
    if saved.get('state') == 'COMPLETED':
        return True
    if not (folder/'tasks.jsonl').exists():
        return False
    files = [HERE/'infer.py',HERE/'reader.sbatch',folder/'tasks.jsonl',folder/'configs.json']
    digest = hashlib.sha256(b''.join(f.read_bytes() for f in files)).hexdigest()
    remote = f'{REL}/batches/{batch}'
    published = f'{remote}/{digest}.ready'
    if not saved.get('job'):
        found = ssh(f'cd {ROOT} && mkdir -p {remote} && if test -f {published}; then echo yes; fi')
        if not found.strip():
            archive = io.BytesIO()
            with tarfile.open(fileobj=archive,mode='w:gz') as tar:
                for f in files:
                    tar.add(f,arcname=f.relative_to(HERE).as_posix(),recursive=False)
            checks = ' && '.join(f"test $(sha256sum {REL}/{f.relative_to(HERE).as_posix()} | cut -d' ' -f1) = {hashlib.sha256(f.read_bytes()).hexdigest()}" for f in files)
            ssh(f'cd {ROOT} && tar -xz -C {REL} && {checks} && touch {published}',archive.getvalue())
        previous = saved.get('attempt',0)
        if previous >= 3:
            log(f'{batch} exhausted three scheduler attempts. See collector.json.')
            return False
        stamp = f'{remote}/{digest}.attempt{previous+1}'
        command = f'cd {ROOT} && (flock -x 9 || exit 1; if ! test -s {stamp}; then sbatch --parsable {REL}/reader.sbatch {batch} > {stamp}.tmp && mv {stamp}.tmp {stamp} || exit 1; fi; cat {stamp}) 9>{remote}/submit.lock'
        job = ssh(command).decode().strip().split(';')[0]
        if not job.isdigit():
            raise ValueError(f'Invalid job ID {job!r}')
        saved.update(job=job,state='SUBMITTED',attempt=previous+1,history=[*saved.get('history',[]),job])
        state.write_text(json.dumps(saved,indent=2))
        log(f'Submitted {batch} as {job}')
    job = saved['job']
    status = ssh(f'sacct -nXP -j {job} -o State,Elapsed,ExitCode').decode().strip().splitlines()
    if not status:
        return False
    label = status[0].split('|')[0].split()[0]
    if label != saved.get('state'):
        log(f'{batch} {job} {status[0]}')
    if label in ('PENDING','RUNNING','CONFIGURING','COMPLETING','REQUEUED','SUSPENDED'):
        saved.update(state=label)
        state.write_text(json.dumps(saved,indent=2))
        return False
    flags = ssh(f'cd {ROOT}/{remote} && if test -f outputs/completions.sqlite3; then echo yes; fi').strip()
    if flags:
        out = folder/'outputs'
        out.mkdir(exist_ok=True)
        for f in ['provenance.json','completions.sqlite3']:
            blob = ssh(f'cd {ROOT}/{remote} && cat outputs/{f}')
            tmp = out/(f+'.tmp')
            tmp.write_bytes(blob)
            if f.endswith('sqlite3'):
                with sqlite3.connect(tmp.resolve().as_uri()+'?mode=ro', uri=True) as db:
                    count = db.execute('SELECT COUNT(*) FROM completions').fetchone()[0]
                    expected = len((folder/'tasks.jsonl').read_text(encoding='utf8').splitlines())
                    if not (count == expected if label == 'COMPLETED' else count <= expected):
                        raise ValueError(f'{batch}: {count} completions vs {expected} expected')
            else:
                json.loads(blob)
            tmp.replace(out/f)
    elif label == 'COMPLETED':
        raise ValueError(f'Completed job {job} lacks its database')
    for name in [f'study-reader-{job}.log',f'vllm-{job}.log']:
        (folder/name).write_bytes(ssh(f'cd {ROOT}/{REL} && if test -f {name}; then tail -c 65536 {name}; fi'))
    saved.update(state=label)
    if label != 'COMPLETED':
        saved.update(job=None)
    state.write_text(json.dumps(saved,indent=2))
    return label == 'COMPLETED'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--until', default='2026-12-01T16:04:00+00:00')
    parser.add_argument('--interval', type=int, default=120)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    until = dt.datetime.fromisoformat(args.until)
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    while dt.datetime.now(dt.timezone.utc) < until:
        ready = [s for s in SOURCES if (HERE.parent/s/'selections.jsonl').is_file()]
        try:
            if len(ready) == len(SOURCES) and not (HERE/'batches/selectors/tasks.jsonl').exists():
                subprocess.run([sys.executable,'-B',str(HERE/'study.py'),'--sources',*ready,'--batch','selectors'],check=True)
            complete = [stage(batch) for batch in ('dev-all-ten','selectors')]
            if any(complete) or any((HERE/'batches').glob('*/outputs/completions.sqlite3')):
                subprocess.run([sys.executable,'-B',str(HERE/'study.py'),'--sources',*ready],check=True)
            if all(complete):
                log('Both batches collected and scored')
                return
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, sqlite3.Error) as exc:
            log(str(exc))
        if args.once:
            break
        remaining = (until - dt.datetime.now(dt.timezone.utc)).total_seconds()
        if remaining > 0:
            time.sleep(min(args.interval,remaining))

if __name__ == '__main__':
    main()
