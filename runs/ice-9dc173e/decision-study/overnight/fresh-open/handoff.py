"""Verify upstream release and attest the fresh raw checkpoints at handoff."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from contextlib import closing
import psutil
from cohort import HERE, read, write, digest

ARCHIVE = HERE.parent / 'local-selector'
BINARIES = (HERE.parent / 'second-reader/assets/llama').resolve()
SWITCH = datetime.fromisoformat('2026-12-01T11:00:00+00:00')
BOUNDARY = datetime.fromisoformat('2026-12-01T13:05:00+00:00')
GRACE = datetime.fromisoformat('2026-12-01T13:10:00+00:00')

def utc():
    return datetime.now(timezone.utc)

def key_digest(keys):
    return hashlib.sha256(''.join(k+'\n' for k in sorted(keys)).encode()).hexdigest()

def no_server():
    for p in psutil.process_iter(['name']):
        if (p.info['name'] or '').lower() != 'llama-server.exe':
            continue
        try:
            if Path(p.exe()).resolve().is_relative_to(BINARIES):
                return False
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            return False
    return True

def db_keys(path, frozen):
    if not path.exists():
        return set()
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        assert dict(db.execute('SELECT * FROM info'))['protocol']==digest(frozen)
        return {k for k, in db.execute('SELECT prompt FROM completions')}

def archive_ready(folder=ARCHIVE):
    flag=folder/'progress.json'
    if not flag.exists():return False
    progress=json.loads(flag.read_bytes());kind=progress.get('status')
    if kind not in ('complete','released-partial') or not no_server():return False
    plan=read(folder/'tasks.jsonl')
    keys=db_keys(folder/'checkpoint.sqlite3',folder/'frozen.json')
    if len(plan)!=240 or keys!={r['body_sha256'] for r in plan[:len(keys)]}:return False
    if kind=='complete':return len(keys)==progress['responses']==240
    path=folder/'released-partial.json'
    if not path.exists():return False
    marker=json.loads(path.read_bytes())
    expected=dict(stage='archived_local_selector',status='released-partial',protocol_sha256=digest(folder/'frozen.json'),
                  checkpoint_file='checkpoint.sqlite3',receipt_count=len(keys),balanced_questions=4*(len(keys)//4),
                  leftover_receipts=len(keys)%4,receipt_keyset_sha256=key_digest(keys))
    return (all(marker.get(k)==v for k,v in expected.items()) and len(keys)<240
            and datetime.fromisoformat(marker['released_utc'])<=utc())

def publish(reason, folder=HERE):
    if not no_server():return False
    sel=db_keys(folder/'selector.sqlite3',folder/'requests-frozen.json')
    answers=db_keys(folder/'answer.sqlite3',folder/'answer-frozen.json')
    requests=read(folder/'tasks.jsonl')
    assert sel=={r['body_sha256'] for r in requests[:len(sel)]}
    plan=read(folder/'answer-tasks.jsonl') if (folder/'answer-tasks.jsonl').exists() else []
    assert answers<={r['prompt_hash'] for r in plan} and len(plan)%3==0
    blocks=0
    for i in range(0,len(plan),3):
        if not all(r['prompt_hash'] in answers for r in plan[i:i+3]):break
        blocks+=1
    marker=dict(schema='fresh-open-released-partial-v1',stage='fresh_open',status='released-partial',
                released_utc=utc().isoformat(),reason=reason,frozen_sha256=digest(folder/'requests-frozen.json'),
                eligible_questions=len(requests),selector_target=len(requests),selector_receipts=len(sel),
                selector_keyset_sha256=key_digest(sel),reader_receipts=len(answers),reader_keyset_sha256=key_digest(answers),
                reader_complete_blocks=blocks,reader_planned_questions=len(plan)//3,no_live_server=True)
    write(folder/'released-partial.json',marker)
    return marker
