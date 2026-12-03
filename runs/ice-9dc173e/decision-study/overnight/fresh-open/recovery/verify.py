"""Exercise the admission gate and secondary-only reporting with temporary checkpoints."""
from contextlib import closing
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import fill
from cohort import write

def raw(path, pin, keys, sized=False):
    with closing(sqlite3.connect(path)) as db:
        db.execute('create table info (key,value)')
        db.execute('insert into info values (?,?)',('protocol',fill.digest(pin)))
        if sized:
            db.execute('create table completions (size,prompt)')
            db.executemany('insert into completions values (?,?)',keys)
        else:
            db.execute('create table completions (prompt)')
            db.executemany('insert into completions values (?)',[(k,) for k in keys])
        db.commit()

def verify_gate(root):
    fresh, size, rot = [root/n for n in ('fresh-open','reader-size','display-control')]
    for d in (fresh,size,rot):d.mkdir()
    for d,st in ((fresh,'released-partial'),(size,'complete'),(rot,'complete')):write(d/'progress.json',dict(status=st))
    for f in (fresh/'requests-frozen.json',size/'frozen.json',rot/'frozen.json'):write(f,{})
    write(fresh/'answer-frozen.json',dict(unique_prompts=185))
    ss={str(i) for i in range(64)}; ans={str(i) for i in range(185)}
    raw(fresh/'selector.sqlite3',fresh/'requests-frozen.json',ss)
    raw(fresh/'answer.sqlite3',fresh/'answer-frozen.json',ans)
    write(fresh/'released-partial.json',dict(selector_keyset_sha256=fill.handoff.key_digest(ss),reader_keyset_sha256=fill.handoff.key_digest(ans),
          reader_complete_blocks=64,frozen_sha256=fill.digest(fresh/'requests-frozen.json')))
    sz=[str(i) for i in range(234)]; r=[str(i) for i in range(32)]
    write(size/'tasks.jsonl',[dict(prompt_hash=h) for h in sz])
    write(rot/'tasks.jsonl',[dict(body_sha256=h) for h in r])
    raw(size/'checkpoint.sqlite3',size/'frozen.json',[(s,h) for s in ('1.5B','3B') for h in sz],sized=True)
    raw(rot/'rotation.sqlite3',rot/'frozen.json',r)
    with patch.object(fill,'UP',root),patch.object(fill,'HERE',fresh),patch.object(fill.handoff,'no_server',return_value=True):
        assert fill.gate()[0]
        with patch.object(fill.handoff,'no_server',return_value=False):assert not fill.gate()[0]
        write(size/'progress.json',dict(status='released-partial'))
        assert not fill.gate()[0]
        write(size/'progress.json',dict(status='complete'))
        with closing(sqlite3.connect(rot/'rotation.sqlite3')) as db:
            db.execute('delete from completions where prompt=?',('28',));db.commit()
        try:fill.gate()
        except AssertionError:pass
        else:raise AssertionError('Missing rotation receipt admitted')

def verify_scoring(root):
    data=fill.inputs()
    selected,_=fill.check_primary(data)
    tasks,_,old,_,_,_,_=data
    # Only the temporary duplicate receives a placeholder response for the next question.
    with patch.object(fill,'OUT',root),closing(fill.open_db('fixture')) as db:
        item=fill.score(db,data,'check')
        assert item['recovery_selectors']==0
        assert sum(v['evidence']['n'] for v in item['scopes']['all_available_secondary'].values())==64
        assert sum(v['evidence']['n'] for v in item['scopes']['recovery_only'].values())==0
        t=tasks[64];record=next(iter(selected.values()))['receipt']
        value=dict(**fill.parse_selection(t,record,old),receipt=record)
        fill.store(db,'selectors',t['body_sha256'],value)
        after=fill.score(db,data,'check')
        suffix=after['scopes']['recovery_only'][t['dataset']]
        assert suffix['evidence']['n']==1 and suffix['answers']['n']==0
        assert after['recovery_physical_reader_receipts']==0 and after['recovery_selectors']==1

def replay_published():
    real=fill.OUT
    pin=fill.identity()
    phase=fill.load(real/'progress.json')['status']
    assert phase in ('complete','deadline')
    uri=(real/'checkpoint.sqlite3').resolve().as_uri()+'?mode=ro'
    with closing(sqlite3.connect(uri,uri=True)) as db, TemporaryDirectory() as tmp:
        assert db.execute('pragma quick_check').fetchone()==('ok',)
        assert dict(db.execute('select * from info'))['protocol']==pin
        location=Path(tmp)
        with patch.object(fill,'OUT',location):
            summary=fill.score(db,fill.inputs(),phase)
        for name in ('summary.json','per-question.jsonl','results.md'):
            assert (real/name).read_bytes()==(location/name).read_bytes()
        print('All serialized secondary results reproduced byte for byte from verified raw receipts.')
        print('Selectors:',summary['recovery_selectors'],'distinct reader receipts:',summary['recovery_physical_reader_receipts'])

if __name__=='__main__' and '--published' in sys.argv:
    replay_published()
elif __name__=='__main__':
    with TemporaryDirectory() as tmp:
        root=Path(tmp);verify_gate(root);verify_scoring(root)
    print('Verified full upstream raw gate, live-server exclusion, missing-receipt rejection, suffix scoring, and primary-only reconstruction.')
