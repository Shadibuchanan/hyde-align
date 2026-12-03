"""Check stage admission, raw counts and incomplete question handling on isolated files."""
from datetime import timedelta
import json
from pathlib import Path
import sqlite3
from contextlib import closing
import tempfile
import threading
from unittest.mock import patch
import handoff
from cohort import write,digest

def fixture_db(path,identity,keys):
    with closing(sqlite3.connect(path)) as db:
        db.execute('CREATE TABLE info(key,value)')
        db.execute('INSERT INTO info VALUES(?,?)',('protocol',identity))
        db.execute('CREATE TABLE completions(prompt PRIMARY KEY,value)')
        db.executemany('INSERT INTO completions VALUES(?,?)',[(k,'{}') for k in keys])
        db.commit()

def main():
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'status.json';write(path,{'n':1})
        held=path.open('rb')
        timer=threading.Timer(.4,held.close);timer.start()
        try:write(path,{'n':2})
        finally:timer.join();held.close()
        assert json.loads(path.read_bytes())=={'n':2} and not list(path.parent.glob('*.tmp'))
    with tempfile.TemporaryDirectory() as top,patch.object(handoff,'no_server',return_value=True):
        folder=Path(top);write(folder/'frozen.json',{'pin':1});pin=digest(folder/'frozen.json')
        keys=[f'k{i}' for i in range(240)];write(folder/'tasks.jsonl',[{'body_sha256':k} for k in keys]);fixture_db(folder/'checkpoint.sqlite3',pin,keys[:5])
        write(folder/'progress.json',{'status':'released-partial'})
        release=dict(stage='archived_local_selector',status='released-partial',protocol_sha256=pin,checkpoint_file='checkpoint.sqlite3',receipt_count=5,balanced_questions=4,leftover_receipts=1,receipt_keyset_sha256=handoff.key_digest(keys[:5]),released_utc=handoff.utc().isoformat())
        assert not handoff.archive_ready(folder)
        write(folder/'released-partial.json',release);assert handoff.archive_ready(folder)
        write(folder/'released-partial.json',dict(release,receipt_count=6));assert not handoff.archive_ready(folder)
        with patch.object(handoff,'no_server',return_value=False):
            write(folder/'released-partial.json',release);assert not handoff.archive_ready(folder)
        write(folder/'requests-frozen.json',{'pin':2});write(folder/'answer-frozen.json',{'pin':3})
        fixture_db(folder/'selector.sqlite3',digest(folder/'requests-frozen.json'),keys[:5])
        fixture_db(folder/'answer.sqlite3',digest(folder/'answer-frozen.json'),['a','b','c'])
        write(folder/'answer-tasks.jsonl',[{'prompt_hash':v} for v in ['a','a','b','c','d','d']])
        marker=handoff.publish('fixture',folder)
        assert marker['reader_complete_blocks']==1 and marker['reader_planned_questions']==2
        assert marker['selector_receipts']==5 and marker['reader_receipts']==3
        assert marker['reader_keyset_sha256']==handoff.key_digest(['c','a','b'])
    print('Archive receipt verification, endpoint exclusion, fresh raw hashes, and three-arm partial block counts passed.')

if __name__=='__main__':main()
