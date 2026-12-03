"""Answer only the prespecified fresh suffix after every earlier model has finished."""
from contextlib import closing
from datetime import datetime, timezone
import json
import msvcrt
import os
from pathlib import Path
import sqlite3
from statistics import median
import sys
import time

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
import analysis
import handoff
import pipeline
from cohort import HERE, read, write, digest
from requests_frozen import prepare
import worker

UP = HERE.parent
FINISH = datetime.fromisoformat('2026-12-01T16:03:35+00:00')
PINS = ['requests-frozen.json', 'reader-prefix.json', 'answer-frozen.json',
        'tasks.jsonl', 'answer-tasks.jsonl', 'bge_scores.jsonl',
        '../student/fresh-selections.jsonl', '../second-reader/protocol.json',
        '../reader-size/frozen.json', '../display-control/frozen.json', 'recovery/protocol.md']

def now():
    return datetime.now(timezone.utc)

def load(path):
    return json.loads(path.read_bytes())

def state(status, **values):
    write(OUT / 'progress.json', dict(status=status, pid=os.getpid(), updated_utc=now().isoformat(), **values))

def identity():
    frozen = {p: digest(HERE / p) for p in PINS}
    requests = read(HERE / 'tasks.jsonl')
    primary = load(HERE / 'reader-prefix.json')['body_hashes']
    assert len(primary) == 64 and len(requests) == 106
    assert primary == [r['body_sha256'] for r in requests[:64]]
    value = dict(sources=frozen, primary_questions=64, secondary_questions=42,
                 suffix=[r['body_sha256'] for r in requests[64:]], deadline_utc='2026-12-01T16:04:00+00:00')
    pin = OUT / 'frozen.json'
    if pin.exists():
        assert load(pin) == value
    else:
        write(pin, value)
    return digest(pin)

def inputs():
    tasks, rows, old = prepare()
    config = load(UP / 'second-reader/protocol.json')
    _, base_config, scorer = pipeline.plan()
    assert config == json.loads(json.dumps(base_config))
    bge = {(r['dataset'],r['qid']): r['indices'] for r in read(HERE / 'bge_scores.jsonl')}
    student = {(r['dataset'],r['qid']): r['arms']['full'] for r in read(UP / 'student/fresh-selections.jsonl')}
    return tasks, rows, old, config, scorer, bge, student

def reader_tasks(t, row, indices, bge, student, scorer):
    ds, q = t['dataset'], t['qid']
    arms = dict(qwen=indices, bge=bge[ds,q], student=student[ds,q])
    out = []
    for arm in sorted(arms, key=lambda a: pipeline.ac.sha('fresh-open-reader-arm-v1/'+q+'/'+a)):
        positions = arms[arm]
        assert positions == sorted(set(positions)) and len(positions) == 5 and min(positions)>=0 and max(positions)<10
        ctx = pipeline.ac.context_bytes([row['context'][i] for i in positions])
        prompt = scorer['PROMPTS'][ds].format(context=ctx, question=row['question'])
        out.append(dict(dataset=ds, qid=q, group=row['group'], hop=row.get('hop'), arm=arm, indices=positions,
                        prompt=prompt, prompt_hash=pipeline.ac.sha(prompt), refs=row['references']))
    return out

def parse_selection(t, receipt, old):
    choice = receipt['choices'][0]
    assert choice['finish_reason'] in ('stop','length') and receipt['model'] == old['MODEL']
    try:
        labels = list(old['jev'].OPTIONS[json.loads(choice['message']['content'])['evidence_set']])
    except (KeyError, ValueError, TypeError):
        labels = []
    indices = sorted(t['displayed_positions'][i-1] for i in labels) if labels else list(range(5))
    return dict(body_sha256=t['body_sha256'], labels=labels, indices=indices, fallback=not labels)

def check_primary(data):
    tasks, rows, old, _, scorer, bge, student = data
    selected = analysis.cache(HERE / 'selector.sqlite3')
    manifested = read(HERE / 'answer-tasks.jsonl')
    assert set(selected) == {t['body_sha256'] for t in tasks[:64]}
    work = []
    for t in tasks[:64]:
        stored = selected[t['body_sha256']]
        decoded = parse_selection(t, stored['receipt'], old)
        assert all(stored[k] == v for k,v in decoded.items())
        row = rows[t['dataset'],t['qid']]
        work.extend(reader_tasks(t, row, decoded['indices'], bge, student, scorer))
    assert [{k:v for k,v in t.items() if k not in ('prompt','refs')} for t in work] == manifested
    return selected, work

def gate():
    size, rotation = UP/'reader-size', UP/'display-control'
    for folder, expected in ((HERE,'released-partial'), (size,'complete'), (rotation,'complete')):
        if not (folder/'progress.json').exists() or load(folder/'progress.json').get('status') != expected:
            return False, folder.name
    if not handoff.no_server():
        return False, 'earlier server still running'
    sel = handoff.db_keys(HERE/'selector.sqlite3', HERE/'requests-frozen.json')
    ans = handoff.db_keys(HERE/'answer.sqlite3', HERE/'answer-frozen.json')
    size_plan = {r['prompt_hash'] for r in read(size/'tasks.jsonl')}
    rotated = {r['body_sha256'] for r in read(rotation/'tasks.jsonl')}
    marker = load(HERE/'released-partial.json')
    assert marker['selector_keyset_sha256'] == handoff.key_digest(sel) and marker['reader_keyset_sha256'] == handoff.key_digest(ans)
    assert marker['reader_complete_blocks'] == 64 and len(ans) == load(HERE/'answer-frozen.json')['unique_prompts']
    assert marker['frozen_sha256'] == digest(HERE/'requests-frozen.json')
    with closing(sqlite3.connect((size/'checkpoint.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)) as db:
        assert dict(db.execute('select * from info'))['protocol'] == digest(size/'frozen.json')
        actual = set(db.execute('select size,prompt from completions'))
    assert len(size_plan) == 234 and actual == {(s,h) for s in ('1.5B','3B') for h in size_plan}
    assert len(rotated) == 32 and handoff.db_keys(rotation/'rotation.sqlite3',rotation/'frozen.json') == rotated
    return True, 'verified complete higher-priority stages'

def open_db(pin):
    db = sqlite3.connect(OUT/'checkpoint.sqlite3')
    db.execute('CREATE TABLE IF NOT EXISTS info(key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    db.execute("INSERT OR IGNORE INTO info VALUES ('protocol',?)",(pin,))
    assert dict(db.execute('SELECT * FROM info'))['protocol'] == pin
    for table in ('selectors','answers'):
        db.execute(f'CREATE TABLE IF NOT EXISTS {table}(prompt TEXT PRIMARY KEY,value TEXT NOT NULL)')
    db.commit()
    return db

def cached(db, table):
    assert table in ('selectors','answers')
    return {h:json.loads(v) for h,v in db.execute(f'SELECT prompt,value FROM {table}')}

def store(db, table, key, value):
    assert table in ('selectors','answers')
    db.execute(f'INSERT INTO {table} VALUES (?,?)',(key,json.dumps(value)))
    db.commit()

def verify_answer(t, value, config, scorer):
    raw = value['receipt']
    assert raw['model']==config['weight_file'] and value['prompt_hash']==t['prompt_hash']
    choice = raw['choices'][0]
    assert choice['finish_reason'] in ('stop','length')
    parsed, invalid = pipeline.ac.parse_output(choice['message']['content'])
    prediction = '' if parsed['insufficient'] else parsed['answer']
    expected = dict(**pipeline.ac.score(prediction,t['refs'],scorer), prediction=prediction,
                    insufficient=parsed['insufficient'],invalid_json=invalid,prompt_tokens=raw['usage']['prompt_tokens'],
                    completion_tokens=raw['usage']['completion_tokens'])
    assert all(value['score'][k]==v for k,v in expected.items())
    return expected

def score(db, data, phase):
    tasks, rows, old, config, scorer, bge, student = data
    primary, _ = check_primary(data)
    added, answers = cached(db,'selectors'), cached(db,'answers')
    first_answers = analysis.cache(HERE/'answer.sqlite3')
    assert set(added) == {t['body_sha256'] for t in tasks[64:64+len(added)]}
    allowed = set()
    per_q = []
    for i,t in enumerate(tasks):
        h = t['body_sha256']; ds,q = t['dataset'],t['qid']; row=rows[ds,q]
        item = dict(dataset=ds,qid=q,group=row['group'],source='primary' if i<64 else 'recovery',evidence={},answers={})
        record = (primary if i<64 else added).get(h)
        if record:
            decoded = parse_selection(t,record['receipt'],old)
            assert all(record[k]==v for k,v in decoded.items())
            for req in reader_tasks(t,row,decoded['indices'],bge,student,scorer):
                arm=req['arm']; key=req['prompt_hash']
                if i>=64:allowed.add(key)
                item['evidence'][arm] = analysis.metrics(row,req['indices'])['complete']
                source = first_answers if i<64 else answers
                if key in source:item['answers'][arm]=verify_answer(req,source[key],config,scorer)
        per_q.append(item)
    assert set(answers)<=allowed
    summary = dict(status=phase,primary_questions=64,recovery_target=42,recovery_selectors=len(added),
                   recovery_physical_reader_receipts=len(answers),scopes={})
    lines = ['# Secondary fresh recovery','','Results use complete matched questions. The separately sealed primary comparison covers 64 questions.','',
             '| Scope | Dataset | Eligible | Evidence pairs | Full evidence Qwen / BGE / student | Reader triples | F1 Qwen / BGE / student |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for scope in ('recovery_only','all_available_secondary'):
        summary['scopes'][scope]={}
        for ds in ('musique','qasper'):
            sample=[x for x in per_q if x['dataset']==ds and (scope=='all_available_secondary' or x['source']=='recovery')]
            results=dict(eligible=len(sample))
            for endpoint,field in (('evidence','complete'),('answers','f1')):
                matched=[x for x in sample if len(x[endpoint])==3]
                values={a:[float(x[endpoint][a] if endpoint=='evidence' else x[endpoint][a][field]) for x in matched]
                        for a in ('qwen','bge','student')}
                stats=dict(n=len(matched),pending=len(sample)-len(matched),
                           arms={a:(sum(v)/len(v) if v else None) for a,v in values.items()},paired={})
                if matched:
                    stats['paired']={a+'_minus_'+b:analysis.interval(matched,[v-w for v,w in zip(values[a],values[b])])
                                     for a,b in [('qwen','bge'),('qwen','student'),('student','bge')]}
                results[endpoint]=stats
            summary['scopes'][scope][ds]=results
            ev,an=results['evidence'],results['answers']
            counts=' / '.join(str(round(v*ev['n'])) if v is not None else '—' for v in ev['arms'].values())
            means=' / '.join(f'{v:.2%}' if v is not None else '—' for v in an['arms'].values())
            lines.append(f"| {scope} | {ds} | {len(sample)} | {ev['n']} | {counts} | {an['n']} | {means} |")
    lines+=['','[Paired differences and cluster-bootstrap intervals](summary.json) · [Verified question-level data](per-question.jsonl) · [Recovery protocol](protocol.md)']
    write(OUT/'per-question.jsonl',per_q);write(OUT/'summary.json',summary)
    (OUT/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return summary

def run():
    pin=identity()
    worker.END=FINISH
    while worker.remaining()>0:
        admitted,reason=gate()
        if admitted:break
        state('queued',awaiting=reason,recovery_target=42)
        time.sleep(min(45,max(0,worker.remaining())))
    else:
        state('no_remaining_time',recovery_target=42);return
    primary_sel=analysis.cache(HERE/'selector.sqlite3')
    primary_ans=analysis.cache(HERE/'answer.sqlite3')
    estimated=median(v['seconds'] for v in primary_sel.values())+3*median(v['wall_seconds'] for v in primary_ans.values())+60
    if worker.remaining()<estimated:
        state('insufficient_slack',seconds_available=worker.remaining(),seconds_for_one_block=estimated,recovery_target=42);return
    data=inputs();check_primary(data);worker.verify_runtime()
    tasks,rows,old,config,scorer,bge,student=data
    with closing(open_db(pin)) as db:
        attempts=0
        while worker.remaining()>0:
            selected,answers=cached(db,'selectors'),cached(db,'answers')
            try:
                assert handoff.no_server()
                with worker.server() as (url,pid):
                    for t in tasks[64:]:
                        if worker.remaining()<=0:break
                        h=t['body_sha256'];ds,q=t['dataset'],t['qid']
                        if h not in selected:
                            state('selecting',qid=q,server_pid=pid,selector_receipts=len(selected),answer_receipts=len(answers))
                            started=time.monotonic();receipt=worker.api(url+'/v1/chat/completions',t['body'],timeout=360)
                            item=dict(**parse_selection(t,receipt,old),receipt=receipt,seconds=time.monotonic()-started,completed_utc=now().isoformat())
                            store(db,'selectors',h,item);selected[h]=item
                        for req in reader_tasks(t,rows[ds,q],selected[h]['indices'],bge,student,scorer):
                            key=req['prompt_hash']
                            if worker.remaining()<=0:break
                            if key in answers:continue
                            state('reading',qid=q,server_pid=pid,selector_receipts=len(selected),answer_receipts=len(answers))
                            result=worker.generate(url,req,config,scorer);verify_answer(req,result,config,scorer)
                            store(db,'answers',key,result);answers[key]=result
                        if len(selected)%6==0:score(db,data,'running')
                done=score(db,data,'observed')
                n=sum(v['answers']['n'] for v in done['scopes']['recovery_only'].values())
                phase='complete' if n==42 else 'deadline'
                score(db,data,phase);state(phase,selector_receipts=len(selected),physical_reader_receipts=len(answers),complete_reader_blocks=n,recovery_target=42)
                return
            except (OSError,RuntimeError,TimeoutError) as exc:
                attempts+=1;state('retrying',attempt=attempts,problem=repr(exc))
                time.sleep(min(30,max(0,worker.remaining())))
        summary=score(db,data,'deadline')
        state('deadline',selector_receipts=summary['recovery_selectors'],physical_reader_receipts=summary['recovery_physical_reader_receipts'])

if __name__=='__main__':
    if '--check' in sys.argv:
        identity(); data=inputs(); _,work=check_primary(data); print(f'Validated all {len(work)} primary reader arm tasks and 64 model decisions.',gate())
    elif '--report' in sys.argv:
        with closing(open_db(identity())) as db:
            score(db,inputs(),load(OUT/'progress.json')['status'])
    else:
        with (OUT/'worker.lock').open('ab+') as lock:
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);run()
