"""Bound the fresh stages without changing their frozen requests or scoring."""
from collections import Counter
from datetime import datetime, timedelta
import json
import os
from statistics import median
import time
from urllib.error import URLError
import handoff
import transport
from cohort import HERE, read, write

def rate(records, seconds_field):
    recent=sorted((r for r in records.values() if 'completed_utc' in r),key=lambda r:r['completed_utc'])[-3:]
    if len(recent)<3:return None
    seconds=[r[seconds_field] for r in recent]
    end=datetime.fromisoformat(recent[-1]['completed_utc'])
    if (handoff.utc()-end).total_seconds()>180 or max(seconds)>45 or median(seconds)>30:return None
    return median(seconds)

def keep_selecting(records,target):
    now=handoff.utc()
    if now<handoff.SWITCH or len(records)==target:return True
    if not records:return now<handoff.BOUNDARY-timedelta(seconds=45)
    if len(records)<4 and now<handoff.SWITCH+timedelta(minutes=30):return True
    speed=rate(records,'seconds')
    # Budget approximately two distinct responses per future three-arm reader block.
    return bool(speed and speed*(target-len(records)+2*target)<(handoff.BOUNDARY-now).total_seconds()-90)

def record_prefix(tasks,done,folder=HERE):
    path=folder/'reader-prefix.json'
    rows=[]
    for t in tasks:
        if t['body_sha256'] not in done:break
        rows.append(t)
    assert len(rows)==len(done)
    if path.exists():
        assert json.loads(path.read_bytes())['body_hashes']==[t['body_sha256'] for t in rows]
        return rows
    assert rows
    write(folder/'selections.jsonl',[dict(cohort='fresh',dataset=t['dataset'],qid=t['qid'],indices=done[t['body_sha256']]['indices']) for t in rows])
    write(path,dict(created_utc=handoff.utc().isoformat(),reason='all_selectors_finished' if len(rows)==len(tasks) else 'resource_contended_prefix',
        eligible_questions=len(tasks),eligible_datasets=dict(Counter(t['dataset'] for t in tasks)),selected_questions=len(rows),
        selected_datasets=dict(Counter(t['dataset'] for t in rows)),body_hashes=[t['body_sha256'] for t in rows]))
    return rows

def release(p,reason):
    if not handoff.no_server():return False
    marker=handoff.publish(reason)
    if not marker:return False
    p.status('released-partial',selector_observed=marker['selector_receipts'],reader_complete_blocks=marker['reader_complete_blocks'],
             eligible_questions=marker['eligible_questions'],reason=reason)
    return True

def run(p):
    import worker
    worker.END=handoff.BOUNDARY-timedelta(seconds=30)
    existed=HERE/'released-partial.json'
    if existed.exists() and json.loads((HERE/'progress.json').read_bytes()).get('status')=='released-partial':return
    while p.remaining()>0 and not handoff.archive_ready():
        p.status('queued_after_previous_qwen_selector')
        time.sleep(max(0,min(30,p.remaining())))
    if p.remaining()<=0:
        release(p,'upstream_handoff_window_elapsed')
        return
    tasks,rows,original=p.prepare()
    p.verify_runtime()
    failures=0;reader_work=None
    while p.remaining()>0:
        try:
            done=p.analysis.cache(HERE/'selector.sqlite3')
            assert done.keys()==handoff.db_keys(HERE/'selector.sqlite3',HERE/'requests-frozen.json')
            assert done.keys()=={t['body_sha256'] for t in tasks[:len(done)]}
            use_prefix=(HERE/'reader-prefix.json').is_file()
            # Stop retrying a slow selector once a usable frozen prefix exists. A failed
            # request has no receipt and contributes no predicted evidence or answer.
            if not use_prefix and done and not keep_selecting(done,len(tasks)):
                record_prefix(tasks,done);use_prefix=True
            with p.server() as (url,pid), transport.guard(p,worker,pid,url):
                if not use_prefix:
                    done=p.select(url,tasks,original,lambda saved:keep_selecting(saved,len(tasks)))
                    if done:record_prefix(tasks,done)
                if done and p.remaining()>0:
                    work,config,scorer=p.reader_plan(tasks,rows,done);reader_work=(work,config,scorer)
                    def allow_grace(saved,total):
                        if handoff.utc()<handoff.BOUNDARY-timedelta(seconds=75) or handoff.utc()>=handoff.BOUNDARY:return
                        count=total-len(saved)
                        if 0<count<=2 and rate(saved,'wall_seconds') is not None and len(done)==len(tasks):
                            worker.END=handoff.GRACE-timedelta(seconds=30)
                            if not (HERE/'grace.json').exists():
                                write(HERE/'grace.json',dict(decided_utc=handoff.utc().isoformat(),reader_outstanding=count,
                                    receipt_count=len(saved),ends_utc=handoff.GRACE.isoformat()))
                    completion=p.run_reader(url,work,config,scorer,allow_grace)
                else:completion='deadline'
            full=completion=='complete' and len(done)==len(tasks)
            if not full:
                if not release(p,'fresh_prefix_finished' if completion=='complete' else 'fresh_time_budget'):raise RuntimeError('Waiting for fresh server exit')
            if reader_work:
                work,config,scorer=reader_work
                p.analysis.answers(work,p.analysis.cache(HERE/'answer.sqlite3'),config,scorer,p.ac,'complete' if full else 'released-partial')
            p.analysis.evidence()
            if full:p.status('complete',selector_observed=len(done),reader_planned=len(work))
            return
        except (OSError,RuntimeError,TimeoutError,ValueError,KeyError,AssertionError,URLError) as error:
            failures+=1
            p.status('retrying',error=repr(error),attempt=failures)
            print(repr(error),flush=True)
            time.sleep(max(0,min(45,5*failures,p.remaining())))
    if release(p,'fresh_time_budget'):
        if reader_work:
            work,config,scorer=reader_work
            p.analysis.answers(work,p.analysis.cache(HERE/'answer.sqlite3'),config,scorer,p.ac,'released-partial')
        p.analysis.evidence()
