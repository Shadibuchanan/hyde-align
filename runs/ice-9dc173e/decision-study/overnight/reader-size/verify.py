"""Test model isolation and balanced partial analysis without starting an inference server."""
from contextlib import closing
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from design import DATASETS, WEIGHTS, ac, HERE
import outcomes
import win32api
import win32con
import win32job


def main():
    code,_=ac.canonical(HERE)
    tasks,receipts=[],{}
    for rank in range(60):
        for ds in DATASETS:
            for arm in ("jev","bge"):
                h=f"{rank}-{ds}-{arm}"
                t=dict(rank=rank,qid=f"{ds}/{rank}",dataset=ds,group=str(rank),arm=arm,prompt_hash=h,refs=["alpha"])
                tasks.append(t)
                for size in WEIGHTS:
                    if rank>2 or rank==2 and ds=="qasper" or rank==1 and ds=="musique" and size=="1.5B":
                        continue
                    answer="alpha" if size=="3B" and arm=="jev" else "beta"
                    raw=dict(model=WEIGHTS[size],choices=[dict(finish_reason="stop",message=dict(
                        content=json.dumps(dict(answer=answer,citations=["P1"],insufficient=False))))],
                        usage=dict(prompt_tokens=10,completion_tokens=5))
                    receipts[size,h]=dict(prompt_hash=h,origin="fixture",receipt=raw)
    with TemporaryDirectory(dir=HERE) as temp:
        outcomes.HERE=Path(temp)
        result=outcomes.summarize(tasks,receipts,code,"fixture")
        for ds in DATASETS:
            s=result["strata"][ds]
            assert s["3B"]["balanced_pairs"]==2 and s["1.5B"]["balanced_pairs"]==1
            assert s["3B"]["paired"]["f1"]["delta"]==s["interaction"]["f1"]["delta"]==1
            assert s["1.5B"]["paired"]["f1"]["delta"]==0
        assert result["strata"]["musique"]["3B"]["excluded_unbalanced_pairs"]==1
    job=win32job.CreateJobObject(None,"hyde-reader-size-check-"+uuid4().hex)
    limits=win32job.QueryInformationJobObject(job,win32job.JobObjectExtendedLimitInformation)
    limits["BasicLimitInformation"]["LimitFlags"]|=win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    win32job.SetInformationJobObject(job,win32job.JobObjectExtendedLimitInformation,limits)
    proc=subprocess.Popen([sys.executable,"-c","import time;time.sleep(30)"],creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        with closing(win32api.OpenProcess(win32con.PROCESS_SET_QUOTA|win32con.PROCESS_TERMINATE,False,proc.pid)) as handle:
            win32job.AssignProcessToJobObject(job,handle)
        job.Close()
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
    print("Verified paired rank exclusions, reader-specific receipts, interaction arithmetic and Windows child cleanup.")


if __name__=="__main__":
    main()
