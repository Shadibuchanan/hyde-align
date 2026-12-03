"""Restart the scoped reader worker after an unexpected exit until the deadline."""
from datetime import datetime, timezone
import json
import msvcrt
from pathlib import Path
import subprocess
import sys
import time

import psutil
from processes import inventory

HERE=Path(__file__).resolve().parent
WORKER=HERE/"replicate.py"
END=datetime.fromisoformat("2026-12-01T16:04:00+00:00")


def active():
    candidates=inventory().get("python.exe",[])
    state=HERE/"progress.json"
    known=json.loads(state.read_bytes()).get("pid") if state.is_file() else None
    for pid in sorted(candidates,key=lambda p:p!=known):
        try:
            proc=psutil.Process(pid)
            if Path(proc.cwd())!=HERE:
                continue
            args=proc.cmdline()
            if "--report" not in args and str(WORKER) in args:
                return proc
        except (psutil.NoSuchProcess,psutil.AccessDenied):
            continue
    return None


def supervise():
    starts=0
    with (HERE/"supervisor.lock").open("ab+") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        while True:
            now=datetime.now(timezone.utc)
            state=json.loads((HERE/"progress.json").read_bytes()).get("status") if (HERE/"progress.json").exists() else None
            if state in ("complete","deadline","released-partial"):
                return
            proc=active()
            if not proc:
                if starts>=5:
                    raise RuntimeError("Reader-size worker exited repeatedly; inspect worker-error.log")
                with (HERE/"worker.log").open("ab") as log, (HERE/"worker-error.log").open("ab") as errors:
                    proc=subprocess.Popen([sys.executable,"-B","-u",str(WORKER)],cwd=HERE,stdout=log,stderr=errors,
                                          creationflags=subprocess.CREATE_NO_WINDOW)
                starts+=1
                print(now.isoformat(),"started",proc.pid,flush=True)
            if now>=END:
                # The inference worker enforces the hard model-server deadline. Allow its CPU-only final report.
                try:
                    proc.wait(timeout=45)
                except (psutil.TimeoutExpired,subprocess.TimeoutExpired):
                    proc.terminate()
                    proc.wait(timeout=10)
                if (HERE/"checkpoint.sqlite3").exists():
                    subprocess.run([sys.executable,"-B",str(WORKER),"--report"],cwd=HERE,check=True,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
                return
            time.sleep(min(35,(END-now).total_seconds()))


if __name__=="__main__":
    supervise()
