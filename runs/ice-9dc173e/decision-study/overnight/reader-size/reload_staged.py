"""Reload the waiting reader and its supervisor only while its upstream gate is closed."""
import json
from pathlib import Path
import subprocess
import sys
import time

import psutil

from processes import HERE, inventory, servers


def role(proc):
    if Path(proc.exe())!=Path(sys.executable) or Path(proc.cwd())!=HERE:
        return None
    args=proc.cmdline()[1:]
    for name in ("supervise.py","replicate.py"):
        if "--report" not in args and str(HERE/name) in args:
            return name
    return None


def run():
    workers={}
    for pid in inventory().get("python.exe",[]):
        try:
            p=psutil.Process(pid)
            script=role(p)
            if script:
                assert script not in workers
                workers[script]=p
        except (psutil.NoSuchProcess,psutil.AccessDenied):
            pass
    assert set(workers)=={"replicate.py","supervise.py"}
    current=json.loads((HERE/"progress.json").read_bytes())
    assert current["status"]=="waiting" and current["pid"]==workers["replicate.py"].pid
    assert json.loads((HERE.parent/"fresh-open/progress.json").read_bytes())["status"] not in ("complete","released-partial")
    assert all(p.ppid()!=current["pid"] for p in servers())
    if current.get("gate_revision")=="verified-stage-release-v1":
        print("Worker already loaded the handoff revision",flush=True)
        return
    for name in ("supervise.py","replicate.py"):
        p=workers[name]
        assert role(p)==name
        if name=="replicate.py":
            assert json.loads((HERE/"progress.json").read_bytes())["status"]=="waiting"
            assert all(s.ppid()!=p.pid for s in servers())
        p.terminate()
        p.wait(timeout=30)
    with (HERE/"supervisor.log").open("ab") as out,(HERE/"supervisor-error.log").open("ab") as err:
        new=subprocess.Popen([sys.executable,"-B","-u",str(HERE/"supervise.py")],cwd=HERE,
                stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
    print("Replaced verified waiting processes; new supervisor",new.pid,flush=True)
    for _ in range(80):
        current=json.loads((HERE/"progress.json").read_bytes())
        if current.get("gate_revision")=="verified-stage-release-v1":
            assert new.poll() is None and role(psutil.Process(current["pid"]))=="replicate.py"
            assert current["status"]=="waiting" and all(s.ppid()!=current["pid"] for s in servers())
            print(json.dumps(current),flush=True)
            return
        time.sleep(3)
    raise TimeoutError("Restarted supervisor has not published the revised gate")


if __name__=="__main__":
    run()
