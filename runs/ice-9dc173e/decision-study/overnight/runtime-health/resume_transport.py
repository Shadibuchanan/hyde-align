"""One-time operator-approved transport migration at an archived selector retry boundary."""
import os
import psutil
import subprocess
import sys
import time

import watchdog as wd


if __name__=="__main__":
    until=time.time()+1900
    while time.time()<until:
        s=wd.read(wd.SELECT/"progress.json")
        if s["pid"]!=56560:
            raise SystemExit("Original worker already exited")
        if s["status"]!="retrying":
            time.sleep(4);continue
        original=psutil.Process(s["pid"])
        assert wd.identity(original,wd.SELECT)
        original.suspend()
        new=wd.read(wd.SELECT/"progress.json")
        if new["status"]!="retrying" or new["pid"]!=original.pid:
            original.resume();time.sleep(4);continue
        try:
            count=wd.receipt_count(wd.SELECT,check=True)
            assert count==new["responses"]
            owned=wd.servers()
            assert all(p.ppid()==original.pid for p in owned)
        except BaseException:
            original.resume();raise
        wd.stop(original)
        for p in owned:
            if p in wd.servers() and p.ppid()==s["pid"]:wd.stop(p)
        assert not wd.locked(wd.SELECT)
        with (wd.SELECT/"transport-resume.log").open("ab") as log:
            p=subprocess.Popen([sys.executable,"-B","-u","run.py"],cwd=wd.SELECT,stdout=log,stderr=subprocess.STDOUT,
                               creationflags=subprocess.CREATE_NO_WINDOW)
        wd.event("transport_grace_migration",previous=s["pid"],pid=p.pid,receipts=count,old_timeout_s=360,new_timeout_s=1200)
        print("resumed",p.pid,"committed",count,flush=True)
        break
