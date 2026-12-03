"""Apply the authorized Normal-priority exception only to a measured, starved study server."""
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import psutil
import watchdog as wd


def main():
    state=wd.read(wd.SELECT/"progress.json")
    if state["status"] not in ("retrying","generating"):
        raise SystemExit("No retry or request is active")
    parent=psutil.Process(state["pid"])
    assert wd.identity(parent,wd.SELECT)
    candidates=[p for p in wd.servers() if p.ppid()==parent.pid]
    assert len(candidates)==1
    proc=candidates[0]
    def verify():
        assert proc.is_running() and proc.ppid()==parent.pid and wd.identity(parent,wd.SELECT)
        args=proc.cmdline()
        assert Path(proc.exe())==wd.SERVER and Path(args[args.index("-m")+1])==wd.WEIGHTS
        assert all(args[args.index(k)+1]==v for k,v in {"-t":"4","-tb":"4","-ngl":"0","--host":"127.0.0.1"}.items())
    verify()
    c0=sum(proc.cpu_times()[:2]); t0=time.monotonic()
    before=wd.receipt_count(wd.SELECT); prior=proc.nice()
    time.sleep(60)
    verify()
    elapsed=time.monotonic()-t0; cpu=sum(proc.cpu_times()[:2])-c0
    after=wd.receipt_count(wd.SELECT)
    changed=(prior==proc.nice()==psutil.BELOW_NORMAL_PRIORITY_CLASS and cpu/elapsed<1 and before==after)
    if changed:
        proc.nice(psutil.NORMAL_PRIORITY_CLASS)
        assert proc.nice()==psutil.NORMAL_PRIORITY_CLASS
    result=dict(utc=datetime.now(timezone.utc).isoformat(),pid=proc.pid,parent=parent.pid,
                cpu_seconds=cpu,wall_seconds=elapsed,average_cores=cpu/elapsed,receipt_before=before,receipt_after=after,
                prior_priority=prior.name,after_priority=proc.nice().name,changed=changed)
    with (wd.HERE/"scheduling.jsonl").open("a",encoding="utf8") as f:
        f.write(json.dumps(result)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
