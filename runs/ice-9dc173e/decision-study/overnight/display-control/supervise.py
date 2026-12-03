"""Resume a failed display-control worker without disturbing an upstream job."""
import importlib.util
from contextlib import closing
import msvcrt
import os
from pathlib import Path
import sqlite3
import time

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"runtime-health/watchdog.py"
spec=importlib.util.spec_from_file_location("display_health",BASE)
wd=importlib.util.module_from_spec(spec)
spec.loader.exec_module(wd)
wd.HERE=HERE
wd.SELECT=HERE
wd.JOBS={HERE:"rotation.py"}
wd.PINNED={HERE:("frozen.json","7ec7e9a79b9688fa5fae10ca7409db84198cefbd1376d319c563fc7ea2451bd0")}


def main():
    history_path=HERE/"supervisor-journal.json"
    history=wd.read(history_path,{"restarts":{},"spawned":{}})
    while time.time() < wd.END:
        try:
            s=wd.read(HERE/"progress.json",{})
            if s.get("status") in ("complete","deadline"):
                return
            snap=wd.inventory()
            created=history["spawned"].get(HERE.name,{})
            matches=wd.workers(HERE,{s.get("pid"),created.get("pid")},snap)
            if not matches and time.time()-created.get("at",0)>180:
                # The rotation worker can wait alongside an upstream endpoint, but can launch
                # inference only after all three upstream terminal checks and endpoint exit.
                if s.get("status")=="queued":
                    s=dict(s,status="queued_after_reader")
                own=wd.servers(snap)
                units=int(s.get("completed",0))
                checkpoint=HERE/"rotation.sqlite3"
                if checkpoint.exists():
                    with closing(sqlite3.connect(checkpoint.resolve().as_uri()+"?mode=ro",uri=True)) as db:
                        assert db.execute("pragma quick_check").fetchone()[0]=="ok"
                        assert dict(db.execute("select * from info"))["protocol"]==wd.PINNED[HERE][1]
                        units=db.execute("select count(*) from completions").fetchone()[0]
                error=wd.recover(HERE,s,None,own,units,history)
                if error:
                    wd.event("supervisor_deferred",reason=error)
                    if error.startswith("three recovery"):return
                wd.save(history_path,history)
            wd.save(HERE/"supervisor-state.json",dict(pid=os.getpid(),utc=wd.stamp(),phase=s.get("status"),
                    worker=[p.pid for p in matches]))
        except (OSError,AssertionError,ValueError,RuntimeError,KeyError) as exc:
            wd.event("supervisor_check_failed", error=repr(exc))
        time.sleep(max(0,min(60,wd.END-time.time())))


if __name__=="__main__":
    with (HERE/"supervisor.lock").open("ab+") as f:
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        main()
