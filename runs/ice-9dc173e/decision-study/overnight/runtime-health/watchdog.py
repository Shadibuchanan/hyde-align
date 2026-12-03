"""Supervise the two local Qwen jobs through their shared deadline."""
from contextlib import closing
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
from hashlib import sha256
import json
import msvcrt
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CORE = ROOT / "second-reader"
HOP = ROOT / "hop-reader"
SELECT = ROOT / "local-selector"
JOBS = {CORE: "worker.py", SELECT: "run.py"}
PINNED = {CORE: ("protocol.json", "beb32e9b42233ae1eea4869a6b98066b0d39a3f9763c3c2de7647f13eebd5cb9"),
          HOP: ("frozen.json", "c03a89f2624702c542ee7a300c2a97d34b869355703dbcb49223139b9faa4553"),
          SELECT: ("frozen.json", "c2e110a21ec1a769a5d1f1a041ccbcd39527c2ac595fbddeb10a6b1d9105de5f")}
SERVER = CORE / "assets/llama/llama-server.exe"
WEIGHTS = CORE / "assets/qwen2.5-1.5b-instruct-q4_k_m.gguf"
END = datetime(2026, 12, 1, 16, 4, tzinfo=timezone.utc).timestamp()
POLL = 45


def read(path, default=None):
    return json.loads(path.read_bytes()) if path.exists() else default


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_bytes((json.dumps(value, indent=2) + "\n").encode())
    temp.replace(path)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def event(kind, **data):
    entry = dict(utc=stamp(), kind=kind, **data)
    with (HERE / "events.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(entry) + "\n")
    print(json.dumps(entry), flush=True)


def receipt_count(folder, check=False):
    path = folder / "checkpoint.sqlite3"
    if not path.exists():
        return 0
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=4)) as db:
        if check:
            assert db.execute("pragma quick_check").fetchone()[0] == "ok", f"Bad SQLite checkpoint: {path}"
            assert dict(db.execute("select * from info"))["protocol"] == PINNED[folder][1], f"Checkpoint differs: {path}"
        return db.execute("select count(*) from completions").fetchone()[0]


def identity(proc, folder):
    try:
        if Path(proc.exe()) != Path(sys.executable) or Path(proc.cwd()) != folder:
            return False
        return any(Path(a).name == JOBS[folder] and (folder / a).resolve() == folder / JOBS[folder] for a in proc.cmdline()[1:])
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
        return False


class ProcessEntry(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("pid", wintypes.DWORD),
                ("heap", ctypes.c_size_t), ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
                ("parent_pid", wintypes.DWORD), ("priority", wintypes.LONG), ("flags", wintypes.DWORD),
                ("exe", wintypes.WCHAR * 260)]


def inventory():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.Process32FirstW.argtypes = kernel.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateToolhelp32Snapshot(2, 0)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    by_name = {}
    try:
        item = ProcessEntry()
        item.size = ctypes.sizeof(item)
        more = kernel.Process32FirstW(handle, ctypes.byref(item))
        while more:
            by_name.setdefault(item.exe.lower(), []).append(item.pid)
            more = kernel.Process32NextW(handle, ctypes.byref(item))
    finally:
        kernel.CloseHandle(handle)
    return by_name


def servers(snapshot=None):
    matches = []
    for pid in (snapshot or inventory()).get("llama-server.exe", []):
        try:
            proc = psutil.Process(pid)
            argv = proc.cmdline()
            if Path(proc.exe()) == SERVER and "-m" in argv and Path(argv[argv.index("-m") + 1]) == WEIGHTS:
                matches.append(proc)
        except psutil.NoSuchProcess:
            pass
    return matches


def workers(folder, known, snapshot=None):
    result = []
    pids = set((snapshot or inventory()).get("python.exe", []))
    for pid in known & pids:
        try:
            proc = psutil.Process(pid)
            if identity(proc, folder):
                result.append(proc)
        except psutil.NoSuchProcess:
            pass
    if result:
        return result
    for pid in pids - known:
        try:
            proc = psutil.Process(pid)
            if identity(proc, folder):
                result.append(proc)
        except psutil.NoSuchProcess:
            pass
    return result


def locked(folder):
    with (folder / "worker.lock").open("ab+") as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return True
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        return False


def stop(process):
    try:
        process.terminate()
        process.wait(timeout=15)
    except psutil.NoSuchProcess:
        pass


def recover(folder, state, worker, endpoints, count, history):
    name = folder.name
    key = name + "/" + str(count)
    if history["restarts"].get(key, 0) >= 3:
        return "three recovery attempts produced no additional receipts"
    for directory in ([CORE, HOP] if folder == CORE else [SELECT]):
        fn, digest = PINNED[directory]
        assert sha256((directory / fn).read_bytes()).hexdigest() == digest, f"Frozen config differs: {directory}"
        receipt_count(directory, check=True)
    previous = state.get("pid")
    if worker:
        if not identity(worker, folder):
            return "worker identity changed during recovery"
        previous = worker.pid
    owned = [p for p in endpoints if p.ppid() == previous]
    others = [p for p in endpoints if p not in owned]
    if others and (folder == CORE or state.get("status") != "queued_after_reader"):
        return "another Qwen endpoint is active"
    if not worker and locked(folder):
        return "another process holds the worker lock"
    if worker:
        # The worker has exceeded its per-request retry window without forward progress.
        stop(worker)
    for p in owned:
        if p in servers() and p.ppid() == previous:
            stop(p)
    if locked(folder):
        return "worker lock is still held after recovery"
    if not worker and owned:
        event("orphan_endpoint_closed", job=name, pids=[p.pid for p in owned])
    with (HERE / (name + "-recovery.log")).open("ab") as log:
        proc = subprocess.Popen([sys.executable, "-B", "-u", JOBS[folder]], cwd=folder, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
    history["restarts"][key] = history["restarts"].get(key, 0) + 1
    history["spawned"][name] = dict(pid=proc.pid, at=time.time())
    event("worker_resumed", job=name, pid=proc.pid, predecessor=previous, receipts=count)
    return None


def watch():
    history_path = HERE / "journal.json"
    history = read(history_path, {"seen": [], "restarts": {}, "spawned": {}})
    last = {}
    last_progress = {}
    def once(key, **data):
        if key not in history["seen"]:
            event(key, **data)
            history["seen"].append(key)

    once("watchdog_online", pid=os.getpid())
    while True:
        try:
            now = time.time()
            states = {f: read(f / "progress.json", {}) for f in JOBS}
            counts = {f: receipt_count(f) for f in PINNED}
            snapshot = inventory()
            running_servers = servers(snapshot)
            if counts[CORE] >= 687:
                once("reader_core_complete", receipts=687)
            if counts[HOP] == 117 and read(HOP / "summary.json", {}).get("status") == "complete":
                once("supplement_complete", receipts=117)
            if counts[CORE] == 927 and states[CORE].get("status") == "complete":
                once("reader_all_ten_complete", receipts=927)
            if counts[SELECT] or states[SELECT].get("status") == "generating":
                once("selector_started")
            all_done = counts[SELECT] == 240 and states[SELECT].get("status") == "complete"
            if all_done:
                once("selector_complete", receipts=240)
            released=False
            if states[SELECT].get("status")=="released-partial":
                marker=read(SELECT/"released-partial.json",{})
                assert marker["protocol_sha256"]==PINNED[SELECT][1] and marker["receipt_count"]==counts[SELECT]
                assert marker["status"]=="released-partial"
                released=True
                once("selector_released_partial",receipts=counts[SELECT],balanced_questions=marker["balanced_questions"])
            status = {}
            for f in JOBS:
                s = states[f]
                name = f.name
                spawned = history["spawned"].get(name, {})
                pool = workers(f, {s.get("pid"), spawned.get("pid")}, snapshot)
                if len(pool) > 1:
                    once("duplicate_worker_detected_" + name, pids=[p.pid for p in pool])
                    continue
                proc = pool[0] if pool else None
                owned = [p for p in running_servers if proc and p.ppid() == proc.pid]
                work = counts[f] + (counts[HOP] if f == CORE else 0)
                cpu_s = sum(sum(p.cpu_times()[:2]) for p in ([proc] if proc else []) + owned)
                signal = (work, proc.pid if proc else None, round(cpu_s, 1), s.get("updated_utc"))
                if name not in last or last[name][0] != signal:
                    last[name] = (signal, now)
                progress_signal = (work, proc.pid if proc else None, s.get("updated_utc"))
                if name not in last_progress or last_progress[name][0] != progress_signal:
                    last_progress[name] = (progress_signal, now)
                idle = now - last[name][1]
                progress_idle = now - last_progress[name][1]
                status[name] = dict(phase=s.get("status"), worker=proc.pid if proc else None, receipts=counts[f],
                                    associated_servers=[p.pid for p in owned], progress_idle_s=round(progress_idle, 1))
                if all_done or released or now >= END or s.get("status") in ("complete", "deadline"):
                    continue
                if proc and idle < 900 and progress_idle < 1800:
                    continue
                if not proc and now - spawned.get("at", 0) < 180:
                    continue
                reason = recover(f, s, proc, running_servers, work, history)
                if reason:
                    once("recovery_deferred_" + name + "_" + str(work) + "_" + reason, reason=reason, job=name)
            summary = dict(utc=stamp(), pid=os.getpid(), status="complete" if all_done else "released-partial" if released else "deadline" if now>=END else "watching",
                           jobs=status, supplemental_receipts=counts[HOP], deadline_utc="2026-12-01T16:04:00Z")
            save(HERE / "health.json", summary)
            if all_done or released or now >= END:
                once("local_work_complete" if all_done else "local_work_released" if released else "watchdog_deadline", jobs=status, supplemental=counts[HOP])
            save(history_path, history)
            if all_done or released or now >= END:
                return
        except Exception as exc:
            event("watchdog_check_failed", error=repr(exc))
            if time.time() >= END:
                return
        time.sleep(max(0,min(POLL, END - time.time())))


if __name__ == "__main__":
    with (HERE / "watchdog.lock").open("ab+") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        watch()
