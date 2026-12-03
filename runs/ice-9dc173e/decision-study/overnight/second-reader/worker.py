"""Run checkpointed local Qwen inference, with a bounded lifetime."""
from contextlib import closing, contextmanager
import ctypes
from datetime import datetime, timezone
import json
import importlib.util
import msvcrt
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile
from hashlib import sha256

from experiment import CORE, DEADLINE, HERE, SERVER_ARGS, ac, persist, plan, score_blocks
from fetch import ASSETS, FILES, MODEL, ZIP, sha


END = datetime.fromisoformat(DEADLINE)


def remaining():
    return (END - datetime.now(timezone.utc)).total_seconds()


def now():
    return datetime.now(timezone.utc).isoformat()


def api(url, body=None, timeout=300):
    data = json.dumps(body).encode() if body is not None else None
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=max(0.2, min(timeout, remaining()))) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"Local endpoint returned {error.code}: {error.read()[:450]!r}") from error


@contextmanager
def server(on_spawn=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    binary = next((ASSETS / "llama").rglob("llama-server.exe"))
    url = f"http://127.0.0.1:{port}"
    with (HERE / "server.log").open("ab") as log:
        proc = subprocess.Popen([str(binary), "-m", str(ASSETS / MODEL), "--port", str(port), *SERVER_ARGS],
            cwd=binary.parent, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        try:
            if on_spawn:
                on_spawn(proc)
            for _ in range(150):
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited with {proc.returncode}")
                if remaining() <= 0:
                    raise TimeoutError("Reader end time reached during startup")
                try:
                    if api(url + "/health", timeout=3).get("status") == "ok":
                        break
                except (URLError, TimeoutError, RuntimeError, ConnectionError):
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("llama-server did not become healthy in 150 checks")
            models = api(url + "/v1/models")
            assert MODEL in {m["id"] for m in models["data"]}
            yield url, proc.pid
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def generate(url, task, config, scorer):
    body = dict(model=MODEL, seed=config["seed"], temperature=0, max_tokens=256,
                messages=[{"role": "user", "content": task["prompt"]}],
                response_format={"type": "json_schema", "json_schema": {"name": "answer", "schema": config["schema"]}})
    started = time.monotonic()
    receipt = api(url + "/v1/chat/completions", body, timeout=360)
    choice = receipt["choices"][0]
    assert choice["finish_reason"] in ("length", "stop") and receipt["model"] == MODEL
    assert receipt["usage"]["prompt_tokens"] + receipt["usage"]["completion_tokens"] <= 8192
    parsed, invalid = ac.parse_output(choice["message"]["content"])
    pred = "" if parsed["insufficient"] else parsed["answer"]
    refs = task["refs"]
    nonempty = [r for r in refs if scorer["normalize"](r)]
    assert nonempty
    score = dict(**ac.score(pred, refs, scorer), nonempty_reference_em=ac.score(pred, nonempty, scorer)["exact_match"],
        insufficient=parsed["insufficient"], invalid_json=invalid, prompt_tokens=receipt["usage"]["prompt_tokens"],
        completion_tokens=receipt["usage"]["completion_tokens"], prediction=pred)
    return dict(prompt_hash=task["prompt_hash"], completed_utc=now(), wall_seconds=time.monotonic() - started,
                receipt=receipt, score=score)


def verify_runtime():
    assert all(sha(ASSETS / name) == expected for name, (_, expected) in FILES.items())
    with ZipFile(ASSETS / ZIP) as archive:
        for member in archive.infolist():
            if not member.is_dir() and Path(member.filename).suffix.lower() in (".dll", ".exe"):
                assert sha(ASSETS / "llama" / member.filename) == sha256(archive.read(member)).hexdigest()


def run_supplement(url, config, scorer):
    path = HERE.parent / "hop-reader/runner.py"
    if not path.is_file():
        raise RuntimeError("The frozen supplemental instruction runner is still pending")
    assert sha(path.with_name("frozen.json")) == "c03a89f2624702c542ee7a300c2a97d34b869355703dbcb49223139b9faa4553"
    spec = importlib.util.spec_from_file_location("hop_reader_runner", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(module)
    return module.run(url, generate, config, scorer, remaining)


def run():
    tasks, config, scorer = plan()
    while not (ASSETS / MODEL).is_file():
        pending = ASSETS / (MODEL + ".part")
        if not pending.is_file() or remaining() <= 0:
            raise RuntimeError("Missing model artifact. Run fetch.py to resume the verified download.")
        persist(HERE / "progress.json", dict(status="waiting_for_verified_weights", updated_utc=now(), pid=os.getpid(),
            downloaded_bytes=pending.stat().st_size, expected_bytes=1117320736, deadline_utc=DEADLINE))
        time.sleep(min(10, max(.25, remaining())))
    verify_runtime()
    unique = {}
    for t in tasks:
        previous = unique.setdefault(t["prompt_hash"], t)
        assert (previous["cohort"], previous["dataset"], previous["qid"], previous["refs"], previous["indices"]) == (
            t["cohort"], t["dataset"], t["qid"], t["refs"], t["indices"])
    with closing(sqlite3.connect(HERE / "checkpoint.sqlite3")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS info (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS completions (prompt TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("INSERT OR IGNORE INTO info VALUES ('protocol',?)", (sha(HERE / "protocol.json"),))
        db.execute("INSERT OR IGNORE INTO info VALUES ('started',?)", (now(),))
        db.commit()
        meta = dict(db.execute("SELECT * FROM info"))
        assert meta["protocol"] == sha(HERE / "protocol.json")
        completed = {h: json.loads(s) for h, s in db.execute("SELECT * FROM completions")}
        assert completed.keys() <= unique.keys() and all(h == d["prompt_hash"] for h, d in completed.items())
        core_hashes = {t["prompt_hash"] for t in tasks if t["arm"] in CORE}
        started = datetime.fromisoformat(meta["started"])

        def checkpoint(status, **extra):
            finished = status in ("complete", "deadline", "blocked")
            summary = score_blocks(tasks, completed, final=finished)
            totals = dict(core_completed_prompts=len(core_hashes & completed.keys()), core_planned_prompts=len(core_hashes),
                completed_prompts=len(completed), planned_prompts=len(unique), status=status, pid=os.getpid(),
                started_utc=meta["started"], updated_utc=now(), deadline_utc=DEADLINE,
                elapsed_seconds=(datetime.now(timezone.utc)-started).total_seconds(),
                inference_seconds=sum(r["wall_seconds"] for r in completed.values()),
                model=MODEL, protocol_sha256=meta["protocol"], completed_question_blocks=summary["completed_question_blocks"], **extra)
            persist(HERE / "progress.json", totals)
            persist(HERE / "summary.json", {**totals, **summary})
            if finished:
                print(json.dumps(totals), flush=True)

        failures = 0
        last_error = ""
        while completed.keys() != unique.keys() and remaining() > 0 and failures < 6:
            checkpoint("starting_backend", last_error=last_error)
            try:
                with server() as (url, server_pid):
                    supplement_checked = False
                    for h, task in unique.items():
                        if remaining() <= 0:
                            break
                        if h in completed:
                            continue
                        if task["arm"] == "all_ten" and not supplement_checked:
                            checkpoint("running_supplement", server_pid=server_pid)
                            if not run_supplement(url, config, scorer):
                                if remaining() > 0:
                                    raise RuntimeError("Supplemental runner stopped before the deadline")
                                break
                            supplement_checked = True
                        label = {k: task[k] for k in ("cohort", "dataset", "qid", "arm", "prompt_hash")}
                        checkpoint("generating", current=label, server_pid=server_pid)
                        receipt = generate(url, task, config, scorer)
                        db.execute("INSERT INTO completions VALUES (?,?)", (h, json.dumps(receipt)))
                        db.commit()
                        completed[h] = receipt
                        failures = 0
                        print(now(), len(completed), "of", len(unique), label["arm"], round(receipt["wall_seconds"],1), flush=True)
            except (OSError, RuntimeError, TimeoutError, AssertionError, KeyError, ValueError) as error:
                failures += 1
                last_error = f"{type(error).__name__}: {error}"
                checkpoint("retrying", consecutive_failures=failures, last_error=last_error)
                print(now(), last_error, flush=True)
                time.sleep(max(0, min(45, 5 * failures, remaining())))
        status = "complete" if completed.keys() == unique.keys() else "deadline" if remaining() <= 0 else "blocked"
        checkpoint(status, last_error=last_error)


if __name__ == "__main__":
    with (HERE / "worker.lock").open("ab+") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        # Keep an unattended experiment awake while allowing the display to sleep.
        execution_state = ctypes.windll.kernel32.SetThreadExecutionState
        execution_state.argtypes = [ctypes.c_uint]
        execution_state.restype = ctypes.c_uint
        assert execution_state(0x80000001)
        try:
            run()
        finally:
            execution_state(0x80000000)
