"""Release the held reader after verified selection, then fetch and replay its results."""
from contextlib import closing
from datetime import datetime
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from answers import prepare, score
from policy import HERE, OUT, ac, require

CHECKOUT = "scratch/hyde-align/milestone-9dc173e"
RUN = "runs/ice-9dc173e/decision-study/confirmation"
REMOTE = CHECKOUT + "/" + RUN
SSH = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=15"]


def remote(cmd, timeout=90):
    return subprocess.check_output(["ssh", *SSH, "pace-ice", cmd], text=True, timeout=timeout).strip()


def stage(job):
    subprocess.run([sys.executable, "-B", str(HERE / "answers.py"), "preflight"], check=True)
    for name in ("decisions.jsonl", "input_hashes.json"):
        local = OUT / name
        subprocess.run(["scp", *SSH, "-q", str(local), f"pace-ice:{REMOTE}/results/{name}.incoming"],
                       check=True, timeout=90)
        cmd = (f"cd {REMOTE}/results && printf '%s  %s\n' {ac.sha(local.read_bytes())} {name}.incoming "
               f"| sha256sum -c - && mv {name}.incoming {name}")
        remote(cmd)
    print(remote(f"cd {CHECKOUT} && module load python/3.11.9 && .dense/bin/python -B {RUN}/answers.py preflight"), flush=True)
    state = remote(f"squeue -h -j {job} -o '%T|%r'")
    if "JobHeldUser" in state:
        remote(f"scontrol release {job}")


def equivalent(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equivalent(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-12)
    return a == b


def verify(folder):
    policy, rows, decisions, hashes, tasks = prepare()
    meta = json.loads((folder / "provenance.json").read_bytes())
    require(meta["input_sha256"] == hashes and meta["configs"] == policy["reader_configs"], "Reader provenance changed")
    with closing(sqlite3.connect((folder / "completions.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        responses = [json.loads(r[0]) for r in db.execute("SELECT result FROM completions")]
    local, per_question = score(rows, decisions, tasks, responses, policy, hashes)
    require(equivalent(local, json.loads((folder / "summary.json").read_bytes())), "Local replay differs from ICE summary")
    require(equivalent(per_question, ac.read(folder / "per_question.jsonl")), "Local replay differs on individual questions")
    return local


def report(job, result):
    lines = ["# Fresh confirmation with Jev 1.14.0", "",
             "Each arm gave Gemma five paragraphs from the same ten MiniLM candidates. "
             "The table shows paired changes in percentage points with nominal 95% cluster-bootstrap intervals.", "",
             "| Dataset | Outcome | First five | Jev five | Paired change [95% interval] |",
             "| --- | --- | ---: | ---: | ---: |"]
    for ds, name in (("musique", "MuSiQue"), ("qasper", "QASPER")):
        data = result["datasets"][ds]
        for m, label in (("complete", "Complete evidence"), ("recall", "Evidence recall"), ("f1", "Answer F1"),
                         ("exact_match", "Exact match"), ("insufficient", "Abstention")):
            a, b = (data["arms"][arm][m] * 100 for arm in ("first_five", "selected_five"))
            v = data["selected_minus_first"][m]
            lo, hi = [x * 100 for x in v["ci95"]]
            lines.append(f"| {name} | {label} | {a:.2f}% | {b:.2f}% | {v['delta']*100:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    lines.append("")
    for ds, name in (("musique", "MuSiQue"), ("qasper", "QASPER")):
        data = result["datasets"][ds]
        stat = data["selected_minus_first"]["complete"]
        cost = data["selector_cost_from_saved_responses"]
        lines.append(f"{name} contributed {data['questions']} questions from {data['groups']} clusters. "
                     f"Jev gained complete evidence on {stat['increases']} and lost it on {stat['decreases']}. "
                     f"The saved selector responses cost ${cost['selector_usd']:.6f} at list price "
                     f"(${cost['selector_usd_per_question']:.6f} per question).")
        lines.append("")
    lines.append(f"PACE job {job} produced {result['unique_reader_prompts']} distinct completions for "
                 f"{result['arm_outcomes']} arm outcomes. Local replay verified the remote summary and every "
                 "per-question score. [Summary](results/reader/summary.json) · "
                 "[Per-question results](results/reader/per_question.jsonl) · [Frozen policy](results/policy.json)")
    (HERE / "results.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def collect(job):
    ready = OUT / "decisions.jsonl"
    print(f"Waiting for validated selections before releasing job {job}", flush=True)
    while not ready.is_file():
        time.sleep(15)
    staged = False
    previous = None
    while True:
        try:
            if not staged:
                stage(job)
                staged = True
            status = remote(f"sacct -nXP -j {job} -o State,Elapsed,ExitCode")
            state = status.split("|", 1)[0]
            if status != previous:
                print(datetime.now().isoformat(timespec="seconds"), status, flush=True)
                previous = status
            if state == "COMPLETED":
                destination = OUT / "reader"
                if destination.is_dir():
                    result = verify(destination)
                else:
                    with TemporaryDirectory(dir=OUT) as tmp:
                        subprocess.run(["scp", *SSH, "-qr", f"pace-ice:{REMOTE}/results/reader", tmp], check=True, timeout=180)
                        fetched = Path(tmp) / "reader"
                        result = verify(fetched)
                        fetched.rename(destination)
                report(job, result)
                print("Verified and published both confirmation arms", flush=True)
                return
            require(state in ("", "PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "REQUEUED"),
                    f"Job {job} ended in {state}")
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as err:
            print(str(err), flush=True)
        time.sleep(30)


if __name__ == "__main__":
    require(len(sys.argv) == 2 and sys.argv[1].isdigit(), "Supply numeric held Slurm job ID")
    collect(sys.argv[1])
