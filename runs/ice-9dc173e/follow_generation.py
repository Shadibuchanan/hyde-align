"""Run the local OpenAI judge as ICE finishes each frozen generation."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
REMOTE = "scratch/hyde-align/milestone-9dc173e"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "pace-ice"]


def remote(command):
    return subprocess.check_output(SSH + [f"cd {REMOTE} && {command}"], text=True).strip()


def process(size, dataset):
    name = f"{size}-{dataset}"
    dispatch = ROOT / f"{name}-filter-job.txt"
    if dispatch.exists():
        return True
    source = f"runs/pilot-{dataset}-hyde" if size == "pilot" else f"runs/hyde-{dataset}"
    ready = "hyde.jsonl" if size == "pilot" else "summary.json"
    candidates = [source] if size == "pilot" else [source, f"runs/cpu-full-{dataset}-hyde"]
    source = remote("for path in " + " ".join(candidates) +
                    f'; do if test -s "$path/{ready}"; then echo "$path"; break; fi; done')
    if not source:
        return False
    assert source in candidates
    local = ROOT / f"{name}-generation"
    local.mkdir(exist_ok=True)
    (local / "ice-source.txt").write_text(source, encoding="ascii")
    for file in ("hyde.jsonl", "hyde_config.json"):
        subprocess.run(["scp", "-q", f"pace-ice:{REMOTE}/{source}/{file}", str(local / file)], check=True)
    inputs = [json.loads(line) for line in (local / "hyde.jsonl").read_text(encoding="utf-8").splitlines()]
    expected = 3 if size == "pilot" else 100
    assert len(inputs) == len({row["question_id"] for row in inputs}) == expected
    assert all(len(row["passages"]) == 3 for row in inputs)
    out = ROOT / f"{name}-openai"
    print(f"Judging {name}: {len(inputs)} questions", flush=True)
    subprocess.run([sys.executable, str(ROOT / "openai_stage_a.py"), "--hyde", str(local),
                    "--output", str(out)], check=True)
    target = f"runs/{name}-openai"
    remote(f"mkdir -p {target}")
    for file in ("hyde.jsonl", "hyde_config.json", "summary.json", "decisions.jsonl"):
        subprocess.run(["scp", "-q", str(out / file), f"pace-ice:{REMOTE}/{target}/{file}"], check=True)
    job = remote(f"if test -s {target}/filter-job.txt; then cat {target}/filter-job.txt; "
                 f"else sbatch --parsable filter.sbatch {dataset} {size} > {target}/filter-job.txt "
                 f"&& cat {target}/filter-job.txt; fi")
    assert job.split(";")[0].isdigit(), job
    dispatch.write_text(job, encoding="ascii")
    print(f"Filtered retrieval {name} submitted as {job}", flush=True)
    return True


if __name__ == "__main__":
    pending = [(s, d) for s in ("pilot", "full") for d in ("musique", "qasper")]
    while pending:
        for item in pending.copy():
            try:
                if process(*item):
                    pending.remove(item)
            except subprocess.CalledProcessError as exc:
                if exc.returncode != 255:
                    raise
                print("SSH disconnected. Retrying.", flush=True)
                break
        if pending:
            time.sleep(45)
