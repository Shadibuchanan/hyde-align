"""Mirror the two completed ICE experiments, verify their scores and write the results."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
REMOTE = "scratch/hyde-align/milestone-9dc173e/runs/ice-9dc173e/creative"
OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=12"]


def fetch(stage, job):
    base = HERE / stage
    dest = base / job
    if dest.is_dir():
        return
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        subprocess.run(["scp", *OPTIONS, "-qr", f"pace-ice:{REMOTE}/{stage}/{job}", tmp], check=True, timeout=240)
        new = Path(tmp) / job
        assert (new / "summary.json").is_file()
        new.rename(dest)


def verify_and_report(job):
    sa = HERE / "short-answer" / job
    fa = HERE / "fusion-answers" / job
    for command in [
        ["short-answer/score.py", str(sa), "fallback/archive/musique-answers"],
        ["fusion-answers/score.py", str(fa)],
        ["retry_control.py", job],
    ]:
        subprocess.run([sys.executable, "-B", *command], cwd=HERE, check=True, stdout=subprocess.DEVNULL)
    m = json.loads((sa / "summary.json").read_text())
    q = json.loads((fa / "summary.json").read_text())
    retry = json.loads((HERE / "retry_control.json").read_text())
    lines = ["# Fresh reader experiments", "", f"PACE ICE job {job} evaluated 100 frozen training questions per dataset with Gemma 3 4B. Each comparison used the same server and scoring code.", "",
             "## MuSiQue answer instructions", "",
             "| Retrieval | Answer instruction | Exact / 100 | Token F1 | Abstentions |",
             "| --- | --- | ---: | ---: | ---: |"]
    for name, label in [("dense", "MiniLM"), ("hyde", "Raw HyDE")]:
        for arm in ["original", "short"]:
            r = m["arms"][name + "_" + arm]
            lines.append(f"| {label} | {arm} | {100*r['exact_match']:.0f} | {r['f1']:.2%} | {r['insufficient']} |")
    lines += ["", "The short instruction requested just the name, date, number or phrase in the answer field. Evidence, citation requirements and abstention policy were held fixed within each pair. [Paired comparisons](short-answer/" + job + "/summary.json)",
              "", "## QASPER rank fusion", "", "| Retrieval | Complete evidence in reader context / 100 | Exact / 100 | Token F1 | Abstentions |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for key, desc in [("raw","Raw HyDE"),("two_way","BM25 + MiniLM"),("fusion","BM25 + MiniLM + HyDE")]:
        r = q["arms"][key]
        lines.append(f"| {desc} | {100*r['complete']:.0f} | {100*r['exact_match']:.0f} | {r['f1']:.2%} | {100*r['insufficient']:.0f} |")
    lines += ["", "The QASPER reader used the original prompt with each ranking. [Paired comparisons and paper-level bootstrap intervals](fusion-answers/" + job + "/summary.json)",
              "", "## Retrying after an archived dense answer abstained", "",
              "Each rule retains the original dense answer on questions where the first attempt answered. Each starts a second generation on the same previously unanswered questions. All scores below use the entire 100-question cohort.", "",
              "| Dataset | Second retrieval | Answers recovered | Final exact / 100 | Final token F1 |",
              "| --- | --- | ---: | ---: | ---: |"]
    for ds, label in [("musique", "MuSiQue"), ("qasper", "QASPER")]:
        for method, desc in [("dense","same dense evidence"), ("hyde","raw HyDE evidence")]:
            r = retry[ds]["methods"][method]
            lines.append(f"| {label} | {desc} | {r['returned']} / {retry[ds]['initial_abstentions']} | {100*r['exact_match']:.0f} | {r['f1']:.2%} |")
    tmp = HERE / "gpu-results.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(HERE / "gpu-results.md")
    index = HERE / "results.md"
    base = index.read_text(encoding="utf-8").partition("\n## Fresh GPU experiments")[0]
    temp_index = index.with_suffix(".tmp")
    temp_index.write_text(base + "\n## Fresh GPU experiments\n\n[Verified paired reader results](gpu-results.md)\n", encoding="utf-8")
    temp_index.replace(index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job")
    parser.add_argument("--once", action="store_true")
    a = parser.parse_args()
    assert a.job.isdigit()
    while True:
        try:
            proc = subprocess.run(["ssh", *OPTIONS, "pace-ice", f"sacct -nXP -j {a.job} -o State"], capture_output=True, text=True, timeout=35, check=True)
            state = proc.stdout.strip()
            print(datetime.datetime.now().isoformat(timespec="seconds"), state, flush=True)
            if state == "COMPLETED":
                for stage in ("short-answer", "fusion-answers"):
                    fetch(stage, a.job)
                verify_and_report(a.job)
                break
            if state and state not in ("RUNNING", "PENDING", "COMPLETING", "CONFIGURING", "REQUEUED"):
                raise RuntimeError(f"Slurm job {a.job} ended in {state}")
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(str(exc), flush=True)
        except subprocess.CalledProcessError as exc:
            if exc.cmd[0] not in ("ssh", "scp"):
                raise
            print(str(exc), flush=True)
        if a.once:
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
