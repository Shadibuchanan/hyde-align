"""Mirror job 7431973 after completion and verify ICE scores locally."""
import datetime
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time

from score import score

HERE = Path(__file__).resolve().parent
JOB = (HERE / "job.txt").read_text().strip()
assert JOB == "7431973"
REMOTE = "scratch/hyde-align/milestone-9dc173e/runs/ice-9dc173e/decision-study/dev-reader"
OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=12"]


def equivalent(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(equivalent(x, y) for x,y in zip(a,b))
    if isinstance(a, float) and isinstance(b, (int,float)):
        return math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-12)
    return a == b


def verify(folder):
    from_ice = json.loads((folder / "summary.json").read_bytes())
    result = score(folder)
    assert equivalent(from_ice, result), "Local rescoring differs from ICE"
    return result


def report(result):
    lines = [
        "# Held-out MiniLM answers after evidence selection", "",
        "The two arms use five source paragraphs from the same ten MiniLM retrieved. Gemma receives the same question and dataset-specific answer instruction. The GPT-selected arm keeps the original retrieval order.", "",
        "| Dataset | Questions | First-five F1 | Selected-five F1 | Paired change, 95% interval | F1 gains / losses / ties | Exact matches, first → selected |",
        "| --- | ---: | ---: | ---: | --- | --- | --- |"]
    for ds,d in result["datasets"].items():
        a, b = [d["arms"][name] for name in ("first_five", "panel_five")]
        v=d["panel_minus_first"]["f1"]
        lo, hi = v["ci95"]
        n = d["questions"]
        label = {"musique": "MuSiQue", "qasper": "QASPER"}[ds]
        lines.append(f"| {label} | {n} | {a['f1']*100:.2f} | {b['f1']*100:.2f} | {v['delta']*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}] | {v['gain']} / {v['loss']} / {v['tie']} | {n*a['exact_match']:.0f} → {n*b['exact_match']:.0f} |")
    lines += ["", "The secondary answer check used 60 frozen development questions per dataset. Each interval uses 10,000 paired bootstrap draws over 46 MuSiQue subquestion groups or 54 QASPER papers. Intervals condition on the frozen selectors and single reader completions. The endpoints were fixed before evaluating this development slice. [Protocol](../validation/protocol.md)", "",
              f"PACE ICE job {JOB} produced {result['physical_generations']} distinct Gemma completions for {result['arm_outcomes']} arm outcomes. Identical prompts within a question shared one completion. The local scorer reconstructed every prompt, verified source hashes, and reproduced the remote summary. [Scores]({JOB}/summary.json) · [Question outcomes]({JOB}/per_question.jsonl) · [Raw completions]({JOB}/responses.jsonl)", ""]
    (HERE / "results.md").write_text("\n".join(lines), encoding="utf-8")


def collect():
    destination = HERE / JOB
    if destination.is_dir():
        report(verify(destination))
        return
    previous = None
    while True:
        try:
            cmd = f"sacct -nXP -j {JOB} -o State,Elapsed,ExitCode; if test -f {REMOTE}/{JOB}/responses.jsonl; then wc -l < {REMOTE}/{JOB}/responses.jsonl; fi"
            output = subprocess.check_output(["ssh", *OPTIONS, "pace-ice", cmd], text=True, timeout=35).strip()
            state = output.split("|", 1)[0]
            if output != previous:
                print(datetime.datetime.now().isoformat(timespec="seconds"), output, flush=True)
                previous = output
            if state == "COMPLETED":
                with tempfile.TemporaryDirectory(dir=HERE) as tmp:
                    subprocess.run(["scp", *OPTIONS, "-qr", f"pace-ice:{REMOTE}/{JOB}", tmp], check=True, timeout=180)
                    fetched = Path(tmp) / JOB
                    result = verify(fetched)
                    fetched.rename(destination)
                report(result)
                print("Verified complete archive and wrote results.md", flush=True)
                return
            if state and state not in {"RUNNING", "PENDING", "COMPLETING", "CONFIGURING", "REQUEUED"}:
                raise RuntimeError(f"Slurm job {JOB} ended in {state}")
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
            print(str(e), flush=True)
        time.sleep(45)


if __name__ == "__main__":
    collect()
