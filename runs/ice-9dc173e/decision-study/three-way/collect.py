"""Collect the held-out Jev reader job and verify its outputs against the frozen inputs."""
import datetime
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import time

from answers import ARCHIVE, DEV, HERE, TRAIN, ac, inputs

JOB = (HERE / "job.txt").read_text().strip()
assert JOB == "7436622"
REMOTE = "scratch/hyde-align/milestone-9dc173e/runs/ice-9dc173e/decision-study/three-way"
OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=12"]
FILES = ("decision_hashes.json", "new_completions.jsonl", "per_question.jsonl", "summary.json")


def verify(folder):
    choices = HERE / "choices.jsonl"
    provider_rows = ac.read(HERE.parent / "jev/heldout/decisions.jsonl")
    fields = ("dataset", "question_id", "model", "selected_ids")
    assert ac.read(choices) == [{k:r[k] for k in fields} for r in provider_rows]
    plans, cache, configs, examples = inputs([choices], False)
    expected = plans.keys() - cache.keys()
    fresh = ac.read(folder / "new_completions.jsonl")
    assert len(expected) == len(fresh) == 102
    assert {TRAIN["request_key"](row) for row in fresh} == expected
    assert len({r["completion"]["id"] for r in list(cache.values())+fresh}) == len(cache)+len(fresh)
    code, _ = ac.canonical(HERE)
    by_digest = {(r["dataset"],r["question_id"],r["prompt_sha256"]):r for r in list(cache.values())+fresh}
    rows = ac.read(folder / "per_question.jsonl")
    assert len(rows) == 120 and {(r["dataset"],r["question_id"]) for r in rows} == examples.keys()
    same = runpy.run_path(str(DEV / "collect.py"))["equivalent"]
    for r in rows:
        ds, qid = r["dataset"], r["question_id"]
        source = examples[ds,qid]
        pool = {p["paragraph_id"]:p for p in source["context"]}
        for arm in ("first_five", "panel_five", "jev"):
            data = r[arm]
            ids = data["paragraph_ids"]
            assert ids == [pid for pid in pool if pid in ids] and len(set(ids)) == 5
            ctx = "\n\n".join(f"[P{i}] {pool[pid]['title'] or ''}\n{pool[pid]['text']}" for i,pid in enumerate(ids,1))
            expected_hash = ac.sha(configs[ds]["prompt"].format(question=source["question"],context=ctx))
            assert expected_hash == data["prompt_sha256"]
            completion = by_digest[(ds,qid,expected_hash)]["completion"]
            assert completion["model"] == configs[ds]["model"]
            parsed, invalid = ac.parse_output(completion["choices"][0]["message"]["content"])
            answer = "" if parsed["insufficient"] else parsed["answer"]
            assert data["prediction"] == answer and data["invalid_json"] == invalid
            assert data["insufficient"] == parsed["insufficient"]
            for metric, value in ac.score(answer, source["references"], code).items():
                assert same(value, data[metric])
    summary_path = folder / "summary.json"
    remote_summary = json.loads(summary_path.read_bytes())
    subprocess.run([sys.executable, "-B", str(HERE/"answers.py"), "--decisions", str(choices),
                    "--out", str(folder)], check=True)
    local_summary = json.loads(summary_path.read_bytes())
    assert same(remote_summary, local_summary)
    assert local_summary["new_gemma_prompts"] == 102 and local_summary["reused_archived_prompts"] == 18
    return local_summary, rows


def report(summary, rows):
    lines = ["# Held-out reader comparison with Jev", "",
             "Each selector supplied five paragraphs from the same frozen MiniLM top ten. Gemma read the paragraphs in retrieval order using the original dataset-specific answer prompt.", "",
             "| Dataset | Five-paragraph source | Answer F1 | Exact matches / 60 | Abstentions / 60 | Complete evidence / 60 |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    names = {"first_five":"MiniLM first five", "panel_five":"GPT-4.1 mini", "jev":"Jev 1.14.0"}
    for ds, result in summary["datasets"].items():
        for arm, metrics in result["arms"].items():
            label = {"qasper":"QASPER", "musique":"MuSiQue"}[ds]
            lines.append(f"| {label} | {names[arm]} | {100*metrics['f1']:.2f} | {60*metrics['exact_match']:.0f} | {60*metrics['insufficient']:.0f} | {60*metrics['complete_evidence']:.0f} |")
    lines += ["", "| Dataset | Jev compared with | Paired F1 change, points | 95% interval | F1 gains / losses / ties |",
              "| --- | --- | ---: | --- | --- |"]
    for ds,result in summary["datasets"].items():
        for arm, paired in result["jev_minus"].items():
            f1 = paired["f1"]
            delta = [r["jev"]["f1"]-r[arm]["f1"] for r in rows if r["dataset"] == ds]
            gain, loss = sum(x > 1e-12 for x in delta), sum(x < -1e-12 for x in delta)
            label = {"qasper":"QASPER", "musique":"MuSiQue"}[ds]
            lo,hi = f1["ci95"]
            lines.append(f"| {label} | {names[arm]} | {100*f1['delta']:+.2f} | [{100*lo:+.2f}, {100*hi:+.2f}] | {gain} / {loss} / {len(delta)-gain-loss} |")
    lines += ["", "Intervals use 10,000 paired bootstrap draws, grouped by 46 MuSiQue subquestion components or 54 QASPER papers. They condition on this development slice and a single answer per unique prompt.", "",
              f"PACE ICE job {JOB} generated 102 new Gemma responses. The remaining 18 Jev prompts exactly matched archived prompts. Local verification reconstructed all 360 arm prompts and scores from the frozen sources and complete reader outputs. [Scores]({JOB}/summary.json) · [Per-question answers]({JOB}/per_question.jsonl) · [New completions]({JOB}/new_completions.jsonl)", ""]
    (HERE/"reader-results.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    out = HERE / JOB
    if out.exists():
        report(*verify(out))
        return
    previous = None
    while True:
        try:
            cmd = f"sacct -nXP -j {JOB} -o State,Elapsed,ExitCode; if test -f {REMOTE}/{JOB}/new_completions.jsonl; then wc -l < {REMOTE}/{JOB}/new_completions.jsonl; fi"
            status = subprocess.check_output(["ssh", *OPTIONS, "pace-ice", cmd], text=True, timeout=35).strip()
            if previous != status:
                print(datetime.datetime.now().isoformat(timespec="seconds"), status, flush=True)
                previous = status
            state = status.split("|", 1)[0]
            if state == "COMPLETED":
                manifests = subprocess.check_output(["ssh", *OPTIONS, "pace-ice",
                    f"cd {REMOTE}/{JOB} && sha256sum {' '.join(FILES)}"], text=True, timeout=35).splitlines()
                hashes = dict(reversed(line.split()) for line in manifests)
                assert hashes.keys() == set(FILES)
                with tempfile.TemporaryDirectory(dir=HERE) as tmp:
                    subprocess.run(["scp", *OPTIONS, "-qr", f"pace-ice:{REMOTE}/{JOB}", tmp], check=True, timeout=180)
                    fetched = Path(tmp) / JOB
                    assert all(hashlib.sha256((fetched/k).read_bytes()).hexdigest()==v for k,v in hashes.items())
                    result = verify(fetched)
                    fetched.rename(out)
                report(*result)
                print("Verified 360 arm outcomes and published reader-results.md", flush=True)
                return
            if state and state not in ("PENDING","RUNNING","COMPLETING","REQUEUED","CONFIGURING"):
                raise RuntimeError(f"Job {JOB} ended in {state}")
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            print(str(exc), flush=True)
        time.sleep(45)


if __name__ == "__main__":
    main()
