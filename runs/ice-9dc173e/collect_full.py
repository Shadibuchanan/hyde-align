"""Mirror verified full-run metrics from ICE into this experiment directory."""
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
REMOTE = "scratch/hyde-align/milestone-9dc173e"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "pace-ice"]


def replace(path, content):
    partial = path.with_suffix(path.suffix + ".tmp")
    partial.write_text(content, encoding="utf-8")
    partial.replace(path)


def collect():
    source = """from pathlib import Path
import json
from verify_answers import verify
records = {}
for dataset, manifest in [('musique','milestone-100'),('qasper','qasper-100')]:
    compare = Path('runs') / f'full-{dataset}-comparison.json'
    if compare.exists():
        records[compare.name] = json.loads(compare.read_text())
    folder = Path('runs') / f'{dataset}-answers'
    dest = Path('runs') / f'{dataset}-answers-verified.json'
    if (folder/'summary.json').exists() and not dest.exists():
        data = verify(folder, Path('results') / manifest / 'manifest.json')
        tmp = dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(dest)
    if dest.exists() and dest.stat().st_size:
        records[dest.name] = json.loads(dest.read_text())
print(json.dumps(records))
"""
    result = subprocess.run(SSH + [f"cd {REMOTE} && python3 -"], input=source,
                            check=True, capture_output=True, text=True, timeout=60)
    records = json.loads(result.stdout)
    available, answers = {}, {}
    for dataset in ("musique", "qasper"):
        comparison = f"full-{dataset}-comparison.json"
        answer = f"{dataset}-answers-verified.json"
        if comparison in records:
            available[dataset] = records[comparison]
            assert available[dataset]["questions"] == 100
        if answer in records:
            answers[dataset] = records[answer]
        for file in (comparison, answer):
            if file in records:
                replace(ROOT / file, json.dumps(records[file], indent=2))
    report = ["# Full training-set HyDE results", "",
              "Each row compares the same 100 questions before and after OpenAI passage filtering.", "",
              "| Dataset | Metric | Raw HyDE | Filtered HyDE | Improved | Worsened | Tied |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for dataset, record in available.items():
        for metric, row in record["metrics"].items():
            report.append(f"| {dataset} | {metric} | {row['raw']:.2%} | {row['filtered']:.2%} | "
                          f"{row['improved']} | {row['worsened']} | {row['tied']} |")
    for dataset, record in available.items():
        report.extend(["", f"{dataset} used {record['raw_run']} for raw HyDE. "
                       f"The judge dropped {record['decisions'].get('dropped', 0)} passages. "
                       f"{record['fallback']} questions fell back to the original query."])
    if not available:
        report = ["# Full training-set HyDE results", "",
                  "The full paired retrieval runs are pending. The verified 32-question checkpoint is in [the experiment report](results.md)."]
    report.extend(["", "## Answer quality", ""])
    if answers:
        report.extend(["| Dataset | Method | Token F1 | Exact match | Abstentions | Invalid JSON |",
                       "| --- | --- | ---: | ---: | ---: | ---: |"])
        for dataset, methods in answers.items():
            for method, values in methods.items():
                report.append(f"| {dataset} | {method} | {values['f1']:.2%} | {values['exact_match']:.2%} | "
                              f"{values['abstentions']} | {values['invalid_json']} |")
    else:
        report.append("Full answer-generation scores are pending.")
    replace(ROOT / "full-results.md", "\n".join(report) + "\n")
    return len(available) == len(answers) == 2


if __name__ == "__main__":
    while True:
        try:
            if collect():
                break
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            print(f"Will retry collection: {type(exc).__name__}", flush=True)
        time.sleep(120)
