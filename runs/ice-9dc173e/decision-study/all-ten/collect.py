"""Collect the completed PACE run and independently replay all three arms locally."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
REMOTE="scratch/hyde-align/milestone-9dc173e/runs/ice-9dc173e/decision-study/all-ten"
OPTIONS=["-o","BatchMode=yes","-o","ConnectTimeout=12"]


def report(summary,job):
    lines=["# All ten MiniLM paragraphs versus Jev's five","",
           f"PACE job {job} generated 120 all-ten Gemma answers on the previously evaluated confirmation slice. The comparison reuses the 240 archived five-paragraph outcomes. Each question uses the same pinned retriever, reader, decoding settings, answer instruction, and original retrieval order. This is a follow-up analysis on the same questions.","",
           "| Dataset | Reader input | Answer F1 | Exact / 60 | Abstained / 60 | Mean prompt tokens | Mean output tokens |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for ds,name in [("musique","MuSiQue"),("qasper","QASPER")]:
        for arm,label in [("first_five","First five"),("selected_five","Jev five"),("all_ten","All ten")]:
            v=summary[ds]["arms"][arm]
            lines.append(f"| {name} | {label} | {100*v['f1']:.2f}% | {60*v['exact_match']:.0f} | {60*v['insufficient']:.0f} | {v['prompt_tokens']:.1f} | {v['completion_tokens']:.1f} |")
    lines+=["","The primary comparison is Jev-five minus all-ten token F1. Nominal 95% intervals use 10,000 paired bootstrap draws grouped by MuSiQue subquestion component or QASPER paper.",""]
    for ds,name in [("musique","MuSiQue"),("qasper","QASPER")]:
        s=summary[ds]
        f=s["five_minus_ten"]["selected_five"]["f1"]
        lo,hi=f["ci95"]
        saving=1-s["arms"]["selected_five"]["prompt_tokens"]/s["arms"]["all_ten"]["prompt_tokens"]
        lines.append(f"- {name} F1 difference was {100*f['delta']:+.2f} points ({100*lo:+.2f} to {100*hi:+.2f}). Jev gained F1 on {f['gains']} questions and lost it on {f['losses']}. Its reader prompts used {saving:.1%} fewer tokens on average.")
    usd=sum(v["selector_cost"]["selector_usd"] for v in summary.values())
    lines+=["",f"The Jev arm used one previously measured selector call per question (estimated ${usd:.5f} total). The all-ten arm incurred zero selector charges. Reader tokens measure reader workload; the original runs do not establish a dollar rate for PACE GPU time. No additional Jev calls were made. No equivalence or noninferiority margin was set.","",
            "[Paired metrics](outputs/summary.json) · [Question-level outcomes](outputs/per_question.jsonl)"]
    (HERE/"results.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def main():
    job=(HERE/"job.txt").read_text().strip()
    assert job.isdigit()
    previous=None
    while True:
        try:
            status=subprocess.run(["ssh",*OPTIONS,"pace-ice",f"sacct -nXP -j {job} -o State,Elapsed,ExitCode"],check=True,capture_output=True,text=True,timeout=55).stdout.strip()
            if status!=previous:
                print(status,flush=True)
                previous=status
            state=status.partition("|")[0]
            if state=="COMPLETED":
                dest=HERE/"outputs"
                if not dest.exists():
                    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
                        subprocess.run(["scp",*OPTIONS,"-qr",f"pace-ice:{REMOTE}/outputs",tmp],check=True,timeout=180)
                        (Path(tmp)/"outputs").rename(dest)
                saved=json.loads((dest/"summary.json").read_bytes())
                subprocess.run([sys.executable,"-B",str(HERE/"run.py"),"score"],check=True)
                replay=json.loads((dest/"summary.json").read_bytes())
                from math import isclose
                def same(a,b):
                    if isinstance(a,dict): return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
                    if isinstance(a,list): return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
                    if isinstance(a,float): return isclose(a,b,rel_tol=1e-9,abs_tol=1e-12)
                    return a==b
                assert same(saved,replay), "Local replay and remote scores differ"
                report(replay,job)
                print("Verified and published all-ten comparison.",flush=True)
                return
            if state not in ("","PENDING","RUNNING","COMPLETING","CONFIGURING","REQUEUED"):
                raise RuntimeError(f"Job {job} ended in {status}")
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as e:
            if e.cmd[0] not in ("scp","ssh"): raise
            print(str(e),flush=True)
        time.sleep(40)


if __name__=="__main__":
    main()
