"""Publish status snapshots and score completed wider-search predictions through the deadline."""
import argparse
import ctypes
import datetime as dt
import json
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent
END = dt.datetime(2026, 12, 1, 16, 4, 38, tzinfo=dt.timezone.utc)
PYTHON = HERE / "rerank/.venv/Scripts/python.exe"


def load(path):
    return json.loads((HERE / path).read_bytes())


def write(path, text):
    target = HERE / path
    tmp = target.with_suffix(".publishing")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(target)


def report(now):
    ended = now >= END
    title = "13-hour decision-model experiment report" if ended else "Decision-model experiment progress"
    lines = ["# " + title, "", f"Updated {now:%Y-%m-%d %H:%M UTC}. Scheduled cutoff 2026-12-01 16:04 UTC.", "",
             "## Which selector kept the evidence?", "",
             "Each comparison used the same ten candidates and passed five paragraphs onward. Complete means that every paragraph in at least one annotated support set was retained.", "",
             "| Cohort | Dataset | Questions | First five | Reranker five | Jev five | Jev-only / reranker-only |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for name,r in load("rerank/summary.json").items():
        cohort,ds=name.split("/")
        arms=r["arms"]
        pair=r["paired"]["jev_minus_reranker"]
        lines.append(f'| {cohort} | {ds} | {r["questions"]} | {arms["first"]["complete_count"]} | {arms["reranker"]["complete_count"]} | {arms["jev"]["complete_count"]} | {pair["left_only_complete"]} / {pair["right_only_complete"]} |')
    if (HERE/"bge/summary.json").is_file():
        lines+=["","The larger BGE reranker provides a second independent comparator on the same questions.","",
                "| Cohort | Dataset | BGE | Jev | Jev minus BGE, percentage points (95% interval) |",
                "|---|---|---:|---:|---:|"]
        for name,r in load("bge/summary.json").items():
            cohort,ds=name.split("/")
            pair=r["paired"]["jev_minus_reranker"]["complete"]
            low,high=pair["ci95"]
            lines.append(f'| {cohort} | {ds} | {r["arms"]["reranker"]["complete_count"]} | {r["arms"]["jev"]["complete_count"]} | {100*pair["delta"]:+.1f} ({100*low:+.1f}, {100*high:+.1f}) |')
        lines+=["","[BGE evidence comparison](bge/summary.json) and [cluster sign-flip sensitivity check](paired-check.md)."]
    lines += ["", "[Figure with paired uncertainty](evidence-comparison.png). Jev retained complete support on 131 of the 139 questions where the original ten contained it. Gold-assisted swaps can repair the remaining eight. Another 101 need evidence outside the original ten. [Question-level diagnostic](oracle/selections.jsonl)",
              "", "## Can fewer Jev calls preserve evidence?", "",
              "On confirmation, the reranker's fifth-to-sixth score gap determined whether to call Jev. The cutoff was fitted on the first cohort and compares within each dataset.", "",
              "| Dataset | Jev calls / 60 | Never call | Gated | Always call | Random calls, expected |",
              "|---|---:|---:|---:|---:|---:|"]
    for ds in ("musique","qasper"):
        r=load("call-gate/summary.json")["confirmation/"+ds]
        lines.append(f'| {ds} | {r["call"]} | {r["reranker"]} | {r["policy"]} | {r["jev"]} | {r["random_expected"]:.1f} |')
    lines += ["", "The gate called Jev on 62/120 confirmation questions and recovered complete evidence on 65. Always calling Jev recovered 70 and the cross-encoder alone recovered 51. The within-dataset intervals for the gate's advantage over randomly choosing the same number of calls both cross zero. [Call policy and intervals](call-gate/summary.json)",
              "", "In another test, switching from Jev's most likely set to its five highest individual inclusion probabilities changed 56 of the 120 confirmation sets. Both policies recovered complete evidence on 70. Widening uncertain selections to all ten recovered one additional complete set. [Decision results](decision/results.md)",
              "", "## Search outside the original ten", ""]
    with closing(sqlite3.connect((HERE/"expand/outside.sqlite3").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        count=db.execute("select count(distinct qid) from predictions").fetchone()[0]
    if count==240 and not (HERE/"expand/summary.json").is_file():
        subprocess.run([str(PYTHON), str(HERE/"expand/evaluate.py")], check=True, timeout=90, stdout=subprocess.DEVNULL)
    if (HERE/"expand/summary.json").is_file():
        lines.extend(["All 5,934 additional paragraph scores are available. Complete-support counts follow for the 60 confirmation questions per dataset.", "",
                      "| Dataset | Jev | Widen on entropy | Widen on entropy, keep three Jev passages | Always rerank whole bundle |","|---|---:|---:|---:|---:|"])
        for ds in ("musique","qasper"):
            s=load("expand/summary.json")["confirmation/"+ds]["complete"]
            lines.append(f'| {ds} | {s["jev"]} | {s["gate_full"]} | {s["gate_hybrid"]} | {s["full"]} |')
        lines+=["","[Wider-search protocol](expand/protocol.md) and [paired comparisons](expand/summary.json)."]
    else:
        lines.append(f"{count}/240 question bundles have checkpointed wider-search predictions.")
    lines += ["","## Can a small local model learn from Jev?", "",
              "The student learned weights for paragraph and paragraph-pair features from Jev's development probabilities. It uses the standard cross-encoder at inference. The shuffled control permutes Jev's labels across training questions.", ""]
    fresh=HERE/"fresh-open"
    if all((fresh/name).is_file() for name in ("musique.jsonl","qasper.jsonl","minilm_scores.jsonl")) and not (HERE/"student/fresh-summary.json").is_file():
        subprocess.run([sys.executable,str(HERE/"student/evaluate.py"),"--fresh-inputs",str(fresh),"--fresh-scores",str(fresh/"minilm_scores.jsonl")],
                       check=True,timeout=150,stdout=subprocess.DEVNULL)
    lines+=["| Cohort | Dataset | Questions | Reranker | Student | Student without pair features | Shuffled teacher |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for label in ("confirmation","fresh"):
        if not (HERE/f"student/{label}-summary.json").is_file():
            continue
        for ds,r in load(f"student/{label}-summary.json")["datasets"].items():
            a=r["arms"]
            lines.append(f'| {label} | {ds} | {r["n"]} | {a["reranker"]["complete"]} | {a["full"]["complete"]} | {a["additive"]["complete"]} | {a["shuffled"]["complete"]} |')
    if (HERE/"student/fresh-summary.json").is_file():
        lines+=["","On newly drawn questions, the student's six-question confirmation lead on MuSiQue narrowed to one (three gains, two losses). Both selectors recovered all required evidence on the same number of QASPER questions. The frozen five-of-ten policy could not run on one seven-paragraph paper. [Fresh question-level comparison](student/fresh-summary.json)."]
    lines+=["", "[Student protocol](student/protocol.md), [independent verification](student/verification.md), and [paired confirmation intervals](student/confirmation-summary.json).",
            "","## Reader outcomes", ""]
    reader=load("reader/summary.json")
    lines.append(f'Pinned Gemma has {reader["saved_unique"]} saved distinct requests. {reader["missing"]} distinct requested prompts still lack a verified completion.')
    if ended and reader["missing"]:
        lines+=["","The PACE collector retried through the experiment window. [SSH and job-submission log](reader/collector.log)."]
    lines += ["", "| Cohort | Dataset | Arm | Completed / 60 | F1 | Exact matches |","|---|---|---|---:|---:|---:|"]
    for name,r in reader["results"].items():
        cohort,ds=name.split("/")
        for arm in ("first_five","jev_map","reranker","jev_entropy","all_ten"):
            if arm not in r["arms"]:
                continue
            a=r["arms"][arm]
            n=a["completed"]
            f1=f'{100*a["f1"]:.2f}%' if n==60 and "f1" in a else "pending"
            em=a.get("exact_match",a.get("em"))
            if em is not None and n==60:
                em=round(n*em)
            else:
                em="pending"
            lines.append(f"| {cohort} | {ds} | {arm} | {n} | {f1} | {em} |")
    lines+=["", "[Paired reader results](reader/summary.json), [answers on questions where Jev recovered missing evidence](answer-gains.md), [held-out budget control](reader/gate.md), and [citation outcomes](reader/citations.md).", "",
            "## Local Qwen answer comparison", "",
            "Qwen2.5-1.5B-Instruct runs on the local CPU. The following paired comparison uses only questions completed for every core arm on this reader."]
    if (HERE/"second-reader/summary.json").is_file():
        q=load("second-reader/summary.json")
        if q["completed_question_blocks"]==240:
            if not (HERE/"core-results.md").is_file():
                subprocess.run([sys.executable,str(HERE/"core-results.py")],check=True,timeout=60)
            lines+=["","[Complete three-arm comparison with confidence intervals](core-results.md)."]
        lines += ["", f'{q["completed_question_blocks"]}/240 completed three-arm questions. {q["core_completed_prompts"]}/{q["core_planned_prompts"]} distinct core requests checked in. Status: {q["status"]}.',
                  "", "| Cohort | Dataset | Completed | Reader arm | F1 | Exact matches |","|---|---|---:|---|---:|---:|"]
        for name,r in q["strata"].items():
            cohort,ds=name.split("/")
            for arm,a in r["arms"].items():
                lines.append(f'| {cohort} | {ds} | {a["questions"]} | {arm} | {100*a["f1"]:.2f}% | {round(a["questions"]*a["exact_match"])} |')
        lines+=["", "[Paired scores and uncertainty](second-reader/summary.json)."]
        if q.get("status")=="complete":
            lines+=["","On confirmation, sending all ten paragraphs to Qwen scored 28.53% F1 on MuSiQue and 31.93% on QASPER, versus 27.39% and 31.36% with Jev's five. The five-paragraph reader prompts used 45.2% and 39.6% fewer tokens. Both paired intervals for the answer difference include zero. The selector also consumes tokens, so these percentages apply only to the reader."]
    else:
        lines+=["","Model setup in progress. [Protocol](second-reader/README.md)."]
    if (HERE/"reader-size/summary.json").is_file():
        size_results=load("reader-size/summary.json")
        lines+=["","## Jev versus BGE with two answer readers","",
                f'{size_results["physical_receipts"]} distinct reader responses are included in the latest verified checkpoint. The comparison covers 60 planned questions per dataset.']
        if ended or size_results.get("status")=="complete":
            lines+=["","| Dataset | Reader | Paired questions | Jev F1 | BGE F1 | Jev minus BGE (95% paired interval) | Exact matches, Jev / BGE |",
                    "|---|---|---:|---:|---:|---:|---:|"]
            for ds,sizes in size_results["strata"].items():
                for size in ("1.5B","3B"):
                    s=sizes[size]
                    n=s["balanced_pairs"]
                    if not n:
                        continue
                    j,b=s["arms"]["jev"],s["arms"]["bge"]
                    f=s["paired"]["f1"]
                    ci=f.get("ci95")
                    interval=f" ({100*ci[0]:+.2f}, {100*ci[1]:+.2f})" if ci and all(v is not None for v in ci) else ""
                    lines.append(f'| {ds} | {size} | {n} | {100*j["f1"]:.2f}% | {100*b["f1"]:.2f}% | {100*f["delta"]:+.2f}{interval} | {round(n*j["exact_match"])} / {round(n*b["exact_match"])} |')
        lines+=["","[Answer-F1 figure](answers-comparison.png) · [Pairing, confidence intervals and token counts](reader-size/results.md) · [Contribution of answers and abstentions](reader-size/abstentions.md)."]
    lines+=["","## Additional scheduled comparisons",""]
    if (HERE/"local-selector/progress.json").is_file() and load("local-selector/progress.json").get("status")=="complete":
        lines+=["Qwen produced 240 valid evidence choices. It chose the first five displayed labels 197 times. The passages had been assigned to labels in a frozen randomized order. On confirmation, the small Qwen selector recovered complete evidence on 6/60 MuSiQue and 18/60 QASPER questions, versus Jev's 34/60 and 36/60. [Matched display-position control](display-control/results.md).",""]
    if (HERE/"fresh-open/answer-summary.json").is_file() and (HERE/"fresh-open/released-partial.json").is_file():
        lines+=["The separately frozen fresh primary comparison finished for 28 MuSiQue and 36 QASPER questions. With the same local Qwen answer reader, BGE evidence beat open-Qwen evidence 34.59% to 21.40% F1 on MuSiQue and 39.37% to 23.09% on QASPER. The QASPER paired interval excludes zero. These outcomes concern the open selector. Hosted Jev was evaluated on the two earlier cohorts. [Fresh reader results](fresh-open/reader-results.md).",""]
    if (HERE/"fresh-open/recovery/progress.json").is_file() and load("fresh-open/recovery/progress.json").get("status")=="complete":
        lines+=["The secondary analysis covered all 106 fresh questions eligible for a five-of-ten decision. On the 47 MuSiQue questions, the open Qwen selector, BGE, and the student recovered 4, 17 and 16 complete evidence sets; corresponding answer F1 was 19.29%, 29.42% and 19.28%. On the 59 QASPER questions, evidence counts were 16, 28 and 29, with answer F1 of 20.61%, 34.62% and 33.31%. The separate 64-question primary analysis retained its original denominator. [Full secondary results](fresh-open/recovery/results.md).",""]
    for target in ("hop-reader/results.md","local-selector/results.md","display-control/results.md","display-control/rotation-results.md","rating-control/results.md","fresh-open/results.md","fresh-open/reader-results.md","fresh-open/recovery/results.md","bge/README.md","rerank/audit.md","runtime-health/health.json"):
        if (HERE/target).is_file():
            lines.append(f"- [{target}]({target})")
    if (HERE/"display-control/rotation-summary.json").is_file() and load("display-control/rotation-summary.json").get("balanced_questions")==32:
        lines+=["","Moving the first five passages to the end of the display kept only 17 of 160 originally selected paragraph slots across 32 questions. Qwen nevertheless repeated 145 of 160 numeric-label slots. On 24 questions it chose labels 1–5 in both orders, which gave it two disjoint sets of passages. [Paired source identities](display-control/rotation-per-question.jsonl)."]
    if (HERE/"rating-control/verification.md").is_file():
        lines+=["","A second representation asked Qwen to rate every paragraph from zero to three. It assigned all ten paragraphs the same score on 61/64 displays. Its apparent accuracy under ties came from the rule used to break them. [Exhaustive tie-rule check](rating-control/verification.md)."]
    lines+=["", "The two hosted-Jev comparisons used previously studied cohorts, each with 60 observations per dataset. The later open-policy comparison used fresh questions and excluded prior papers and connected question families. The confidence intervals in linked files resample papers or connected question families. Answer scores and evidence coverage measure different outcomes.", ""]
    if (HERE/"reader-size/summary.json").is_file() and load("reader-size/summary.json").get("status")=="complete":
        lines[4:4]=["Jev improved multi-hop evidence selection against both independent rerankers. On confirmation MuSiQue it preserved full supporting evidence on 34/60 questions, versus 24 for BGE, 19 for MS MARCO MiniLM and 18 for ordinary retrieval. With the 3B reader, Jev beat BGE by 6.84 answer-F1 points (95% paired interval +1.97 to +12.46). Both arms had low exact accuracy, 2/60 and 0/60, respectively. On confirmation QASPER both approaches produced 3/60 exact answers with the 3B reader, and their F1 difference was 0.17 points (−5.40 to +6.17).","","The new Qwen and reranker experiments ran on the local CPU. The 240 hosted Jev decisions came from saved responses. The independent fresh cohort evaluated open selection policies. [Preregistered reader comparison](reader-size/protocol.md) · [Complete reader results](reader-size/results.md).",""]
    if (HERE/"verification.json").is_file():
        n=load("verification.json")["total_new_local_responses"]
        lines+=["",f"Verified {n:,} new local model responses. The total excludes cross-encoder scores, archived hosted decisions, and the 145 earlier local answers reused in the reader-size comparison. No new paid API calls were needed. [Per-experiment counts and result hashes](verification.json).",""]
        lines+=["Poteto-mode's *Explain the Number* principle shaped the matched five-paragraph comparisons and the separate all-ten budget control. *Prove It Works* shaped the independent replay of raw responses, paragraph identities and scores. [Timestamped decisions](decisions.tsv).",""]
    body="\n".join(lines)
    write("report.md",body)
    elapsed_hour=int((now-(END-dt.timedelta(hours=13))).total_seconds()//3600)
    hourly=HERE/"hourly"
    hourly.mkdir(exist_ok=True)
    checkpoint=hourly/f"hour-{max(0,min(13,elapsed_hour)):02d}.md"
    if not checkpoint.exists():
        checkpoint.write_text(body,encoding="utf-8")
    if ended:
        write("closing-report.md",body)
    return count, reader["missing"]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--once",action="store_true")
    once=parser.parse_args().once
    previous=None
    loaded=Path(__file__).stat().st_mtime_ns
    # On plugged-in Windows machines keep this bounded local research process runnable.
    class Power(ctypes.Structure):
        _fields_=[("ac",ctypes.c_ubyte),("status",ctypes.c_ubyte),("percent",ctypes.c_ubyte),("flags",ctypes.c_ubyte),
                  ("remaining",ctypes.c_uint32),("full",ctypes.c_uint32)]
    while True:
        if loaded!=Path(__file__).stat().st_mtime_ns:
            os.execv(sys.executable,[sys.executable,*sys.argv])
        now=dt.datetime.now(dt.timezone.utc)
        try:
            state=report(now)
            if state!=previous:
                print(now.isoformat(),state,flush=True)
                previous=state
        except Exception as exc:
            print(now.isoformat(),repr(exc),flush=True)
            if once or now>=END:
                raise
        if once or now>=END:
            break
        if os.name=="nt":
            power=Power()
            if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(power)):
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if power.ac==1 else 0x80000000)
        time.sleep(min(60,max(0,(END-dt.datetime.now(dt.timezone.utc)).total_seconds())))


if __name__=="__main__":
    main()
