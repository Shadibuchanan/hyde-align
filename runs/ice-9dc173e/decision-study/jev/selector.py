"""Run one TypeSafe Choice per frozen MiniLM pool. Preflight and scoring are offline."""
import argparse
from contextlib import closing
from dataclasses import dataclass
from itertools import combinations
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "panel"))
from evidence_selector import MODEL as GPT_MODEL, SYSTEM, sha, tasks

MODEL = "jev-1.14.0"
ENDPOINT = "https://api.typesafe.ai/v1/systemone"
DATASETS = ("musique", "qasper")
VALIDATION = HERE.parent / "validation"
OPTIONS = {" ".join(map(str, labels)): labels for labels in combinations(range(1, 11), 5)}
QUESTION = {"type": "choice", "instructions": SYSTEM, "criteria": dict.fromkeys(OPTIONS)}
FROZEN_REQUESTS = "1885cd29629394138cdaf2b76436cc47a07b0eb7eadfd1b45fed26a2f635eb65"


@dataclass
class Case:
    dataset: str
    question_id: str
    display_order: list
    first: list
    gpt: dict
    body: str

    @property
    def prompt_hash(self):
        return sha(self.body)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def frozen_cases():
    comparisons = [r for ds in DATASETS for r in read_jsonl(VALIDATION / ds / "decisions.jsonl")]
    gpt = {(r["dataset"], r["question_id"]): r for r in comparisons}
    if len(gpt) != len(comparisons) or len(gpt) != 120:
        raise ValueError("Expected 120 unique archived GPT decisions")
    cases = []
    for ds, q, prompt, order, first in tasks("validation", DATASETS):
        archived = gpt[ds, q]
        if (archived["prompt_hash"], archived["display_order"], archived["model"]) != (sha(prompt), order, GPT_MODEL):
            raise ValueError(f"{ds} {q}: frozen GPT request mismatch")
        chosen = archived["selected_ids"]
        if len(set(chosen)) != 5 or len(chosen) != 5 or not set(chosen) <= set(order):
            raise ValueError(f"{ds} {q}: invalid archived selection")
        state = json.loads(prompt)["messages"][1]["content"]
        body = json.dumps({"model": MODEL, "state": state, "questions": {"evidence_set": QUESTION}},
                          separators=(",", ":"), ensure_ascii=False)
        cases.append(Case(ds, q, order, first, archived, body))
    manifest = "".join(f"{c.dataset}/{c.question_id} {c.prompt_hash}\n" for c in cases)
    if sha(manifest) != FROZEN_REQUESTS:
        raise ValueError("Request bytes differ from the frozen Jev protocol")
    return cases


def live_call(case):
    key = os.getenv("TYPESAFE_API_KEY")
    if not key:
        raise SystemExit("Set TYPESAFE_API_KEY in the process running the selector.")
    request = Request(ENDPOINT, data=case.body.encode(), headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json"})
    for attempt in range(5):
        try:
            with urlopen(request, timeout=120) as response:
                return {"response": json.load(response), "request_id": response.headers.get("x-request-id")}
        except HTTPError as error:
            # TypeSafe identifies these two statuses as rate-limit/overload rejections.
            error.close()
            if error.code not in (429, 529) or attempt == 4:
                raise RuntimeError(f"{case.dataset}/{case.question_id}: TypeSafe HTTP {error.code}") from None
            delay = error.headers.get("Retry-After", "")
            time.sleep(float(delay) if delay.isdigit() else 2 ** (attempt + 1))


def decision(case, receipt):
    response = receipt["response"]
    if response["model"] != MODEL:
        raise ValueError(f"Unexpected serving model: {response['model']}")
    usage = response["usage"]
    if any(type(usage[k]) is not int or usage[k] < 0 for k in ("input_tokens", "output_tokens")):
        raise ValueError("Invalid TypeSafe token usage")
    answers = response.get("answers")
    answer = answers.get("evidence_set") if isinstance(answers, dict) else None
    name = answer.get("choice") if isinstance(answer, dict) and answer.get("type") == "choice" else None
    labels = OPTIONS.get(name) if isinstance(name, str) else None
    return dict(dataset=case.dataset, question_id=case.question_id, model=MODEL, prompt_hash=case.prompt_hash,
                request_id=receipt.get("request_id"), display_order=case.display_order, returned_labels=labels,
                used_bypass=labels is None, selected_ids=case.first if labels is None else
                [case.display_order[i - 1] for i in labels], usage=usage)


def collect(cases, directory, call=live_call):
    directory.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(directory / "receipts.sqlite3", timeout=180)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS receipts (dataset TEXT, question_id TEXT, "
                   "prompt_hash TEXT, receipt TEXT, PRIMARY KEY (dataset, question_id))")
        for i, case in enumerate(cases, 1):
            # Serialize competing runners on this database, including the external call.
            db.execute("BEGIN IMMEDIATE")
            record = db.execute("SELECT prompt_hash, receipt FROM receipts WHERE dataset=? AND question_id=?",
                                (case.dataset, case.question_id)).fetchone()
            if record is None:
                receipt = call(case)
                db.execute("INSERT INTO receipts VALUES (?,?,?,?)", (
                    case.dataset, case.question_id, case.prompt_hash, json.dumps(receipt)))
            else:
                digest, encoded = record
                if digest != case.prompt_hash:
                    raise ValueError(f"{case.question_id}: checkpoint request changed")
                receipt = json.loads(encoded)
            db.commit()  # Preserve even a malformed provider response before validating.
            decision(case, receipt)
            if record is None and (i == 1 or i % 10 == 0):
                print(f"Saved {i}/{len(cases)}", flush=True)


def saved_decisions(cases, directory):
    uri = (directory / "receipts.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        rows = {(ds, q): (h, json.loads(r)) for ds, q, h, r in db.execute("SELECT * FROM receipts")}
    if set(rows) != {(c.dataset, c.question_id) for c in cases}:
        raise ValueError(f"Three-arm scoring requires the full frozen cohort; found {len(rows)} receipts.")
    decisions = []
    for c in cases:
        digest, receipt = rows[c.dataset, c.question_id]
        if digest != c.prompt_hash:
            raise ValueError(f"{c.question_id}: saved request differs from frozen request")
        decisions.append(decision(c, receipt))
    return decisions


def preflight(cases):
    sizes = [len(c.body.encode()) for c in cases]
    largest = cases[sizes.index(max(sizes))]
    return dict(model=MODEL, endpoint=ENDPOINT, frozen_requests_sha256=FROZEN_REQUESTS,
                questions=len(cases), options=len(OPTIONS),
                largest_request_utf8_bytes=max(sizes), largest_question=largest.question_id,
                total_request_utf8_bytes=sum(sizes), truncated_inputs=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "score"))
    parser.add_argument("--output", type=Path, default=HERE / "heldout")
    parser.add_argument("--limit", type=int, help="Stop after this many frozen rows (run only)")
    args = parser.parse_args()
    cases = frozen_cases()
    if args.limit is not None and (args.action != "run" or not 1 <= args.limit <= len(cases)):
        parser.error("--limit requires run and a count between 1 and 120")
    if args.action == "preflight":
        print(json.dumps(preflight(cases), indent=2))
    if args.action == "run":
        collect(cases[:args.limit], args.output)
    if args.action == "score":
        from compare import score
        print(json.dumps(score(cases, saved_decisions(cases, args.output), args.output), indent=2))


if __name__ == "__main__":
    main()
