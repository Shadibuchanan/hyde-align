"""Blind the selectors per question, annotate native MuSiQue steps, then unmask for reporting."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
from math import comb
from pathlib import Path
import re
from statistics import mean
import unicodedata

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
SLICES = {"dev": ("validation", "jev/heldout"), "confirmation": ("confirmation-inputs", "confirmation/results")}
STOP = set("a an the in of from on to for at by and is was what when where who whom which did does do how whose as that with are were be its he she his her it they their had has have into".split())


def rows(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def normalized(s):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", s).casefold()))


def terms(s):
    return set(normalized(s).split()) - STOP


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def packet():
    raw_path = STUDY / "validation/musique_ans_v1.0_dev.jsonl"
    raw = {r["id"]: r for r in rows(raw_path)}
    rank = {(r["cohort"], r["qid"]): r for r in rows(HERE / "selections.jsonl") if r["dataset"] == "musique"}
    blind, key = [], {}
    for cohort, (folder, choice_path) in SLICES.items():
        audit = json.loads((STUDY / folder / "musique-audit.json").read_bytes())
        assert sha256(raw_path.read_bytes()).hexdigest() == audit["sha256_source"]
        choices = {r["question_id"]: r for r in rows(STUDY / choice_path / "decisions.jsonl") if r["dataset"] == "musique"}
        for r in rows(STUDY / folder / "musique.jsonl"):
            q = r["question_id"]
            native = raw[q]
            digest = sha256(("native-hops-audit-v1/" + q).encode()).hexdigest()
            ctx = r["context"]
            ids = [p["paragraph_id"] for p in ctx]
            selection = choices[q]
            expected_display = sorted(ids, key=lambda p: sha256(("panel-v1/musique/" + q + "/" + p).encode()).hexdigest())
            assert expected_display == selection["display_order"]
            display = [ids.index(s) for s in selection["display_order"]]
            J = sorted(ids.index(s) for s in selection["selected_ids"])
            R = rank[cohort, q]["indices"]
            flip = int(digest[-2:], 16) % 2
            arm = ("A", "B")[flip]
            key[q] = arm
            pool = {p["idx"]: p for p in native["paragraphs"]}
            for p in ctx:
                assert (p["title"], p["text"]) == (pool[p["idx"]]["title"], pool[p["idx"]]["paragraph_text"])
            decomposed = native["question_decomposition"]
            assert native["question"] == r["question"] and native["answer"] == decomposed[-1]["answer"]
            assert [s["id"] for s in decomposed] == r["subquestion_ids"]
            gold = {p["idx"] for p in native["paragraphs"] if p["is_supporting"]}
            assert gold == set(r["gold_sets"][0]) == {s["paragraph_support_idx"] for s in decomposed}
            assert len(gold) == len(decomposed) and len(r["gold_sets"]) == 1
            steps = []
            positions = {p["idx"]: i for i, p in enumerate(ctx)}
            for i,s in enumerate(decomposed, 1):
                parents = sorted(set(map(int, re.findall(r"#(\d+)", s["question"]))))
                assert all(0 < a < i for a in parents)
                steps.append(dict(number=i, id=s["id"], depends_on=parents, title=pool[s["paragraph_support_idx"]]["title"],
                                  answer=s["answer"], pos=positions.get(s["paragraph_support_idx"])))
            seen, stack = set(), [len(steps)]
            while stack:
                i = stack.pop()
                if i not in seen:
                    seen.add(i)
                    stack.extend(steps[i-1]["depends_on"])
            assert seen == set(range(1, len(steps) + 1))
            blind.append(dict(case=digest, qid=q, cohort=cohort, question=r["question"], group=r["group"], steps=steps,
                              ctx=[dict(title=p["title"], text=p["text"]) for p in ctx], display=display,
                              A=R if flip else J, B=J if flip else R))
    assert len(blind) == len(key) == 120
    return sorted(blind, key=lambda r:r["case"]), key


def classify(r):
    steps = r["steps"]
    ctx = r["ctx"]
    n = len(steps)
    q = terms(r["question"])
    title_scores = [jaccard(q, terms(p["title"])) for p in ctx]
    by_title = sorted(range(10), key=lambda i: (-title_scores[i], i))[:5]
    gold = {s["pos"] for s in steps}
    in_pool = None not in gold
    A, B = set(r["A"]), set(r["B"])
    exclusive = {a: [s["number"] for s in steps if s["pos"] in a_set - other]
                 for a, a_set, other in (("A", A, B), ("B", B, A))}
    complete = {a: gold <= s for a,s in (("A",A),("B",B))}
    winner = next((a for a in ("A","B") if complete[a] and not complete["B" if a == "A" else "A"]), None)
    texts = [set(normalized(p["text"]).split()) for p in ctx]
    same_body, similar_body, same_title = [], [], []
    for i,j in combinations(range(10),2):
        if normalized(ctx[i]["text"]) == normalized(ctx[j]["text"]):
            same_body.append([i,j])
        if jaccard(texts[i], texts[j]) >= .90:
            similar_body.append([i,j])
        if normalized(ctx[i]["title"]) == normalized(ctx[j]["title"]):
            same_title.append([i,j])
    required = len(gold - (A & B))
    half = len(A-B)
    chance = comb(2*half-required,half-required)/comb(2*half,half) if gold <= A|B and required <= half else 0
    rescued, overlaps = [], []
    if winner:
        loser = "B" if winner == "A" else "A"
        dropped = set(r[loser]) - set(r[winner])
        for i in exclusive[winner]:
            pos = steps[i-1]["pos"]
            span = " " + normalized(steps[i-1]["answer"]) + " "
            title = " " + normalized(ctx[pos]["title"]) + " "
            loser_text = [" " + normalized(ctx[j]["title"]+" "+ctx[j]["text"]) + " " for j in r[loser]]
            rescued.append(dict(step=i, role="terminal" if i == n else "bridge", title=ctx[pos]["title"],
                                title_overlap=title_scores[pos], title_hit=bool(q & terms(ctx[pos]["title"])),
                                same_title_loser=any(normalized(ctx[pos]["title"]) == normalized(ctx[j]["title"]) for j in r[loser]),
                                step_answer_in_loser=any(span in t for t in loser_text),
                                rescue_title_in_loser=any(title in t for t in loser_text),
                                display=r["display"].index(pos)+1, retrieval=pos+1))
            overlaps.extend((title_scores[pos] > title_scores[j]) - (title_scores[pos] < title_scores[j]) for j in dropped)
    return dict(case=r["case"], cohort=r["cohort"], qid=r["qid"], group=r["group"], hops=n, in_pool=in_pool,
                changed=A!=B, complete=complete, exclusive_steps=exclusive, winner=winner, rescued=rescued,
                lexical_comparisons=overlaps, title_only=gold<=set(by_title), display_first=gold<=set(r["display"][:5]),
                retrieval_first=gold<=set(range(5)), exact_duplicate_pairs=same_body, near_duplicate_pairs=similar_body,
                same_title_pairs=same_title, exchange_chance=chance, gold_in_display=sorted(r["display"].index(i)+1 for i in gold if i is not None),
                uniform_chance=comb(10-n,5-n)/comb(10,5) if in_pool else 0)


def counts(seq):
    return dict(sorted(Counter(seq).items()))


def main():
    blind,key = packet()
    classified = [classify(r) for r in blind]
    blind_by = {r["qid"]:r for r in blind}
    for r in classified:
        j = key[r["qid"]]
        other = "A" if j == "B" else "B"
        r["J"], r["R"] = r["complete"][j], r["complete"][other]
        r["J_steps"], r["R_steps"] = r["exclusive_steps"][j], r["exclusive_steps"][other]
    archive = {(r["cohort"],r["qid"]): r for r in rows(HERE / "per_question.jsonl") if r["dataset"]=="musique"}
    for r in classified:
        archived = archive[r["cohort"],r["qid"]]
        assert [r["J"],r["R"]] == [archived[a]["complete"] for a in ("jev","reranker")]
    discord = [r for r in classified if r["winner"]]
    all_masks = [set(c) for c in combinations(range(1,11),5)]
    mask_counts = [sum(r["in_pool"] and set(r["gold_in_display"])<=m for r in classified) for m in all_masks]
    summary = {"all":{}, "exclusive":{}, "display_fixed_mask_max":max(mask_counts)}
    for label, subset in (("all",classified),("exclusive",discord)):
        rescued = [s for r in subset for s in r["rescued"]]
        summary[label] = dict(n=len(subset), changed_sets=sum(r["changed"] for r in subset),
                pools_complete=sum(r["in_pool"] for r in subset),
                J_complete=sum(r["J"] for r in subset), R_complete=sum(r["R"] for r in subset),
                both_complete=sum(r["J"] and r["R"] for r in subset),
                J_only=sum(r["J"] and not r["R"] for r in subset), R_only=sum(r["R"] and not r["J"] for r in subset),
                neither_complete=sum(not r["J"] and not r["R"] for r in subset),
                same_set_by_arm=counts(r["changed"] for r in subset),
                title_only=sum(r["title_only"] for r in subset), display_first=sum(r["display_first"] for r in subset),
                retrieval_first=sum(r["retrieval_first"] for r in subset), uniform_expected=sum(r["uniform_chance"] for r in subset),
                exchange_expected=sum(r["exchange_chance"] for r in subset),
                dup_cases=sum(bool(r["exact_duplicate_pairs"]) for r in subset),
                near_dup_cases=sum(bool(r["near_duplicate_pairs"]) for r in subset),
                same_title_cases=sum(bool(r["same_title_pairs"]) for r in subset),
                rescued_steps=len(rescued), rescued_roles=counts(s["role"] for s in rescued),
                rescued_title_word_hit=sum(s["title_hit"] for s in rescued),
                rescued_title_already_in_loser=sum(s["same_title_loser"] for s in rescued),
                rescued_title_mentioned_in_loser=sum(s["rescue_title_in_loser"] for s in rescued),
                missed_answer_literal_in_loser=sum(s["step_answer_in_loser"] for s in rescued),
                near_dup_involves_rescued=sum(any(s["retrieval"]-1 in pair for pair in r["near_duplicate_pairs"]
                                                 for s in r["rescued"]) for r in subset),
                title_comparison=counts(x for r in subset for x in r["lexical_comparisons"]),
                rescued_display=counts(s["display"] for s in rescued), rescued_retrieval=counts(s["retrieval"] for s in rescued),
                J_unique_steps=counts("terminal" if i==r["hops"] else "bridge" for r in subset for i in r["J_steps"]),
                R_unique_steps=counts("terminal" if i==r["hops"] else "bridge" for r in subset for i in r["R_steps"]))
    summary["terminal_expected_if_steps_exchangeable"] = sum(len(r["rescued"])/r["hops"] for r in discord)
    summary["exclusive_hops"] = {}
    for cohort,n in product(SLICES,(2,3,4)):
        subset=[r for r in discord if r["cohort"]==cohort and r["hops"]==n]
        summary["exclusive_hops"][f"{cohort}/{n}"] = dict(n=len(subset),
                bridge_only=sum(all(s["role"]=="bridge" for s in r["rescued"]) for r in subset),
                terminal_only=sum(all(s["role"]=="terminal" for s in r["rescued"]) for r in subset),
                both=sum(len({s["role"] for s in r["rescued"]})==2 for r in subset),
                missing_step_counts=counts(len(r["rescued"]) for r in subset))
    # Reassign each actual selection's displayed positions to another question in the same slice and hop stratum.
    rng = np.random.default_rng(78923)
    null = np.zeros(20000, dtype=int)
    for cohort,n in product(SLICES,(2,3,4)):
        subset=[r for r in classified if r["cohort"]==cohort and r["hops"]==n]
        selected=[{blind_by[r["qid"]]["display"].index(i)+1 for i in blind_by[r["qid"]][key[r["qid"]]]} for r in subset]
        matrix=np.asarray([[r["in_pool"] and set(r["gold_in_display"])<=s for s in selected] for r in subset])
        assert matrix.trace()==sum(r["J"] for r in subset)
        permutation=rng.permuted(np.tile(np.arange(len(subset)),(len(null),1)),axis=1)
        null+=matrix[np.arange(len(subset)),permutation].sum(axis=1)
    summary["display_permuted"] = dict(seed=78923, draws=len(null), mean=float(null.mean()),
                                      quantiles=np.quantile(null,[.025,.975]).tolist(), maximum=int(null.max()))
    rescues=[(r["qid"],s) for r in discord for s in r["rescued"]]
    support_ids=[blind_by[q]["steps"][s["step"]-1]["id"] for q,s in rescues]
    rescue_bodies=[normalized(blind_by[q]["ctx"][s["retrieval"]-1]["text"]) for q,s in rescues]
    summary["repeated_rescues"]=dict(unique_subquestion_ids=len(set(support_ids)),unique_bodies=len(set(rescue_bodies)),
                                     max_reuses=max(Counter(rescue_bodies).values()))
    for role in ("bridge","terminal"):
        eligible = [r for r in discord if len(r["rescued"])==1 and r["rescued"][0]["role"]==role]
        example = min(eligible, key=lambda r:(r["hops"],r["case"]))
        p=blind_by[example["qid"]]
        summary.setdefault("examples",{})[role]=dict(qid=p["qid"], cohort=p["cohort"],question=p["question"],steps=p["steps"],rescued=example["rescued"])
    (HERE/"audit_cases.jsonl").write_bytes("".join(json.dumps(r)+"\n" for r in classified).encode())
    (HERE/"audit_counts.json").write_bytes((json.dumps(summary,indent=2)+"\n").encode())


if __name__ == "__main__":
    main()
