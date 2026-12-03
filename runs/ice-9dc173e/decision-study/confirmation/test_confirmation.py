"""Replay only the old development cohort to test both policies and Gemma scoring."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from policy import DATASETS, STUDY, TRAIN, ac, gpt, jev, policy_config, request, selection
from answers import generate, prompts, score


class ConfirmationReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validation = STUDY / "validation"
        cls.rows = {(ds, r["question_id"]): r for ds in DATASETS
                    for r in ac.read(cls.validation / (ds + ".jsonl"))}
        cls.gpt_choices = [r for ds in DATASETS for r in ac.read(cls.validation / ds / "decisions.jsonl")]

    def test_request_parity_and_selector_resume(self):
        old_jev = {(c.dataset, c.question_id): c for c in jev.frozen_cases()}
        for d in self.gpt_choices:
            k = d["dataset"], d["question_id"]
            case = request(k[0], self.rows[k], "gpt")
            self.assertEqual((case.prompt_hash, case.display_order), (d["prompt_hash"], d["display_order"]))
            self.assertEqual(request(k[0], self.rows[k], "jev").body, old_jev[k].body)
        with TemporaryDirectory() as tmp:
            d = self.gpt_choices[0]
            k = d["dataset"], d["question_id"]
            case = request(k[0], self.rows[k], "gpt")
            self.assertEqual(selection([case], "gpt", Path(tmp), lambda *_: d)[k], d)
            self.assertEqual(selection([case], "gpt", Path(tmp), lambda *_: self.fail("duplicate request"))[k], d)

    def test_reader_replays_answer_archive(self):
        policy = policy_config("gpt")
        folder = STUDY / "dev-reader/7431973"
        archived = ac.read(folder / "responses.jsonl")
        tasks = prompts(self.rows, self.gpt_choices, policy["reader_configs"])
        self.assertEqual(set(tasks), {TRAIN["request_key"](r) for r in archived})
        for r in archived:
            r["arms"] = ["selected_five" if a == "panel_five" else a for a in r["arms"]]
        summary, per_question = score(self.rows, self.gpt_choices, tasks, archived, policy, {})
        old_summary = json.loads((folder / "summary.json").read_bytes())
        self.assertEqual(228, summary["unique_reader_prompts"])
        self.assertEqual(240, summary["arm_outcomes"])
        self.assertEqual(120, len(per_question))
        for ds in DATASETS:
            new, old = summary["datasets"][ds], old_summary["datasets"][ds]
            for a, b in (("first_five","first_five"), ("selected_five","panel_five")):
                for m in ("f1","exact_match","insufficient","prompt_tokens","completion_tokens"):
                    self.assertEqual(new["arms"][a][m], old["arms"][b][m])
                self.assertEqual(new["arms"][a]["complete"], old["arms"][b]["complete_evidence"])
            for observed, expected in zip(new["selected_minus_first"]["f1"]["ci95"],
                                          old["panel_minus_first"]["f1"]["ci95"]):
                self.assertAlmostEqual(observed, expected, places=12)
        key = next(iter(tasks))
        saved = next(r for r in archived if TRAIN["request_key"](r) == key)
        with TemporaryDirectory() as tmp, patch.object(ac, "api", side_effect=lambda url: (
                {"version": "0.10.1.1"} if url.endswith("version") else {"data":[{"id":"google/gemma-3-4b-it"}]})):
            with patch.dict(TRAIN, generate=lambda *_: saved):
                generate({key: tasks[key]}, policy["reader_configs"], {}, Path(tmp), "http://127.0.0.1:1")
            with patch.dict(TRAIN, generate=lambda *_: self.fail("duplicate reader call")):
                generate({key: tasks[key]}, policy["reader_configs"], {}, Path(tmp), "http://127.0.0.1:1")


if __name__ == "__main__":
    unittest.main()
