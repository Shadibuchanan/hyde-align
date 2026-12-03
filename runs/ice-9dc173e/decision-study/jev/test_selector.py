"""Offline receipt fixtures exercise the frozen cohort, resume, fallback and scoring."""
import json
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from selector import ENDPOINT, MODEL, OPTIONS, VALIDATION, collect, decision, frozen_cases, live_call, saved_decisions
from compare import score


def fixture(case):
    labels = sorted(case.display_order.index(i) + 1 for i in case.gpt["selected_ids"])
    name = " ".join(map(str, labels))
    return {"request_id": "offline-fixture", "response": {
        "model": MODEL, "usage": {"input_tokens": 100, "output_tokens": 50},
        "answers": {"evidence_set": {"type": "choice", "choice": name, "confidence": 1,
                                     "probabilities": {k: int(k == name) for k in OPTIONS}}}}}


class TestFrozenSelector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = frozen_cases()

    def test_pool_and_fallback(self):
        self.assertEqual(252, len(OPTIONS))
        self.assertEqual(120, len(self.cases))
        for c in self.cases:
            state = json.loads(json.loads(c.body)["state"])
            self.assertEqual({"question", "paragraphs"}, set(state))
            self.assertEqual(list(range(1, 11)), [p["label"] for p in state["paragraphs"]])
            self.assertTrue(all(set(p) == {"label", "title", "text"} for p in state["paragraphs"]))
        case = self.cases[0]
        bad = fixture(case)
        bad["response"]["answers"]["evidence_set"]["choice"] = "1 1 1 1 1"
        fallback = decision(case, bad)
        self.assertTrue(fallback["used_bypass"])
        self.assertEqual(case.first, fallback["selected_ids"])

    def test_http_schema_and_overload_retry(self):
        case = self.cases[0]
        raw = fixture(case)["response"]
        response = BytesIO(json.dumps(raw).encode())
        response.headers = {"x-request-id": "fixture-id"}
        overloaded = HTTPError(ENDPOINT, 529, "overloaded", {"Retry-After": "0"}, None)
        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "fixture-only"}), \
                patch("selector.urlopen", side_effect=[overloaded, response]) as send:
            receipt = live_call(case)
        self.assertEqual(raw, receipt["response"])
        self.assertEqual("fixture-id", receipt["request_id"])
        self.assertEqual(2, send.call_count)
        request = send.call_args.args[0]
        self.assertEqual(ENDPOINT, request.full_url)
        self.assertEqual(case.body.encode(), request.data)
        self.assertEqual("Bearer fixture-only", request.get_header("Authorization"))

    def test_resume_and_archived_scores(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            collect(self.cases[:1], folder, fixture)
            with self.assertRaisesRegex(ValueError, "full frozen cohort"):
                saved_decisions(self.cases, folder)
            calls = []
            def counting_fixture(case):
                calls.append(case.question_id)
                return fixture(case)
            collect(self.cases, folder, counting_fixture)
            self.assertEqual(119, len(calls))
            collect(self.cases, folder, lambda c: self.fail("Reissued a completed request"))
            rows = saved_decisions(self.cases, folder)
            result = score(self.cases, rows, folder)
            self.assertEqual(120, len((folder / "decisions.jsonl").read_text().splitlines()))
            for ds, data in result.items():
                archived = json.loads((VALIDATION / ds / "summary.json").read_bytes())[ds]
                for arm, original in (("first", "first"), ("gpt", "decision"), ("jev", "decision"),
                                      ("top_ten", "ceiling")):
                    for m in ("recall", "complete"):
                        self.assertEqual(archived[original][m], data["arms"][arm][m])
                self.assertEqual(archived["complete_delta_ci"], data["paired"]["gpt_minus_first"]["complete"]["ci95"])
                self.assertEqual([0., 0.], data["paired"]["jev_minus_gpt"]["recall"]["ci95"])
                self.assertAlmostEqual(.000252, data["cost_from_saved_responses"]["jev"]["selector_usd"])


if __name__ == "__main__":
    unittest.main()
