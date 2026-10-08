"""Automatic metrics of the main experiment (PLAN.md, З20; protocol §5).

Real-data checks compare hashes and counts only, so a failure never prints texts read first in З21-З22.
"""
from collections import defaultdict
import json
import unittest

import numpy as np

from scripts import main_experiment as experiment
from scripts.audit_sberquad import digest
from tests import needs

ROOT = experiment.ROOT


def record(index, context, candidates, input_status="ELIGIBLE"):
    return {"index": index, "context": context, "input": input_status, "input_reasons": [], "decision": "X",
            "candidates": [{"key": key, "status": status, "family": family, "reasons": [], "text": key}
                           for key, status, family in candidates]}


class SyntheticMetricsTest(unittest.TestCase):
    def setUp(self):
        self.records = [
            record(0, "c1", [("a", "ALLOW", "time_group_move"), ("a", "REJECT", "place_group_move"), ("b", "DEFER", "time_group_move")]),
            record(1, "c1", [("c", "ALLOW", "argument_group_move")]),
            record(2, "c2", [("d", "REJECT", "time_group_move")]),
            record(3, "c3", []),
        ]
        self.contexts = ["c1", "c2", "c3"]
        self.weights = experiment.resamples(self.contexts, count=200)

    def test_derivations_of_one_test_are_merged_with_the_best_status(self):
        tests = experiment.record_tests(self.records[0])
        self.assertEqual({k: (t["status"], t["family"]) for k, t in tests.items()},
                         {"a": ("ALLOW", "time_group_move"), "b": ("DEFER", "time_group_move")})

    def test_method_metrics(self):
        metrics, vectors = experiment.method_metrics(self.records, self.contexts, self.weights)
        self.assertEqual(metrics["candidate_states"], {"ALLOW": 2, "DEFER": 1, "REJECT": 2})
        self.assertEqual(metrics["test_states"], {"ALLOW": 2, "DEFER": 1, "REJECT": 1})
        self.assertEqual((metrics["contexts_with_allow"], metrics["questions_with_allow"]), (1, 2))
        self.assertEqual(metrics["context_coverage"]["value"], round(1 / 3, 4))
        self.assertEqual(metrics["question_coverage"]["value"], 0.5)
        self.assertEqual(metrics["allow_per_context"]["value"], round(2 / 3, 4))
        self.assertEqual(metrics["families"]["place_group_move"]["allowed_tests"], 0)
        self.assertEqual(metrics["families"]["time_group_move"]["allowed_tests"], 1)
        for key in ("context_coverage", "question_coverage", "allow_per_context"):
            low, high = metrics[key]["ci95"]
            self.assertLessEqual(low, metrics[key]["value"])
            self.assertGreaterEqual(high, metrics[key]["value"])

    def test_pairs_and_one_question_per_context(self):
        more = [record(0, "c1", [("a", "ALLOW", "time_group_move")]), record(1, "c1", [("c", "DEFER", "argument_group_move")]),
                record(2, "c2", [("d", "ALLOW", "time_group_move"), ("e", "ALLOW", "place_group_move")]), record(3, "c3", [])]
        a, va = experiment.method_metrics(self.records, self.contexts, self.weights)
        b, vb = experiment.method_metrics(more, self.contexts, self.weights)
        pair = experiment.pair_metrics(self.records, more, va, vb, self.weights)
        self.assertEqual((pair["allowed_by_both"], pair["allowed_only_by_first"], pair["allowed_only_by_second"]), (1, 1, 2))
        self.assertEqual(pair["test_transitions"]["ALLOW->DEFER"], 1)
        self.assertEqual(pair["test_transitions"]["ABSENT->ALLOW"], 1)
        self.assertEqual(pair["context_coverage_difference"]["value"], round(1 / 3, 4))
        same = experiment.pair_metrics(self.records, self.records, va, va, self.weights)
        self.assertEqual(same["allow_per_context_difference"], {"value": 0.0, "ci95": [0.0, 0.0]})
        self.assertEqual([r["index"] for r in experiment.one_question_per_context(self.records)], [0, 2, 3])

    def test_resampling_is_seeded_and_keeps_the_sample_size(self):
        again = experiment.resamples(self.contexts, count=200)
        self.assertTrue(np.array_equal(self.weights, again))
        self.assertTrue((self.weights.sum(axis=1) == 3).all())
        self.assertFalse(np.array_equal(self.weights, experiment.resamples(self.contexts, seed=1, count=200)))


class RealSummaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = experiment.SUMMARY.read_bytes()
        cls.summary = json.loads(cls.saved)
        document = json.loads(experiment.MANIFEST.read_text(encoding="utf8"))
        cls.runs = {(a["corpus"], a["method"]): a for a in document["addenda"] if a.get("kind") == "run"}
        cls.frozen_sha256 = document["frozen_sha256"]

    @needs.main_runs
    def test_summary_is_reproducible(self):
        rebuilt = json.dumps(experiment.build_summary(), ensure_ascii=False, indent=1) + "\n"
        self.assertEqual(digest(rebuilt), digest(self.saved))

    def test_summary_agrees_with_registered_runs(self):
        self.assertEqual(self.summary["frozen_sha256"], self.frozen_sha256)
        self.assertEqual(self.summary["definitions"]["bootstrap"]["bootstrap_resamples"], 10000)
        for corpus, data in self.summary["corpora"].items():
            for method, metrics in data["all_questions"]["methods"].items():
                run = self.runs[(corpus, method)]
                label = f"{corpus} {method}"
                self.assertEqual(metrics["candidate_states"], run["statistics"]["candidate_states"], label)
                self.assertEqual(metrics["contexts_with_allow"], run["statistics"]["contexts_with_allow"], label)
                self.assertEqual(metrics["questions_with_allow"], run["statistics"]["questions_with_allow"], label)
                self.assertEqual(metrics["test_states"]["ALLOW"], run["checker"]["records"], label)
                self.assertEqual(data["runs"][method]["checker_violations"], 0, label)
            pairs = data["all_questions"]["pairs"]
            self.assertEqual(set(pairs), {f"{a}->{b}" for a, b in experiment.PAIRS})
            for name in ("M0->M1", "M1->M2", "M0->M2", "M2->M2+L"):
                self.assertEqual(pairs[name]["allowed_only_by_first"], 0, f"{corpus} {name}")
            self.assertEqual(pairs["M2->M2+S"]["allowed_only_by_second"], 0, corpus)

    def test_one_question_rule_is_minimal_id_for_sberquad(self):
        first, minimal = {}, defaultdict(list)
        for line in (ROOT / "data/sberquad_main.jsonl").read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            key = digest(row["context"])
            first.setdefault(key, int(row["id"]))
            minimal[key].append(int(row["id"]))
        self.assertTrue(all(first[k] == min(ids) for k, ids in minimal.items()))
        subset = self.summary["corpora"]["sberquad"]["one_question_per_context"]["methods"]["M0"]
        self.assertEqual((subset["questions"], subset["contexts"]), (1000, 1000))


if __name__ == "__main__":
    unittest.main()
