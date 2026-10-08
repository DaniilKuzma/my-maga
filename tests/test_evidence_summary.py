import copy
import json
import unittest

from scripts import audit_sberquad as audit
from scripts.summarize_evidence import build, method_summary
from tests import needs


class EvidenceTests(unittest.TestCase):
    @needs.need(needs.QUALITY_RUN)
    def test_saved_summary_reproduces_without_pooling_generators(self):
        actual = build()
        saved = json.loads((audit.ROOT / "outputs/evidence/summary.json").read_text(encoding="utf8"))
        self.assertEqual(actual, saved)
        self.assertEqual(actual["sample"]["input_checks"]["contexts"], 300)
        self.assertEqual(actual["sample"]["input_checks"]["eligible"], 230)
        self.assertEqual(actual["sample"]["input_checks"]["deferred"], 70)
        self.assertIsNone(actual["pooled_generator_precision"])
        self.assertFalse(actual["independent_semantic_validation"])

    def test_denominator_counts_contexts_not_candidates_and_keeps_source_review(self):
        r = {"source_sha256": "source"}
        c = {"context_sha256": "text", "context": "Кот.",
             "answer": {"status": "MAPPED", "start": 0, "end": 3, "text": "Кот"}}
        reviews = {("source", "text"): {"status": "REVIEW", "transformation_status": "PLAUSIBLE"}}
        result = method_summary([(r, c, "ALLOW")], reviews, 50)
        self.assertEqual(result["source_denominator"], 50)
        self.assertEqual(result["contexts_with_plausible_allowed_text"], 0)
        self.assertEqual(result["accepted_recorded_judgments"], {"REVIEW": 1})
        self.assertEqual(result["accepted_transformation_judgments"], {"PLAUSIBLE": 1})
        with self.assertRaises(ValueError):
            method_summary([(r, c, "ALLOW"), (r, c, "ALLOW")], reviews, 50)
        broken = copy.deepcopy(c)
        broken["answer"]["start"] = 1
        with self.assertRaises(ValueError):
            method_summary([(r, broken, "ALLOW")], reviews, 50)
        with self.assertRaises(KeyError):
            method_summary([(r, c, "ALLOW")], {}, 50)
