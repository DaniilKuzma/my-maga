import copy
import json
import unittest

from scripts import audit_sberquad as audit
from scripts.confirm_parsers import PROTOCOL, collect, load, overall, select_review
from tests import needs

AUDIT_PARQUET = audit.ROOT / needs.SBERQUAD


class ReviewProtocolTests(unittest.TestCase):
    def test_source_uncertainty_is_not_a_transformation_defect(self):
        r = dict.fromkeys(PROTOCOL["rubric"]["fields"], "PLAUSIBLE")
        r["source_status"] = "REVIEW"
        self.assertEqual(overall(r), "REVIEW")
        self.assertEqual(overall(r, ["meaning_status", "answer_status", "grammar_status"]), "PLAUSIBLE")
        r["grammar_status"] = "REJECT"
        self.assertEqual(overall(r), "REJECT")

    def test_control_selection_is_order_independent_distinct_and_excludes_admissions(self):
        pool = {f"s{i}:c{j}": {"record": {"source_sha256": f"s{i}"}, "allowed_by": []}
                for i in range(30) for j in range(2)}
        pool["allowed"] = {"record": {"source_sha256": "admitted"}, "allowed_by": ["natasha"]}
        selected = select_review(pool)
        self.assertEqual(selected, select_review(dict(reversed(list(pool.items())))))
        controls = [k for k, v in selected.items() if v == "control"]
        self.assertEqual(len(controls), 20)
        self.assertEqual(len({pool[k]["record"]["source_sha256"] for k in controls}), 20)
        self.assertEqual(selected["allowed"], "admitted")


class ConfirmationEvidenceTests(unittest.TestCase):
    @needs.sberquad
    def test_fixed_sample_review_coverage_and_unchanged_methods(self):
        import pyarrow.parquet as pq
        directory = audit.ROOT / "outputs/confirmation"
        manifest, records = load(directory)
        selected, _ = audit.select_rows(pq.read_table(AUDIT_PARQUET).to_pylist(), 500)
        self.assertEqual([r["source"] for r in records], selected[300:500])
        earlier = json.loads((audit.ROOT / "outputs/parser_evaluation/manifest.json").read_text(encoding="utf8"))
        self.assertEqual(manifest["identity"]["code_sha256"], earlier["identity"]["code_sha256"])
        self.assertEqual(manifest["identity"]["comparison_code_sha256"], earlier["identity"]["comparison_code_sha256"])
        pool = collect(records)
        wanted = select_review(pool)
        doc = json.loads((directory / "reviews.json").read_text(encoding="utf8"))
        packet = [json.loads(l) for l in (directory / "review_packet.jsonl").read_text(encoding="utf8").splitlines()]
        self.assertEqual({r["review_key"] for r in packet}, set(wanted))
        self.assertEqual(set(doc["reviews"]), set(wanted))
        self.assertFalse(doc["independent"])
        for r in packet:
            self.assertNotIn("automatic_status", r)
            self.assertNotIn("allowed_by", r)
            c = pool[r["review_key"]]["candidate"]
            self.assertEqual(r["transformed_context"], c["context"])
            self.assertEqual(r["transformed_answer"], c["answer"])
            review = doc["reviews"][r["review_key"]]
            self.assertEqual(review["status"], overall(review))
            self.assertTrue(review["note"])
        summary = json.loads((directory / "summary.json").read_text(encoding="utf8"))
        self.assertEqual(summary["reviews_sha256"], audit.digest((directory / "reviews.json").read_bytes()))
        self.assertEqual(summary["review"]["coverage"]["control"], 20)
        self.assertIsNone(summary["review"]["population_recall"])
