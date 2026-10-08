import json
from pathlib import Path
import unittest

from scripts import audit_sberquad as audit
from scripts.generate_qa import fingerprint
from scripts import evaluate_generator as evaluation
from scripts.prepare_review import build_packet
from tests import needs

AUDIT_PARQUET = audit.ROOT / needs.SBERQUAD


class HoldoutIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = [json.loads(s) for s in evaluation.OUTPUT.read_text(encoding="utf8").splitlines()]

    @needs.sberquad
    def test_sample_is_exact_next_fifty_with_original_annotations(self):
        import pyarrow.parquet as pq
        rows = pq.read_table(AUDIT_PARQUET).to_pylist()
        selected, _ = audit.select_rows(rows, 150)
        self.assertEqual([r["source"] for r in self.records], selected[100:150])
        self.assertEqual(len(self.records), 50)
        self.assertFalse({r["source"]["context"] for r in self.records} & {r["context"] for r in selected[:100]})

    def test_saved_results_are_bound_to_the_original_experiment_identity(self):
        manifest = json.loads(evaluation.MANIFEST.read_text(encoding="utf8"))
        self.assertEqual(manifest["generator"]["input_sha256"], audit.digest(evaluation.INPUT.read_bytes()))
        run_hash = audit.digest(audit.canonical(manifest["generator"]))
        for r in self.records:
            self.assertEqual(r["run_sha256"], run_hash)
            self.assertEqual(r["record_sha256"], audit.digest(audit.canonical({k: v for k, v in r.items() if k != "record_sha256"})))

    def test_every_review_is_bound_to_source_and_candidates_and_is_not_independent(self):
        reviews = json.loads(evaluation.REVIEWS.read_text(encoding="utf8"))["reviews"]
        self.assertEqual(set(reviews), {str(r["source"]["id"]) for r in self.records})
        for r in self.records:
            review = reviews[str(r["source"]["id"])]
            self.assertFalse(review["independent"])
            self.assertEqual(review["source_sha256"], r["source_sha256"])
            self.assertEqual(set(review["candidates"]), {c["context_sha256"] for c in r["candidates"]})
            for c in r["candidates"]:
                a = c["answer"]
                if c["decision"]["status"] == "ALLOW":
                    self.assertEqual(a["status"], "MAPPED")
                    self.assertEqual(c["context"][a["start"]:a["end"]], a["text"])

    def test_review_packet_is_reproducible_masks_judgments_and_includes_all_passes(self):
        packet, assignment = build_packet(self.records)
        self.assertEqual((packet, assignment), build_packet(list(reversed(self.records))))
        expected = {c["context_sha256"] for r in self.records for c in r["candidates"] if c["decision"]["status"] in {"ALLOW", "DEFER"}}
        self.assertTrue(expected <= {p["candidate_sha256"] for p in packet})
        self.assertEqual(len(packet), len(expected) + 4)
        self.assertEqual(len({p["review_id"] for p in packet}), len(packet))
        for p in packet:
            self.assertNotIn("automatic_status", p)
            self.assertNotIn("decision", p)
            self.assertIsNone(p["reviewer"])
            self.assertIsNone(p["meaning_preserved"])


if __name__ == "__main__":
    unittest.main()
