import json
import unittest

from scripts import audit_sberquad as audit
from scripts import validate_admissibility as validation
from tests import needs

AUDIT_PARQUET = audit.ROOT / needs.SBERQUAD


@unittest.skipUnless((audit.ROOT / "data/sberquad_validation.jsonl").exists(), "Run validation first")
class FrozenCorpusIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = [json.loads(x) for x in (audit.ROOT / "data/sberquad_validation.jsonl").read_text(encoding="utf8").splitlines()]
        cls.lock = json.loads(validation.LOCK.read_text(encoding="utf8"))

    def test_frozen_code_protocol_and_original_pilot_unchanged(self):
        # a file under a documented post-freeze patch of the NIR-1 core (PLAN_NIR4.md Задача 8: scripts/audit_sberquad.py)
        # counts by the frozen hash the patch names
        from scripts.main_experiment import MANIFEST, documented_patches
        patches = documented_patches(json.loads(MANIFEST.read_text(encoding="utf8")))
        files = {name: patches[name]["frozen_sha256"] if name in patches and patches[name]["patched_sha256"] == value
                 else value for name, value in validation.frozen_files().items()}
        self.assertEqual(self.lock["files"], files)
        self.assertEqual(self.lock["pilot_sha256"], audit.digest((audit.ROOT / "data/sberquad_pilot.jsonl").read_bytes()))

    @needs.sberquad
    def test_next_fifty_exact_records_no_context_overlap(self):
        import pyarrow.parquet as pq
        rows = pq.read_table(AUDIT_PARQUET).to_pylist()
        first100, _ = audit.select_rows(rows, 100)
        self.assertEqual([r["source"] for r in self.records], first100[50:100])
        self.assertEqual([r["rank"] for r in self.records], list(range(51, 101)))
        self.assertFalse({r["source"]["context"] for r in self.records} & {r["context"] for r in first100[:50]})

    def test_reviews_complete_and_bound_to_exact_texts(self):
        reviews_hash = audit.digest((audit.ROOT / "research/admissibility_reviews.json").read_bytes())
        for r in self.records:
            self.assertEqual(r["experiment"]["reviews_sha256"], reviews_hash)
            self.assertEqual(r["source_sha256"], audit.digest(audit.canonical(r["source"])))
            self.assertEqual(r["analytical_review"]["source_sha256"], r["source_sha256"])
            self.assertFalse(r["analytical_review"]["independent"])
            for c in r["candidates"]:
                self.assertIn(c["analytical_review"]["status"], {"PLAUSIBLE", "REVIEW", "REJECT"})
                self.assertEqual(c["analytical_review"]["context_sha256"], audit.digest(c["context"]))

    def test_full_and_local_checks_cannot_override_ordinary_refusal(self):
        for r in self.records:
            for c in r["candidates"]:
                d = c["comparison"]
                if d["O"]["status"] != "ELIGIBLE":
                    self.assertNotEqual(d["S"]["status"], "ELIGIBLE")
                    self.assertNotEqual(d["F"]["status"], "ELIGIBLE")
                if d["F"]["status"] == "ELIGIBLE":
                    self.assertEqual(d["S"]["status"], "ELIGIBLE")

    def test_operation_and_answer_reconstructed_without_search(self):
        for r in self.records:
            for c in r["candidates"]:
                sent = r["parse"]["sentences"][r["input_check"]["sentence_index"]]
                tokens = [t for t in r["parse"]["tokens"] if t["id"] in sent["token_ids"]]
                g = c["group"]
                text, mapping, _ = audit.move_with_map(r["source"]["context"], g["start"], g["end"], c["destination_original_offset"], sent["start"], tokens)
                self.assertEqual(text, c["context"])
                a = r["source"]["answers"]
                self.assertEqual(c["answer"], audit.transfer_answer(text, mapping, a["answer_start"][0], a["text"][0]))

    def test_summary_does_not_count_uncertain_candidates_as_correct(self):
        summary = validation.metrics(self.records)
        for m in summary.values():
            self.assertEqual(m["accepted"], m["plausible"] + m["rejected_by_review"] + m["uncertain"] + m["unconfirmed_source"])
            self.assertLessEqual(m["plausible_contexts"], m["plausible"])


if __name__ == "__main__":
    unittest.main()
