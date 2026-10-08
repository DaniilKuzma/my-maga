"""Freeze of the NIR-2 main experiment (PLAN_NIR2.md, Задача 10; research/nir2_protocol.md)."""
import json
from pathlib import Path
import tempfile
import unittest

from nir2 import metrics, models, oracle, suite
from scripts import nir2_protocol as protocol
from scripts.audit_sberquad import canonical, digest
from tests import needs

ROOT = protocol.ROOT


@unittest.skipUnless(protocol.MANIFEST.exists(), "NIR-2 manifest not frozen (python scripts/nir2_protocol.py freeze)")
class FreezeTest(unittest.TestCase):
    def setUp(self):
        self.document = json.loads(protocol.MANIFEST.read_text(encoding="utf8"))
        self.frozen = self.document["frozen"]

    @needs.udpipe
    def test_manifest_is_sealed_and_intact(self):
        self.assertEqual(digest(canonical(self.frozen)), self.document["frozen_sha256"])
        self.assertEqual(self.frozen["protocol_sha256"], digest(protocol.PROTOCOL.read_bytes()))
        self.assertIsInstance(self.document["addenda"], list)
        self.assertEqual(protocol.verify(), [])

    def test_frozen_scope(self):
        code = self.frozen["code_sha256"]
        for path in ("nir2/runner.py", "nir2/suite.py", "nir2/oracle.py", "nir2/metrics.py", "nir2/triage.py",
                     "nir2/models.py", "nir1/ext/attachment.py", "scripts/generate_ext.py", "scripts/generate_qa.py",
                     "nir1/inputs.py", "scripts/check_qa_export.py", "scripts/nir2_run.py", "scripts/nir2_suite.py"):
            self.assertIn(path, code)
        self.assertEqual(set(self.frozen["models"]), set(models.MODELS) | set(models.DIAGNOSTIC))
        self.assertIn("data/sberquad_val_eval.jsonl", self.frozen["data_sha256"])
        self.assertIn("data/xquad_ru.jsonl", self.frozen["data_sha256"])

    def test_settings_are_the_protocol_ones(self):
        settings = self.frozen["settings"]
        self.assertEqual(settings["generator"], suite.CONFIG)
        self.assertEqual(settings["extraction"], models.SETTINGS)
        self.assertEqual(settings["correct_f1"], oracle.CORRECT_F1)
        self.assertEqual(settings["bootstrap"], {"seed": 20260924, "resamples": 10000, "low_data": 20})
        self.assertEqual((metrics.SEED, metrics.RESAMPLES, metrics.LOW_DATA), (20260924, 10000, 20))
        self.assertEqual(settings["protocol"]["review_cap_per_group"], 100)
        self.assertEqual(settings["protocol"]["corpora"], ["sberquad_val_eval", "xquad_ru"])

    def test_admission_in_the_manifest(self):
        m = self.frozen["models"]
        self.assertEqual(sorted(n for n, r in m.items() if r["sberquad_metrics"]),
                         ["mbert_squad1", "mbert_tydiqa", "mdeberta_squad2", "xlmr_large_squad2"])
        self.assertEqual(sorted(n for n, r in m.items() if r["xquad_metrics"]),
                         ["mbert_squad1", "mdeberta_squad2", "xlmr_large_sberquad", "xlmr_large_squad2"])

    def verify_with(self, document):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "manifest.json"
            path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf8")
            return protocol.verify(path)

    @needs.udpipe
    def test_code_changes_need_a_documented_revision(self):
        path = "nir2/metrics.py"
        changed = json.loads(json.dumps(self.document))
        changed["frozen"]["code_sha256"][path] = "0" * 64
        changed["frozen_sha256"] = digest(canonical(changed["frozen"]))
        self.assertIn(f"code changed: {path}", self.verify_with(changed))
        revised = json.loads(json.dumps(changed))
        revised["addenda"].append({"kind": "code_revision", "path": path, "frozen_sha256": "0" * 64,
                                   "revised_sha256": digest((ROOT / path).read_bytes()), "reason": "test"})
        self.assertNotIn(f"code changed: {path}", self.verify_with(revised))

    @needs.udpipe
    def test_sealed_part_cannot_be_edited(self):
        edited = json.loads(json.dumps(self.document))
        edited["frozen"]["settings"]["protocol"]["review_cap_per_group"] = 150
        self.assertIn("frozen part edited after freezing", self.verify_with(edited))


if __name__ == "__main__":
    unittest.main()
