"""The main experiment is frozen before its data exist (PLAN.md, З16; research/main_experiment_protocol.md)."""
import json
import unittest

from scripts import audit_sberquad as audit
from scripts import main_experiment as experiment
from scripts import review_selection as selection
from scripts.audit_sberquad import canonical, digest
from tests import needs

ROOT = audit.ROOT
AUDIT_SHA256 = ROOT / needs.SBERQUAD_SHA256


class FreezeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = json.loads(experiment.MANIFEST.read_text(encoding="utf8"))
        cls.frozen = cls.document["frozen"]

    # verify hashes the UDPipe model of .cache/udpipe (main_experiment.py::environment), which a clone does not have
    @needs.udpipe
    def test_code_environment_models_and_protocol_are_unchanged(self):
        self.assertEqual(experiment.verify(), [])

    def test_frozen_part_is_sealed(self):
        self.assertEqual(digest(canonical(self.frozen)), self.document["frozen_sha256"])
        self.assertIsInstance(self.document["addenda"], list)

    def test_methods_data_and_review_plan_are_the_protocol_ones(self):
        self.assertEqual(list(self.frozen["methods"]), list(selection.METHODS))
        for method, spec in self.frozen["methods"].items():
            self.assertEqual(spec["arguments"], experiment.METHODS[method])
        self.assertEqual(self.frozen["data"]["sberquad"]["ranks"], [501, 1500])
        self.assertEqual(self.frozen["data"]["xquad"]["revision"], "51adfef1c1287aab1d2d91b5bead9bcfb9c68583")
        review = self.frozen["review"]
        self.assertEqual((review["seed"], review["main_size"], review["stratum_caps"], review["control_sizes"]),
                         (selection.SEED, selection.MAIN_SIZE, selection.STRATUM_CAPS, selection.CONTROL_SIZES))
        self.assertFalse(review["independent"])
        self.assertIn("scripts/review_selection.py", self.frozen["code_sha256"])

    @needs.sberquad
    def test_the_frozen_corpus_is_the_cached_download(self):
        self.assertEqual(self.frozen["data"]["sberquad"]["sha256"], AUDIT_SHA256.read_text().strip())

    def test_protocol_states_the_frozen_settings(self):
        text = experiment.PROTOCOL.read_text(encoding="utf8")
        for value in [*selection.METHODS, selection.SEED, audit.REVISION, self.frozen["data"]["xquad"]["revision"],
                      "501–1500", "10 000", "20260924", "−0,10"]:
            self.assertIn(value, text)
        development = self.frozen["development_reference"]["methods"]
        for method, stats in development.items():
            states = stats["candidate_states"]
            self.assertIn(f"| {method} | {states['ALLOW']} / {states['DEFER']} / {states['REJECT']} | "
                          f"{stats['contexts_with_allow']} ", text)

    def test_canary_input_is_the_frozen_one(self):
        canary = self.frozen["canary"]
        self.assertEqual(digest((ROOT / canary["input"]).read_bytes()), canary["input_sha256"])
        self.assertEqual(set(canary["decision_digest"]), set(selection.METHODS))

    def test_main_data_were_prepared_after_the_freeze(self):
        # Main inputs, if present, must be registered in an addendum written after the freeze.
        registered = {a.get("path") for a in self.document["addenda"] if a.get("kind") == "data"}
        for spec in self.frozen["data"].values():
            if "output" in spec and (ROOT / spec["output"]).exists():
                self.assertIn(spec["output"], registered)


if __name__ == "__main__":
    unittest.main()
