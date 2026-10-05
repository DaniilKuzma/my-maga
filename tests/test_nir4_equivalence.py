"""Equivalence of the pipeline with NIR-2 and NIR-3 (PLAN_NIR4.md, Задача 6; scripts/nir4_equivalence.py).

The comparison helpers; the stored result outputs/nir4/equivalence.json: everything equal, the run made in the settings
of the S2 configuration of NIR-2 and of the main combination of the NIR-3 protocol, every difference outside the
records explained (documented code revisions, paths), the stage hashes those of the committed stage manifests, no
model loaded (every answer from the caches of NIR-2 and NIR-3).
"""
import json
import unittest

from nir2 import suite
from scripts import nir3_protocol, nir4_equivalence as equivalence

RESULT = equivalence.ROOT / "outputs/nir4/equivalence.json"


class HelpersTest(unittest.TestCase):
    def test_differing_fields(self):
        self.assertEqual(equivalence.differing_fields({"a": 1, "b": {"c": 2, "d": 3}}, {"a": 1, "b": {"c": 2, "d": 4}}),
                         ["b.d"])
        self.assertEqual(equivalence.differing_fields({"a": 1}, {"a": 1, "e": 0}), ["e"])
        self.assertEqual(equivalence.differing_fields([1], [1]), [])

    def test_same_records(self):
        ours = [{"id": 1, "x": 1, "path": "a"}, {"id": 2, "x": 2, "path": "a"}, {"id": 3, "x": 3, "path": "a"}]
        theirs = [{"id": 1, "x": 1, "path": "b"}, {"id": 2, "x": 5, "path": "b"}, {"id": 4, "x": 4, "path": "b"}]
        result = equivalence.same_records(ours, theirs, lambda r: r["id"], ignore=("path",))
        self.assertEqual({k: result[k] for k in ("matched", "only_ours", "only_theirs", "differing", "fields", "equal")},
                         {"matched": 2, "only_ours": 1, "only_theirs": 1, "differing": 1, "fields": {"x": 1},
                          "equal": False})
        self.assertTrue(equivalence.same_records(ours[:1], theirs[:1], lambda r: r["id"], ignore=("path",))["equal"])


@unittest.skipUnless(RESULT.exists(), "outputs/nir4/equivalence.json is not written yet")
class ResultTest(unittest.TestCase):
    def setUp(self):
        self.document = json.loads(RESULT.read_text(encoding="utf8"))

    def test_everything_equal(self):
        d = self.document
        self.assertEqual((d["equal"], d["mismatches"]), (True, []))
        self.assertTrue(d["nir2"]["predictions_bytes_equal"] and d["nir2"]["generator_export_bytes_equal"])
        self.assertTrue(d["nir2"]["test_ids_in_order_equal"])
        self.assertTrue(all(e["group_equal"] for e in d["nir2"]["violation_rates"].values()))
        self.assertTrue(d["nir3"]["searches"]["lines_equal_in_order"])
        self.assertEqual(d["nir3"]["states"]["found_in_nir3"], d["nir3"]["states"]["ours"])
        self.assertEqual(d["nir3"]["minimal_states"]["found_in_nir3"], d["nir3"]["minimal_states"]["ours"])
        self.assertTrue(d["nir3"]["min"]["equal"] and d["nir3"]["qmin"]["equal"])
        self.assertTrue(all(e.get("documented", True) for e in d["explained_differences"]))
        self.assertEqual((d["nir2"]["model_calls"], d["nir3"]["model_calls"]), (0, {"search": 0, "minimize": 0}))

    def test_settings_of_nir2_and_of_the_nir3_protocol(self):
        s, protocol = self.document["settings"], nir3_protocol.PROTOCOL_SETTINGS
        self.assertEqual(f"{s['chain_mode']}|{s['profile']}", protocol["main_combo"])
        self.assertEqual((s["depth"], s["depth_cap"], s["budgets"], s["k_int"]),
                         (protocol["depth"], protocol["depth_cap_states"], protocol["budgets"], protocol["k_int"]))
        from nir4 import pipeline
        self.assertEqual(pipeline.strategy_params(s, "S1"), protocol["strategies"]["S1"])
        generator = {k: v for k, v in s["generator"].items() if k in suite.CONFIG}
        self.assertEqual({**generator, "families": sorted(generator["families"])}, suite.CONFIG)
        self.assertEqual((s["reader"], s["model"], s["corpus"]), ("nir2", "mbert_squad1", "sberquad_val_eval"))

    def test_stage_hashes_are_those_of_the_manifests(self):
        run = equivalence.ROOT / self.document["run"]
        for name, stage in self.document["stages"].items():
            manifest = json.loads((run / name / "stage.json").read_text(encoding="utf8"))
            self.assertEqual((manifest["status"], manifest["outputs"]), ("complete", stage["outputs"]), name)


if __name__ == "__main__":
    unittest.main()
