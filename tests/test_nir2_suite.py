"""NIR-2 test suites (PLAN_NIR2.md, Задача 5; research/NIR2.md §5, §6.1).

Real input: outputs/generator/extended_demo.* (all five families, --candidates all --positions clause = S2).
Synthetic logs are made from it: broken export/log joins, merged derivations, failing certificates.
"""
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from nir2 import suite
from scripts.audit_sberquad import canonical, digest
from scripts.review_selection import test_key as nir1_test_key

ROOT = suite.ROOT
DEMO = ROOT / "outputs/generator/extended_demo"


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf8").splitlines() if l.strip()]


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


class DemoSuiteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tests, cls.summary = suite.build(DEMO.with_suffix(".jsonl"), "smoke_train_1_100")
        cls.log = read_jsonl(DEMO.with_suffix(".jsonl"))
        cls.export = {r["id"]: r for r in read_jsonl(DEMO.with_suffix(".allowed.jsonl"))}

    def test_counts_and_layers(self):
        s = self.summary
        self.assertEqual((s["suite"], s["records"], s["candidates"], s["joined_export_log"], s["tests"]),
                         ("S2", 36, 105, 31, 105))
        self.assertEqual(s["build_errors"], [])
        self.assertEqual({k: v["tests"] for k, v in s["layers"].items()}, {"ALLOW": 31, "DEFER": 22, "B": 105})
        self.assertEqual(s["layers"]["B"]["by_status"], {"ALLOW": 31, "DEFER": 22, "REJECT": 52})
        self.assertEqual(s["export"]["checker"]["records"], 31)

    def test_records_follow_the_contract(self):
        fields = {"schema", "test_id", "test_key", "corpus", "source", "source_sha256", "context_cluster", "question",
                  "new_context", "new_context_sha256", "mapped_answers", "status", "reason_codes", "layers", "primary",
                  "certificate", "derivations", "input_index", "generator"}
        for test in self.tests:
            self.assertEqual(set(test), fields)
            self.assertEqual(test["question"], test["source"]["question"])
            self.assertEqual(test["new_context_sha256"], digest(test["new_context"]))
            self.assertEqual(test["context_cluster"], digest(test["source"]["context"]))
            for answer in test["mapped_answers"]:
                self.assertEqual(test["new_context"][answer["start"]:answer["end"]], answer["text"])
            self.assertIn("B", test["layers"])
            self.assertEqual("ALLOW" in test["layers"], test["status"] == "ALLOW")
            self.assertEqual("DEFER" in test["layers"], test["status"] == "DEFER")
            self.assertEqual(test["test_id"], digest(canonical([test["corpus"], test["source_sha256"], test["new_context"],
                                                               [a["start"] for a in test["mapped_answers"]]])))
            self.assertTrue(all(d["certificate_check"] == "passed" for d in test["derivations"]))

    def test_allow_tests_carry_the_export_certificate_and_the_nir1_key(self):
        records = {r["input_index"]: r for r in self.log}
        for test in (t for t in self.tests if t["status"] == "ALLOW"):
            export = self.export[test["primary"]["candidate_id"]]
            self.assertEqual(test["certificate"], {k: export[k] for k in suite.CERTIFICATE_FIELDS if k in export})
            self.assertEqual(test["new_context"], export["context"])
            candidate = next(c for c in records[test["input_index"]]["candidates"]
                             if suite.export_id(records[test["input_index"]], c) == export["id"])
            self.assertEqual(test["test_key"], nir1_test_key(records[test["input_index"]], candidate))
            self.assertEqual(test["primary"]["position"], candidate["position"])

    def test_export_id_equals_the_generator(self):
        from scripts.generate_qa import export_id
        for record in self.log:
            for candidate in record.get("candidates") or []:
                self.assertEqual(suite.export_id(record, candidate), export_id(record, candidate))

    def test_build_is_deterministic(self):
        again, summary = suite.build(DEMO.with_suffix(".jsonl"), "smoke_train_1_100")
        self.assertEqual([canonical(t) for t in again], [canonical(t) for t in self.tests])
        self.assertEqual(canonical(summary), canonical(self.summary))


class ConfigurationTest(unittest.TestCase):
    def test_names(self):
        manifest = json.loads(DEMO.with_suffix(".manifest.json").read_text(encoding="utf8"))
        self.assertEqual(suite.suite_name(manifest), "S2")
        self.assertEqual(suite.suite_name({**manifest, "attachment_guards": "tree"}), "S3")
        self.assertIsNone(suite.suite_name({**manifest, "casing": "lexicon"}))
        self.assertIsNone(suite.suite_name({**manifest, "parser_check": "subtree"}))
        self.assertIsNone(suite.suite_name({**manifest, "locality": "boundary"}))
        self.assertIsNone(suite.suite_name({**manifest, "families": manifest["families"][:2]}))


class SyntheticTest(unittest.TestCase):
    """Copies of the demo run with one change each."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name) / "run.jsonl"
        self.log = read_jsonl(DEMO.with_suffix(".jsonl"))
        self.export = read_jsonl(DEMO.with_suffix(".allowed.jsonl"))
        shutil.copy(DEMO.with_suffix(".manifest.json"), self.run.with_suffix(".manifest.json"))

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, log=None, export=None, **kwargs):
        write_jsonl(self.run, self.log if log is None else log)
        write_jsonl(self.run.with_suffix(".allowed.jsonl"), self.export if export is None else export)
        return suite.build(self.run, "smoke_train_1_100", **kwargs)

    def first(self, status):
        for record in self.log:
            for candidate in record.get("candidates") or []:
                if candidate["decision"]["status"] == status:
                    return record, candidate

    def test_missing_export_line_stops(self):
        with self.assertRaisesRegex(suite.SuiteError, "no export line"):
            self.build(export=self.export[1:])

    def test_export_line_without_log_candidate_stops(self):
        extra = copy.deepcopy(self.export[0])
        extra["id"] = "999:" + extra["id"].split(":", 1)[1]
        with self.assertRaisesRegex(suite.SuiteError, "no ALLOW candidate"):
            self.build(export=self.export + [extra])

    def test_duplicate_export_line_stops(self):
        with self.assertRaisesRegex(suite.SuiteError, "duplicate export ID|duplicate export id"):
            self.build(export=self.export + [self.export[0]])

    def test_log_and_export_must_agree(self):
        export = copy.deepcopy(self.export)
        export[0]["family"] = "place_group_move" if export[0]["family"] != "place_group_move" else "time_group_move"
        with self.assertRaisesRegex(suite.SuiteError, "family differs"):
            self.build(export=export)

    def test_broken_allow_certificate_stops(self):
        export = copy.deepcopy(self.export)
        export[0]["capitalization_changes"] = export[0]["capitalization_changes"] + [
            {"source_index": 0, "from": "X", "to": "x"}]
        with self.assertRaisesRegex(suite.SuiteError, "check_qa_export"):
            self.build(export=export)

    def test_failing_reject_derivation_drops_the_test_and_is_reported(self):
        record, candidate = self.first("REJECT")
        candidate["capitalization_changes"] = candidate["capitalization_changes"] + [
            {"source_index": 0, "from": "X", "to": "x"}]
        tests, summary = self.build()
        self.assertEqual(summary["tests"], 104)
        self.assertEqual(len(summary["build_errors"]), 1)
        self.assertEqual(summary["build_errors"][0]["candidate_ids"], [suite.export_id(record, candidate)])
        self.assertTrue(summary["build_errors"][0]["errors"][0].startswith("failed: invalid case change"))

    def test_derivations_are_merged_by_the_rules(self):
        record, candidate = self.first("DEFER")
        twin = copy.deepcopy(candidate)
        twin["family"], twin["position"] = "time_group_move", "sentence_start"
        twin["decision"] = {"status": "REJECT", "reason_codes": ["crossed_boundary"], "explanations": []}
        record["candidates"].append(twin)
        tests, summary = self.build()
        self.assertEqual((summary["tests"], summary["derivations"], summary["tests_with_merged_derivations"]),
                         (105, 106, 1))
        merged = next(t for t in tests if len(t["derivations"]) == 2)
        self.assertEqual(merged["status"], "DEFER")  # best status
        self.assertEqual(merged["primary"]["family"], candidate["family"])  # the DEFER derivation is primary
        self.assertEqual(merged["reason_codes"],
                         list(dict.fromkeys(candidate["decision"]["reason_codes"] + ["crossed_boundary"])))
        self.assertEqual(merged["layers"], ["DEFER", "B"])
        overlapping = summary["layers"]["B"]["by_family_any_derivation_overlapping"]
        self.assertGreaterEqual(sum(overlapping.values()), summary["layers"]["B"]["tests"] + 1 if
                                candidate["family"] != "time_group_move" else summary["layers"]["B"]["tests"])

    def test_equal_status_primary_follows_family_then_position_order(self):
        record, candidate = self.first("REJECT")
        twin = copy.deepcopy(candidate)
        twin["family"], twin["position"] = "time_group_move", "clause_swap"
        record["candidates"].append(twin)
        tests, _ = self.build()
        merged = next(t for t in tests if len(t["derivations"]) == 2)
        self.assertEqual(merged["primary"]["family"], "time_group_move")
        self.assertEqual([d["family"] for d in merged["derivations"]][0], "time_group_move")

    def test_unknown_position_stops(self):
        record, candidate = self.first("DEFER")
        candidate["position"] = "somewhere"
        with self.assertRaisesRegex(suite.SuiteError, "unknown position"):
            self.build()

    def test_candidates_without_mapped_answers_are_counted_not_tested(self):
        record, candidate = self.first("REJECT")
        candidate["mapped_answers"][0]["status"] = "UNMAPPABLE"
        _, summary = self.build()
        self.assertEqual((summary["tests"], summary["candidates_without_mapped_answers"]), (104, 1))

    def test_other_configuration_is_refused(self):
        manifest = json.loads(DEMO.with_suffix(".manifest.json").read_text(encoding="utf8"))
        self.run.with_suffix(".manifest.json").write_text(json.dumps({**manifest, "casing": "lexicon"}), encoding="utf8")
        with self.assertRaisesRegex(suite.SuiteError, "configuration"):
            self.build()
        _, summary = self.build(require_config=False)
        self.assertIsNone(summary["suite"])


class CliTest(unittest.TestCase):
    def test_cli_writes_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            command = [sys.executable, str(ROOT / "scripts/nir2_suite.py"), "--run", str(DEMO.with_suffix(".jsonl")),
                       "--corpus", "smoke_train_1_100", "--output", tmp]
            done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            summary = json.loads((Path(tmp) / "suite.json").read_text(encoding="utf8"))
            self.assertEqual(summary["suite_sha256"], digest((Path(tmp) / "suite.jsonl").read_bytes()))
            self.assertEqual(json.loads(done.stdout)["layers"], {"ALLOW": 31, "DEFER": 22, "B": 105})
            again = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
            self.assertNotEqual(again.returncode, 0)
            self.assertIn("suite exists", again.stderr)
            # the suite is the runner's input (Задача 4): every test gets a prediction record
            from nir2 import runner
            from tests.test_nir2_runner import IDENTITY, FakeReader
            manifest = runner.run(Path(tmp) / "suite.jsonl", "suite", Path(tmp) / "run", IDENTITY, FakeReader,
                                  "smoke_train_1_100", cache_dir=Path(tmp) / "cache")
            lines = read_jsonl(Path(tmp) / "run/predictions.jsonl")
            self.assertEqual((manifest["status"], len(lines)), ("complete", 105))
            self.assertEqual(sum("ALLOW" in l["layers"] for l in lines), 31)


if __name__ == "__main__":
    unittest.main()
