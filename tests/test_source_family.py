"""Family source_group_move (PLAN.md, З9) and punctuation certificates (research/method.md, I6)."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from nir1.generator import Generator
from scripts import audit_sberquad as audit
from scripts.check_qa_export import validate
from scripts.generate_qa import fingerprint

FAMILIES = ("time_group_move", "argument_group_move", "source_group_move")


def setUpModule():
    # the temporary directories of these tests live in .cache/, which a clone does not have
    # (REVIEW.md, finding 13; PLAN_REVIEW_FIXES.md, Задача 17)
    (audit.ROOT / ".cache").mkdir(exist_ok=True)


def diagnostic_cases():
    document = json.loads((audit.ROOT / "data/diagnostic_cases.json").read_text(encoding="utf8"))
    return [c for c in document["cases"] if c["family"] == "source_group_move"]


def export(record, candidate):
    return {"schema": "qa_handoff", "id": "t", "input_index": 0, "source": record["source"],
            "source_sha256": record["source_sha256"], "context": candidate["context"],
            "question": record["source"]["question"], "answers": candidate["answers"],
            "mapped_answers": candidate["mapped_answers"], "character_map": candidate["character_map"],
            "capitalization_changes": candidate["capitalization_changes"],
            "punctuation_changes": candidate["punctuation_changes"],
            "status": "AUTOMATIC_ALLOW_NOT_SEMANTICALLY_VERIFIED"}


class DiagnosticCasesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generator = Generator(families=("source_group_move",))
        cls.results = {}
        for case in diagnostic_cases():
            original = case["states"][0]
            source = {"context": original["text"], "question": case["question"],
                      "answers": {"text": [original["answer"]["text"]], "answer_start": [original["answer"]["start"]]}}
            cls.results[case["id"]] = (case, cls.generator.generate(source))

    def test_nine_cases_match_recorded_expectations(self):
        self.assertEqual(sorted(self.results), [f"D{i}" for i in range(16, 25)])
        for case, record in self.results.values():
            expected = case["generator_expectation"]
            if expected["status"] == "NO_CANDIDATE":
                self.assertEqual(record["decision"]["status"], "NO_CANDIDATE")
                reasons = [b["reason"] for b in record["opportunities"]["source_group_move"]["blocked_groups"]]
                self.assertEqual(reasons, expected["reason_codes"])
                continue
            candidate = record["candidates"][0]
            self.assertEqual(candidate["decision"]["status"], expected["status"], case["id"])
            self.assertEqual(candidate["decision"]["reason_codes"], expected["reason_codes"], case["id"])
            if len(case["states"]) > 1:
                target = case["states"][1]
                self.assertEqual(candidate["context"], target["text"])
                self.assertEqual(candidate["answers"]["answer_start"], [target["answer"]["start"]])
            self.assertEqual(validate(export(record, candidate)), 1)

    def test_three_layouts_and_their_punctuation_edits(self):
        layouts = {cid: record["candidates"][0]["family_check"]["layout"] for cid, (_, record) in self.results.items()
                   if record["candidates"]}
        self.assertEqual(layouts["D16"], "comma_both_sides")
        self.assertEqual(layouts["D17"], "final_without_comma")
        self.assertEqual(layouts["D18"], "comma_before_final")
        edits = {cid: self.results[cid][1]["candidates"][0]["punctuation_changes"] for cid in ["D16", "D17", "D18"]}
        self.assertEqual([e["change"] for e in edits["D16"]], ["deleted"])
        self.assertEqual([e["change"] for e in edits["D17"]], ["inserted"])
        self.assertEqual(edits["D18"], [])

    def test_checker_rejects_unlisted_or_wrong_punctuation_edits(self):
        _, record = self.results["D16"]
        good = export(record, record["candidates"][0])
        self.assertEqual(validate(good), 1)
        unlisted = copy.deepcopy(good)
        unlisted["punctuation_changes"] = []
        with self.assertRaisesRegex(ValueError, "deleted non-join"):
            validate(unlisted)
        wrong_char = copy.deepcopy(good)
        wrong_char["punctuation_changes"][0]["char"] = "."
        with self.assertRaisesRegex(ValueError, "unsupported punctuation"):
            validate(wrong_char)
        _, record = self.results["D17"]
        inserted = export(record, record["candidates"][0])
        self.assertEqual(validate(inserted), 1)
        moved = copy.deepcopy(inserted)
        moved["punctuation_changes"][0]["target_index"] += 1
        with self.assertRaisesRegex(ValueError, "invalid inserted punctuation"):
            validate(moved)


class FamilySelectionTest(unittest.TestCase):
    def test_family_validation_and_manifest_keys(self):
        for bad in [("source_group_move", "source_group_move"), ("unknown_move",), ()]:
            with self.assertRaisesRegex(ValueError, "families"):
                Generator(families=bad)
        path = audit.ROOT / "data/generator_demo.jsonl"
        self.assertNotIn("families", fingerprint(path, []))
        extended = fingerprint(path, [], families=FAMILIES)
        self.assertEqual(extended["families"], list(FAMILIES))
        self.assertIn("nir1/families.py", extended["code_sha256"])
        with self.assertRaisesRegex(ValueError, "families"):
            fingerprint(path, [], families=("unknown_move",))

    def test_default_generator_has_no_source_candidates(self):
        context = "В 2010 году, по данным переписи, в городе проживало 5000 человек."
        source = {"context": context, "question": "Сколько?", "answers": {"text": ["5000 человек"], "answer_start": [context.index("5000")]}}
        default = Generator().generate(source)
        self.assertNotIn("source_group_move", default["opportunities"])
        self.assertTrue(all(c["family"] != "source_group_move" for c in default["candidates"]))
        extended = Generator(families=FAMILIES, positions="clause").generate(source)
        sources = [c for c in extended["candidates"] if c["family"] == "source_group_move"]
        self.assertEqual([c["position"] for c in sources], ["sentence_start"])
        self.assertTrue(all("punctuation_changes" not in c for c in extended["candidates"] if c["family"] != "source_group_move"))


class SourceCliTest(unittest.TestCase):
    def test_cli_exports_checkable_punctuation_and_guards_resume(self):
        with tempfile.TemporaryDirectory(dir=audit.ROOT / ".cache") as name:
            directory = Path(name)
            context = "В 2010 году, по данным переписи, в городе проживало 5000 человек."
            source = {"id": "s1", "context": context, "question": "Сколько человек проживало в городе?",
                      "answers": {"text": ["5000 человек"], "answer_start": [context.index("5000")]}}
            source_path = directory / "input.jsonl"
            source_path.write_text(json.dumps(source, ensure_ascii=False) + "\n", encoding="utf8")
            output = directory / "run.jsonl"

            def run(*args):
                return subprocess.run([sys.executable, str(audit.ROOT / "scripts/generate_qa.py"), str(source_path),
                                       "--output", str(output), *args], capture_output=True, text=True, encoding="utf8")
            first = run("--families", ",".join(FAMILIES))
            self.assertEqual(first.returncode, 0, first.stderr)
            summary = json.loads(output.with_suffix(".summary.json").read_text(encoding="utf8"))
            self.assertEqual(summary["families"], list(FAMILIES))
            self.assertEqual(summary["family_candidate_states"]["source_group_move"], {"ALLOW": 1})
            exports = [json.loads(x) for x in output.with_suffix(".allowed.jsonl").read_text(encoding="utf8").splitlines()]
            source_exports = [e for e in exports if e["family"] == "source_group_move"]
            self.assertEqual(source_exports[0]["punctuation_changes"][0]["change"], "deleted")
            checked = subprocess.run([sys.executable, "-I", "-S", str(audit.ROOT / "scripts/check_qa_export.py"),
                                      str(output.with_suffix(".allowed.jsonl"))], capture_output=True, text=True, encoding="utf8")
            self.assertEqual(checked.returncode, 0, checked.stderr)
            self.assertNotEqual(run("--resume").returncode, 0)
            self.assertEqual(run("--resume", "--families", ",".join(FAMILIES)).returncode, 0)
            bad = subprocess.run([sys.executable, str(audit.ROOT / "scripts/generate_qa.py"), str(source_path),
                                  "--output", str(directory / "bad.jsonl"), "--families", "unknown_move"],
                                 capture_output=True, text=True, encoding="utf8")
            self.assertNotEqual(bad.returncode, 0)
            self.assertFalse((directory / "bad.manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
