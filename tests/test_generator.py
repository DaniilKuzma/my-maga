import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from nir1.generator import Generator, compact_mapping, input_schema_ok
from scripts import audit_sberquad as audit
from scripts.generate_qa import load_checkpoints


def setUpModule():
    # the temporary directories of these tests live in .cache/, which a clone does not have
    # (REVIEW.md, finding 13; PLAN_REVIEW_FIXES.md, Задача 17)
    (audit.ROOT / ".cache").mkdir(exist_ok=True)


class InputAndCheckpointTests(unittest.TestCase):
    def test_invalid_answers_deferred_without_loading_parser(self):
        g = Generator()
        cases = [None, {}, {"context": "Текст", "question": "?", "answers": {"text": ["Текст"], "answer_start": [True]}},
                 {"context": "Текст", "question": "?", "answers": {"text": ["Текст", "Текст"], "answer_start": [0]}}]
        for source in cases:
            self.assertFalse(input_schema_ok(source))
            self.assertEqual(g.generate(source)["decision"]["status"], "DEFER")
        self.assertIsNone(g._parser)

    def test_semantic_deferral_does_not_repair_source(self):
        source = {"context": "Здесь монумент.", "question": "Где?", "answers": {"text": ["монумент"], "answer_start": [6]}}
        key = audit.digest(audit.canonical(source))
        g = Generator({key: {"source_status": "REJECT", "independent": False}})
        result = g.generate(source)
        self.assertEqual(result["decision"]["reason_codes"], ["source_semantics_deferred"])
        self.assertEqual(result["source"], source)
        self.assertEqual(result["input_check"]["status"], "ELIGIBLE")

    def test_mapping_runs_roundtrip_with_deleted_space_and_reordering(self):
        original = {0: 4, 1: 5, 3: 0, 4: 1, 5: 2}
        encoded = compact_mapping(original)
        decoded = {i: run["target_start"] + i - run["source_start"]
                   for run in encoded["runs"] for i in range(run["source_start"], run["source_end"])}
        self.assertEqual(decoded, original)

    def test_corrupted_checkpoint_is_not_accepted(self):
        cache = audit.ROOT / ".cache"
        cache.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as name:
            directory = Path(name)
            self.assertEqual(directory.resolve().parent, cache.resolve())
            (directory / "000000.json").write_text(json.dumps({"input_index": 0, "record_sha256": "wrong"}), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_checkpoints(directory, [{}], "run")


class CorpusRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = {}
        for name in ["sberquad_pilot.jsonl", "sberquad_validation.jsonl"]:
            for line in (audit.ROOT / "data" / name).read_text(encoding="utf8").splitlines():
                source = json.loads(line)["source"]
                cls.sources[source["id"]] = source
        cls.generator = Generator()

    def candidate(self, q, family=None):
        cs = self.generator.generate(self.sources[q])["candidates"]
        return next(c for c in cs if family is None or c["family"] == family)

    def test_local_date_movement_allowed_with_exact_answer(self):
        c = self.candidate(9475)
        self.assertEqual(c["decision"]["status"], "ALLOW")
        self.assertEqual(c["answer"]["text"], "В 1707 году")
        self.assertEqual(c["answer"]["start"], 0)
        self.assertEqual(c["output_check"]["status"], "ELIGIBLE")

    def test_pronoun_reference_deferred(self):
        c = self.candidate(5696)
        self.assertEqual(c["decision"]["status"], "DEFER")
        self.assertIn("reference_group", c["decision"]["reason_codes"])

    def test_discourse_marker_deferred(self):
        c = self.candidate(7606)
        self.assertEqual(c["decision"]["status"], "DEFER")
        self.assertIn("discourse_marker", c["decision"]["reason_codes"])

    def test_uncertain_title_lowercasing_not_allowed(self):
        c = self.candidate(4043)
        self.assertNotEqual(c["decision"]["status"], "ALLOW")
        self.assertIn("uncertain_lowercase", c["decision"]["reason_codes"])

    def test_conservative_casing_also_loses_valid_common_adjective(self):
        c = self.candidate(3186)
        self.assertEqual(c["decision"]["status"], "DEFER")
        self.assertIn("uncertain_lowercase", c["decision"]["reason_codes"])

    def test_document_date_rejected(self):
        c = self.candidate(14204)
        self.assertEqual(c["decision"]["status"], "REJECT")
        self.assertIn("unsupported_time_from", c["decision"]["reason_codes"])

    def test_fragmented_answer_never_exportable(self):
        c = self.candidate(4875, "argument_group_move")
        self.assertEqual(c["answer"]["status"], "UNMAPPABLE")
        self.assertEqual(c["decision"]["status"], "REJECT")

    def test_broken_source_offsets_not_repaired(self):
        r = self.generator.generate(self.sources[1750])
        self.assertEqual(r["decision"]["status"], "DEFER")
        self.assertEqual(r["source"]["answers"]["answer_start"], [-1])

    def test_resume_equals_uninterrupted_run_and_checks_input(self):
        cache = audit.ROOT / ".cache"
        with tempfile.TemporaryDirectory(dir=cache) as name:
            directory = Path(name)
            self.assertEqual(directory.resolve().parent, cache.resolve())
            source = directory / "input.jsonl"
            source.write_text("".join(audit.canonical(self.sources[q]) + "\n" for q in [5349, 5696, 14204]), encoding="utf8")
            output = directory / "resumed.jsonl"
            full = directory / "full.jsonl"
            def run(out, *args):
                return subprocess.run([sys.executable, str(audit.ROOT / "scripts/generate_qa.py"), str(source), "--output", str(out), *args], cwd=audit.ROOT, capture_output=True, text=True, encoding="utf8")
            first = run(output, "--max-records", "1")
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertFalse(json.loads(output.with_suffix(".summary.json").read_text())["complete"])
            review_path = output.with_suffix(".review-template.jsonl")
            review = json.loads(review_path.read_text(encoding="utf8").splitlines()[0])
            review["note"] = "User review must survive resume"
            review_path.write_text(audit.canonical(review) + "\n", encoding="utf8")
            second = run(output, "--resume")
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual(json.loads(review_path.read_text(encoding="utf8"))["note"], review["note"])
            whole = run(full)
            self.assertEqual(whole.returncode, 0, whole.stderr)
            self.assertEqual(output.read_bytes(), full.read_bytes())
            export = [json.loads(x) for x in output.with_suffix(".allowed.jsonl").read_text(encoding="utf8").splitlines()]
            self.assertEqual(len(export), 1)
            self.assertIn("NOT_SEMANTICALLY_VERIFIED", export[0]["status"])
            source.write_text(source.read_text(encoding="utf8") + "{}\n", encoding="utf8")
            refused = run(output, "--resume")
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("changed", refused.stderr)


if __name__ == "__main__":
    unittest.main()
