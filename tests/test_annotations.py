import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from nir1.generator import Generator
from nir1.inputs import read_sources
from scripts import audit_sberquad as audit
from scripts.check_qa_export import validate, consume
from scripts.generate_qa import save_views


TEXT = "Карл Линней родился в 1707 году. Карл Линней жил в Швеции."


def setUpModule():
    # the temporary directories of these tests live in .cache/, which a clone does not have
    # (REVIEW.md, finding 13; PLAN_REVIEW_FIXES.md, Задача 17)
    (audit.ROOT / ".cache").mkdir(exist_ok=True)


def source():
    return {"id": "same-id", "context": TEXT, "question": "Кто родился в 1707 году?",
            "answers": {"text": ["Карл Линней", "Карл Линней", "Линней", "Карл Линней"],
                        "answer_start": [0, TEXT.rindex("Карл"), 5, 0]}}


class AnnotationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generator = Generator()

    def test_repeated_nested_and_duplicate_annotations_keep_identity(self):
        original = source()
        result = self.generator.generate(original)
        self.assertEqual(result["source"], source())
        candidate = result["candidates"][0]
        self.assertEqual(candidate["decision"]["status"], "ALLOW")
        self.assertEqual(candidate["answers"]["answer_start"], [12, 33, 17, 12])
        self.assertEqual(candidate["answers"]["text"], original["answers"]["text"])
        self.assertEqual([a["source_answer_index"] for a in candidate["mapped_answers"]], [0, 1, 2, 3])
        self.assertEqual([c["sentence_index"] for c in result["annotation_checks"]], [0, 1, 0, 0])

    def test_one_invalid_alternative_defers_whole_question(self):
        for start, text, reason in [(-1, "Карл", "invalid_bounds"), (1, "арл", "inside_token"), (0, "нет", "text_mismatch")]:
            item = source()
            item["answers"]["text"][1] = text
            item["answers"]["answer_start"][1] = start
            result = self.generator.generate(item)
            self.assertEqual(result["decision"]["status"], "DEFER")
            self.assertEqual(result["input_check"]["status"], "DEFER")
            self.assertIn(reason, result["annotation_checks"][1]["reasons"])
            self.assertEqual(result["candidates"], [])

    def test_fragmented_alternative_rejects_even_when_first_answer_maps(self):
        item = source()
        item["answers"] = {"text": ["Карл Линней", "Линней родился в 1707 году"], "answer_start": [0, 5]}
        result = self.generator.generate(item)["candidates"][0]
        self.assertEqual(result["mapped_answers"][0]["status"], "MAPPED")
        self.assertEqual(result["mapped_answers"][1]["status"], "UNMAPPABLE")
        self.assertEqual(result["decision"]["status"], "REJECT")
        self.assertIn("alternative_answer_unmappable", result["decision"]["reason_codes"])
        self.assertIsNone(result["answers"])

    def test_case_change_is_reflected_in_each_affected_answer(self):
        item = source()
        item["answers"] = {"text": ["в 1707 году", "1707"], "answer_start": [TEXT.index("в 1707"), TEXT.index("1707")]}
        result = self.generator.generate(item)["candidates"][0]
        self.assertEqual(result["answers"], {"text": ["В 1707 году", "1707"], "answer_start": [0, 2]})

    def test_non_bmp_prefix_uses_codepoints_and_keeps_both_spans(self):
        text = "😀 Это пример. Карл Линней родился в 1707 году."
        item = {"context": text, "question": "Кто родился в 1707 году?",
                "answers": {"text": ["Карл Линней", "Линней"], "answer_start": [text.index("Карл"), text.index("Линней")]}}
        record = self.generator.generate(item)
        candidate = record["candidates"][0]
        self.assertEqual(candidate["decision"]["status"], "ALLOW")
        self.assertEqual(candidate["answers"]["answer_start"], [26, 31])
        self.assertEqual(candidate["character_map"]["unit"], "python_unicode_codepoint")

    def test_unanswerable_has_explicit_reason_and_needs_no_parser(self):
        item = dict(source(), is_impossible=True, answers={"text": [], "answer_start": []})
        generator = Generator()
        self.assertEqual(generator.generate(item)["decision"]["reason_codes"], ["unsupported_unanswerable"])
        self.assertIsNone(generator._parser)

    def test_export_rejects_occurrence_switch_annotation_loss_and_corrupt_map(self):
        with tempfile.TemporaryDirectory(dir=audit.ROOT / ".cache") as name:
            output = Path(name) / "run.jsonl"
            record = self.generator.generate(source())
            record["input_index"] = 0
            save_views(output, [record], 1)
            exported = json.loads(output.with_suffix(".allowed.jsonl").read_text(encoding="utf8"))
            self.assertEqual(validate(exported), 4)
            self.assertEqual(read_sources(output.with_suffix(".allowed.jsonl"))[0]["context"], exported["context"])
            switched = copy.deepcopy(exported)
            switched["answers"]["answer_start"][1] = 12
            switched["mapped_answers"][1].update(start=12, end=23)
            with self.assertRaisesRegex(ValueError, "occurrence"):
                validate(switched)
            lost = copy.deepcopy(exported)
            for values in lost["answers"].values():
                values.pop()
            lost["mapped_answers"].pop()
            with self.assertRaisesRegex(ValueError, "lost"):
                validate(lost)
            broken = copy.deepcopy(exported)
            broken["character_map"]["runs"].append(broken["character_map"]["runs"][0])
            with self.assertRaisesRegex(ValueError, "overlapping"):
                validate(broken)
            duplicate = Path(name) / "duplicate.jsonl"
            duplicate.write_text((audit.canonical(exported) + "\n") * 2, encoding="utf8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                consume(duplicate)


class InputAndConsumerTests(unittest.TestCase):
    def document(self):
        item = source()
        annotations = [{"text": t, "answer_start": s} for t, s in zip(item["answers"]["text"], item["answers"]["answer_start"])]
        return {"data": [{"title": "Демонстрация", "paragraphs": [{"context": TEXT, "qas": [
            {"id": "same-id", "question": item["question"], "answers": annotations},
            {"id": "same-id", "question": "В каком году родился Карл Линней?", "answers": [{"text": "1707", "answer_start": TEXT.index("1707")}]},
            {"id": "empty", "question": "Где родился Ньютон?", "is_impossible": True, "answers": []},
            {"id": "bad", "question": "Кто?", "answers": [{"text": "Карл", "answer_start": -1}]}]}]}]}

    def test_squad_and_grouped_jsonl_preserve_all_questions_and_original_answers(self):
        with tempfile.TemporaryDirectory(dir=audit.ROOT / ".cache") as name:
            path = Path(name) / "input.json"
            doc = self.document()
            path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
            rows = read_sources(path)
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]["input_answers"], doc["data"][0]["paragraphs"][0]["qas"][0]["answers"])
            self.assertEqual(rows[0]["answers"], source()["answers"])
            self.assertEqual([r["input_origin"]["question_index"] for r in rows], list(range(4)))
            grouped = Path(name) / "input.jsonl"
            grouped.write_text(json.dumps(doc["data"][0]["paragraphs"][0], ensure_ascii=False), encoding="utf8")
            self.assertEqual(len(read_sources(grouped)), 4)
            doc["data"][0]["paragraphs"][0]["qas"].append(None)
            path.write_text(json.dumps(doc), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "question"):
                read_sources(path)

    def test_squad_resume_and_standalone_stdlib_consumer(self):
        with tempfile.TemporaryDirectory(dir=audit.ROOT / ".cache") as name:
            directory = Path(name)
            self.assertEqual(directory.resolve().parent, (audit.ROOT / ".cache").resolve())
            source_path = directory / "input.json"
            source_path.write_text(json.dumps(self.document(), ensure_ascii=False, indent=2), encoding="utf8")
            output = directory / "run.jsonl"
            def run(out, *args):
                return subprocess.run([sys.executable, str(audit.ROOT / "scripts/generate_qa.py"), str(source_path), "--output", str(out), *args], capture_output=True, text=True, encoding="utf8", cwd=directory)
            first = run(output, "--max-records", "1")
            self.assertEqual(first.returncode, 0, first.stderr)
            second = run(output, "--resume")
            self.assertEqual(second.returncode, 0, second.stderr)
            uninterrupted = directory / "full.jsonl"
            full = run(uninterrupted)
            self.assertEqual(full.returncode, 0, full.stderr)
            self.assertEqual(output.read_bytes(), uninterrupted.read_bytes())
            records = [json.loads(l) for l in output.read_text(encoding="utf8").splitlines()]
            self.assertEqual(len(records), 4)
            self.assertEqual(records[2]["decision"]["reason_codes"], ["unsupported_unanswerable"])
            self.assertEqual(records[3]["decision"]["status"], "DEFER")
            copied = directory / "consumer.py"
            shutil.copyfile(audit.ROOT / "scripts/check_qa_export.py", copied)
            result = subprocess.run([sys.executable, "-I", "-S", str(copied), str(output.with_suffix(".allowed.jsonl"))], cwd=directory,
                                    capture_output=True, text=True, encoding="utf8")
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["records"], 2)
            self.assertEqual(report["annotations"], 5)
            self.assertFalse(report["independent_semantic_validation"])
