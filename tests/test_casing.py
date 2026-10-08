"""Option --casing strict|lexicon (PLAN.md, З12а)."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from nir1.casing import word_evidence
from nir1.generator import Generator
from scripts import audit_sberquad as audit
from scripts.generate_qa import fingerprint

ALBUM = "Новый альбом Боуи был издан 8 января 2016 года."


def setUpModule():
    # the temporary directories of these tests live in .cache/, which a clone does not have
    # (REVIEW.md, finding 13; PLAN_REVIEW_FIXES.md, Задача 17)
    (audit.ROOT / ".cache").mkdir(exist_ok=True)


def token(text, pos="NOUN", start=0):
    return {"text": text, "pos": pos, "start": start, "stop": start + len(text)}


def album_source():
    return {"context": ALBUM, "question": "Когда был издан альбом?",
            "answers": {"text": ["8 января 2016 года"], "answer_start": [ALBUM.index("8 января")]}}


class LexiconConditionsTest(unittest.TestCase):
    """Each of the four conditions of the agreed rule blocks the lowering on its own."""

    def test_common_word_passes(self):
        evidence = word_evidence(token("Новый", "ADJ"), token("альбом", start=6))
        self.assertTrue(evidence["lexicon_safe"])
        self.assertEqual(evidence["reason"], ["all_conditions_hold"])

    def test_each_condition_blocks(self):
        cases = {
            "unknown_word": (token("Кваркозябра"), token("пришла", start=12)),
            "proper_reading": (token("Вера"), token("помогла", start=5)),
            "parser_propn": (token("Новый", "PROPN"), token("альбом", start=6)),
            "next_word_capitalized": (token("Российская", "ADJ"), token("Федерация", start=11)),
        }
        for reason, (word, following) in cases.items():
            evidence = word_evidence(word, following)
            self.assertFalse(evidence["lexicon_safe"], reason)
            self.assertIn(reason, evidence["reason"])

    def test_missing_token_is_not_safe(self):
        self.assertEqual(word_evidence(None, None)["reason"], ["not_a_token_start"])


class CasingModeTest(unittest.TestCase):
    def test_validation_and_manifest_keys(self):
        with self.assertRaisesRegex(ValueError, "strict or lexicon"):
            Generator(casing="dictionary")
        path = audit.ROOT / "data/generator_demo.jsonl"
        self.assertNotIn("casing", fingerprint(path, []))
        lexicon = fingerprint(path, [], casing="lexicon")
        self.assertEqual(lexicon["casing"], "lexicon")
        self.assertIn("nir1/casing.py", lexicon["code_sha256"])
        with self.assertRaisesRegex(ValueError, "strict or lexicon"):
            fingerprint(path, [], casing="dictionary")

    def test_known_example_is_deferred_by_strict_and_allowed_by_lexicon(self):
        strict = Generator().generate(album_source())["candidates"][0]
        self.assertEqual(strict["decision"]["reason_codes"], ["uncertain_lowercase"])
        self.assertNotIn("casing_check", strict)
        lexicon = Generator(casing="lexicon").generate(album_source())["candidates"][0]
        self.assertEqual(lexicon["decision"]["status"], "ALLOW")
        self.assertEqual(lexicon["context"], strict["context"])
        self.assertTrue(lexicon["casing_check"]["lexicon_safe"])
        self.assertEqual(lexicon["casing_check"]["words"][0]["token"], "Новый")

    def test_lexicon_changes_nothing_but_casing_deferrals_on_pilot(self):
        strict = Generator()
        lexicon = Generator(parser=strict.parser, casing="lexicon")
        checked = 0
        for line in (audit.ROOT / "data/sberquad_pilot.jsonl").read_text(encoding="utf8").splitlines():
            source = json.loads(line)["source"]
            a, b = strict.generate(source), lexicon.generate(source)
            self.assertEqual([c["context_sha256"] for c in a["candidates"]], [c["context_sha256"] for c in b["candidates"]])
            for x, y in zip(a["candidates"], b["candidates"]):
                if "casing_check" not in y:
                    self.assertEqual(x["decision"], y["decision"])
                    continue
                checked += 1
                self.assertIn("uncertain_lowercase", x["decision"]["reason_codes"])
                if y["casing_check"]["lexicon_safe"]:
                    self.assertNotIn("uncertain_lowercase", y["decision"]["reason_codes"])
                    self.assertEqual([r for r in x["decision"]["reason_codes"] if r != "uncertain_lowercase"],
                                     y["decision"]["reason_codes"])
                else:
                    self.assertEqual(x["decision"], y["decision"])
        self.assertGreater(checked, 5)


class CasingCliTest(unittest.TestCase):
    def test_summary_template_and_resume_guard(self):
        with tempfile.TemporaryDirectory(dir=audit.ROOT / ".cache") as name:
            directory = Path(name)
            source_path = directory / "input.jsonl"
            source_path.write_text(json.dumps(album_source(), ensure_ascii=False) + "\n", encoding="utf8")
            output = directory / "run.jsonl"

            def run(*args):
                return subprocess.run([sys.executable, str(audit.ROOT / "scripts/generate_qa.py"), str(source_path),
                                       "--output", str(output), *args], capture_output=True, text=True, encoding="utf8")
            self.assertEqual(run("--casing", "lexicon").returncode, 0)
            summary = json.loads(output.with_suffix(".summary.json").read_text(encoding="utf8"))
            self.assertEqual(summary["casing_mode"], "lexicon")
            self.assertEqual(summary["lexicon_casing"]["allowed_only_under_lexicon"], 1)
            rows = [json.loads(x) for x in output.with_suffix(".review-template.jsonl").read_text(encoding="utf8").splitlines()]
            self.assertTrue(rows[0]["casing_check"]["lexicon_safe"])
            self.assertNotEqual(run("--resume").returncode, 0)
            self.assertEqual(run("--resume", "--casing", "lexicon").returncode, 0)


if __name__ == "__main__":
    unittest.main()
