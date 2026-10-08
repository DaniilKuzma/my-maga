"""Mode --positions start|clause (PLAN.md, З8): default unchanged, extra positions are separate certified candidates."""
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

EXTRA = {"clause_start", "before_predicate_block", "after_predicate_block"}


def setUpModule():
    # the temporary directories of these tests live in .cache/, which a clone does not have
    # (REVIEW.md, finding 13; PLAN_REVIEW_FIXES.md, Задача 17)
    (audit.ROOT / ".cache").mkdir(exist_ok=True)


def pilot_sources():
    return [json.loads(line)["source"] for line in (audit.ROOT / "data/sberquad_pilot.jsonl").read_text(encoding="utf8").splitlines()]


def generate(context, question, answer, **options):
    return Generator(**options).generate({"context": context, "question": question,
                                          "answers": {"text": [answer], "answer_start": [context.index(answer)]}})


def export(record, candidate):
    return {"schema": "qa_handoff", "id": "t", "input_index": 0, "source": record["source"],
            "source_sha256": record["source_sha256"], "context": candidate["context"],
            "question": record["source"]["question"], "answers": candidate["answers"],
            "mapped_answers": candidate["mapped_answers"], "character_map": candidate["character_map"],
            "capitalization_changes": candidate["capitalization_changes"],
            "status": "AUTOMATIC_ALLOW_NOT_SEMANTICALLY_VERIFIED"}


class PositionOptionsTest(unittest.TestCase):
    def test_unknown_mode_and_manifest_keys(self):
        with self.assertRaisesRegex(ValueError, "start or clause"):
            Generator(positions="middle")
        source = audit.ROOT / "data/generator_demo.jsonl"
        self.assertNotIn("positions", fingerprint(source, []))
        clause = fingerprint(source, [], positions="clause")
        self.assertEqual(clause["positions"], "clause")
        self.assertIn("nir1/placement.py", clause["code_sha256"])

    def test_relative_word_stays_first_in_its_clause(self):
        result = generate("Пуассон создал модель магнитного поля, которую он представил в 1824 году.",
                          "Кто создал модель?", "Пуассон", positions="clause")
        texts = {c["position"]: (c["context"], c["decision"]["status"]) for c in result["candidates"]}
        self.assertEqual(texts["clause_start"],
                         ("Пуассон создал модель магнитного поля, которую в 1824 году он представил.", "ALLOW"))
        self.assertEqual(texts["before_predicate_block"],
                         ("Пуассон создал модель магнитного поля, которую он в 1824 году представил.", "ALLOW"))

    def test_relative_word_inside_preposition_group_is_skipped(self):
        result = generate("Книга, над которой писатель работал в 1943 году, вышла позже.",
                          "Что вышло позже?", "Книга", positions="clause")
        clause = next(c for c in result["candidates"] if c["position"] == "clause_start")
        self.assertEqual(clause["context"], "Книга, над которой в 1943 году писатель работал, вышла позже.")

    def test_extra_positions_have_locality_checks_instead_of_root_clause_proxy(self):
        result = generate("Пуассон создал модель магнитного поля, которую он представил в 1824 году.",
                          "Кто создал модель?", "Пуассон", positions="clause")
        for candidate in result["candidates"]:
            if candidate["position"] in EXTRA:
                self.assertNotIn("different_clause", candidate["decision"]["reason_codes"])
                self.assertEqual(candidate["position_check"]["hard_reasons"], [])
                # The relative clause is headed by the group's own predicate "представил".
                self.assertEqual(candidate["position_check"]["clause_owner"], candidate["group"]["parent_id"])


class PilotCorpusTest(unittest.TestCase):
    """Default candidates are kept with identical decisions; every mapped certificate passes the checker."""

    @classmethod
    def setUpClass(cls):
        cls.sources = pilot_sources()
        default = Generator()
        clause = Generator(parser=default.parser, positions="clause")  # share the parse cache
        cls.start = [default.generate(s) for s in cls.sources]
        cls.clause = [clause.generate(s) for s in cls.sources]

    def test_default_candidates_unchanged_and_extras_certified(self):
        extras = 0
        for base, record in zip(self.start, self.clause):
            by_text = {c["context_sha256"]: c for c in record["candidates"]}
            for candidate in base["candidates"]:
                other = by_text[candidate["context_sha256"]]
                self.assertEqual(other["decision"], candidate["decision"])
                self.assertIn(other["position"], {"sentence_start", "before_head"})
            self.assertEqual(len(by_text), len(record["candidates"]))
            for candidate in record["candidates"]:
                extras += candidate["position"] in EXTRA
                if candidate["answers"] is not None:
                    self.assertEqual(validate(export(record, candidate)), 1)
        self.assertGreater(extras, 10)

    def test_real_relative_clause_example(self):
        record = next(r for r in self.clause if r["source"]["id"] == 551)
        clause = next(c for c in record["candidates"] if c["position"] == "clause_start")
        self.assertIn("которую в 1824 году он представил", clause["context"])


class PositionsCliTest(unittest.TestCase):
    def test_clause_mode_run_summary_template_and_resume_guard(self):
        with tempfile.TemporaryDirectory(dir=audit.ROOT / ".cache") as name:
            directory = Path(name)
            source_path = directory / "input.jsonl"
            source = next(s for s in pilot_sources() if s["id"] == 551)
            source_path.write_text(json.dumps(source, ensure_ascii=False) + "\n", encoding="utf8")
            output = directory / "run.jsonl"

            def run(*args):
                return subprocess.run([sys.executable, str(audit.ROOT / "scripts/generate_qa.py"), str(source_path),
                                       "--output", str(output), *args], capture_output=True, text=True, encoding="utf8")
            first = run("--positions", "clause")
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(json.loads(output.with_suffix(".manifest.json").read_text(encoding="utf8"))["positions"], "clause")
            summary = json.loads(output.with_suffix(".summary.json").read_text(encoding="utf8"))
            self.assertEqual(summary["positions_mode"], "clause")
            self.assertIn("clause_start", summary["position_candidate_states"])
            exports = {json.loads(x)["id"] for x in output.with_suffix(".allowed.jsonl").read_text(encoding="utf8").splitlines()}
            rows = [json.loads(x) for x in output.with_suffix(".review-template.jsonl").read_text(encoding="utf8").splitlines()]
            self.assertEqual({r["candidate_id"] for r in rows if r["automatic_status"] == "ALLOW"}, exports)
            self.assertTrue(all("position" in r for r in rows))
            refused = run("--resume")
            self.assertNotEqual(refused.returncode, 0)
            resumed = run("--resume", "--positions", "clause")
            self.assertEqual(resumed.returncode, 0, resumed.stderr)


if __name__ == "__main__":
    unittest.main()
