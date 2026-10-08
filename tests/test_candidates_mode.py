"""Mode --candidates first|all (PLAN.md, З7): default unchanged, all = every movable group."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from nir1.generator import Generator
from nir1.quality import EXPLANATIONS
from scripts import audit_sberquad as audit
from scripts.generate_qa import fingerprint


def setUpModule():
    # the temporary directories of these tests live in .cache/, which a clone does not have
    # (REVIEW.md, finding 13; PLAN_REVIEW_FIXES.md, Задача 17)
    (audit.ROOT / ".cache").mkdir(exist_ok=True)


def corpus_source(source_id):
    for name in ["sberquad_pilot.jsonl", "sberquad_validation.jsonl"]:
        for line in (audit.ROOT / "data" / name).read_text(encoding="utf8").splitlines():
            source = json.loads(line)["source"]
            if source["id"] == source_id:
                return source
    raise KeyError(source_id)


class ModeValidationTest(unittest.TestCase):
    def test_unknown_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "first or all"):
            Generator(candidates="best")

    def test_default_manifest_keeps_historical_keys(self):
        source = audit.ROOT / "data/generator_demo.jsonl"
        self.assertNotIn("candidates", fingerprint(source, []))
        self.assertEqual(fingerprint(source, [], candidates="all")["candidates"], "all")


class FrozenEquivalenceTest(unittest.TestCase):
    """nir1.candidates.propose_all repeats the frozen propose(); rank-0 proposals must coincide."""

    def test_rank_zero_proposals_equal_frozen_propose_on_pilot_and_validation(self):
        from nir1.candidates import propose_all
        parser = Generator().parser
        compared = 0
        for name in ["sberquad_pilot.jsonl", "sberquad_validation.jsonl"]:
            for line in (audit.ROOT / "data" / name).read_text(encoding="utf8").splitlines():
                source = json.loads(line)["source"]
                parsed = parser.parse(source["context"])
                check = audit.validate_answer(source["context"], source["answers"]["text"][0],
                                              source["answers"]["answer_start"][0], parsed["tokens"], parsed["sentences"])
                if check["status"] != "ELIGIBLE":
                    continue
                first, first_opportunities = audit.propose(source, parsed, check, parser)
                every, opportunities = propose_all(source, parsed, check, parser)
                by_text = {c["context_sha256"]: c for c in every}
                for proposal in first:
                    other = dict(by_text[proposal["context_sha256"]])
                    self.assertEqual(other.pop("family_rank"), 0)
                    self.assertEqual(other, proposal)
                    compared += 1
                self.assertEqual(opportunities.get("parse_error"), first_opportunities.get("parse_error"))
                self.assertEqual(opportunities.get("blocked_groups"), first_opportunities.get("blocked_groups"))
                for family, counts in opportunities.get("counts", {}).items():
                    self.assertEqual(counts["movable_groups"], first_opportunities["counts"][family]["movable_groups"])
        self.assertGreater(compared, 50)


class QualityExplanationTest(unittest.TestCase):
    def test_deferral_by_quality_check_drops_allow_explanation(self):
        # «Лев»: readings of both kinds in the dictionary, so the casing rule of research/method.md §17 keeps its capital
        # as before and the dictionary check of nir1/quality.py defers the text after an ALLOW of the generator.
        context = "Лев жил в зоопарке Москвы в 1990 году."
        source = {"context": context, "question": "Где жил лев?",
                  "answers": {"text": ["в зоопарке Москвы"], "answer_start": [8]}}
        candidate = Generator().generate(source)["candidates"][0]
        self.assertEqual(candidate["pre_quality_decision"]["status"], "ALLOW")
        self.assertEqual(candidate["decision"]["status"], "DEFER")
        self.assertEqual(candidate["decision"]["reason_codes"], ["capitalization_conflict"])
        self.assertEqual(candidate["decision"]["explanations"], [EXPLANATIONS["capitalization_conflict"]])

    def test_the_casing_patch_lowers_a_common_word_tagged_propn(self):
        # The example of this test before the casing patch (PLAN_NIR4.md Задача 8): «Богиня» (PROPN, only common
        # readings) kept its capital and was deferred by the dictionary check; now it is lowered with uncertain_capital.
        context = "Богиня Деметра имела также имя или титул матери ячменя."
        source = {"context": context, "question": "Какая богиня носила имя или титул матери ячменя?",
                  "answers": {"text": ["Деметра"], "answer_start": [7]}}
        candidate = Generator().generate(source)["candidates"][0]
        self.assertEqual(candidate["pre_quality_decision"]["status"], "DEFER")
        self.assertEqual(candidate["decision"]["status"], "DEFER")
        self.assertIn("uncertain_capital", candidate["decision"]["reason_codes"])
        self.assertNotIn("capitalization_conflict", candidate["decision"]["reason_codes"])
        self.assertIn(" богиня ", candidate["context"])


class AllCandidatesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = corpus_source(4861)
        cls.first = Generator().generate(cls.source)
        cls.all = Generator(candidates="all").generate(cls.source)

    def test_first_mode_candidates_are_kept_with_same_decisions(self):
        by_text = {c["context_sha256"]: c for c in self.all["candidates"]}
        self.assertGreater(len(self.all["candidates"]), len(self.first["candidates"]))
        for candidate in self.first["candidates"]:
            other = by_text[candidate["context_sha256"]]
            self.assertEqual(other["family"], candidate["family"])
            self.assertEqual(other["decision"], candidate["decision"])
            self.assertNotIn("family_rank", candidate)

    def test_all_groups_ranked_unique_and_counted(self):
        candidates = self.all["candidates"]
        self.assertEqual(len({c["context_sha256"] for c in candidates}), len(candidates))
        for family, counts in self.all["opportunities"]["counts"].items():
            ranks = [c["family_rank"] for c in candidates if c["family"] == family]
            self.assertEqual(ranks, sorted(ranks))
            self.assertEqual(counts["not_selected"], 0)
            self.assertEqual(len(ranks) + counts["duplicates"], counts["movable_groups"])
        allowed = [c for c in candidates if c["family"] == "argument_group_move" and c["decision"]["status"] == "ALLOW"]
        self.assertEqual(sorted(c["family_rank"] for c in allowed), [0, 1])

    def test_all_mode_is_deterministic(self):
        again = Generator(candidates="all").generate(self.source)
        self.assertEqual(audit.canonical(again), audit.canonical(self.all))


class CandidatesCliTest(unittest.TestCase):
    def test_all_mode_run_summary_template_and_resume_guard(self):
        with tempfile.TemporaryDirectory(dir=audit.ROOT / ".cache") as name:
            directory = Path(name)
            source_path = directory / "input.jsonl"
            source_path.write_text(json.dumps(corpus_source(4861), ensure_ascii=False) + "\n", encoding="utf8")
            output = directory / "run.jsonl"

            def run(*args):
                return subprocess.run([sys.executable, str(audit.ROOT / "scripts/generate_qa.py"), str(source_path),
                                       "--output", str(output), *args], capture_output=True, text=True, encoding="utf8")
            first = run("--candidates", "all")
            self.assertEqual(first.returncode, 0, first.stderr)
            manifest = json.loads(output.with_suffix(".manifest.json").read_text(encoding="utf8"))
            self.assertEqual(manifest["candidates"], "all")
            summary = json.loads(output.with_suffix(".summary.json").read_text(encoding="utf8"))
            self.assertEqual(summary["candidate_mode"], "all")
            self.assertEqual(summary["sources_with_allow"], 1)
            self.assertEqual(summary["allowed_per_source"], {"2": 1})
            exports = [json.loads(x) for x in output.with_suffix(".allowed.jsonl").read_text(encoding="utf8").splitlines()]
            rows = [json.loads(x) for x in output.with_suffix(".review-template.jsonl").read_text(encoding="utf8").splitlines()]
            self.assertEqual(len(exports), 2)
            self.assertEqual({r["candidate_id"] for r in rows if r["automatic_status"] == "ALLOW"}, {e["id"] for e in exports})
            self.assertTrue(all("family_rank" in r for r in rows))
            mismatched = run("--resume")
            self.assertNotEqual(mismatched.returncode, 0)
            self.assertIn("changed", mismatched.stderr)
            resumed = run("--resume", "--candidates", "all")
            self.assertEqual(resumed.returncode, 0, resumed.stderr)


if __name__ == "__main__":
    unittest.main()
