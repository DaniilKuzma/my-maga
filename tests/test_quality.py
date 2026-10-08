import json
import unittest

from nir1.generator import Generator
from nir1.quality import common_readings, inspect_candidate
from scripts import audit_sberquad as audit
from tests import needs

AUDIT_PARQUET = audit.ROOT / needs.SBERQUAD


class QualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = {r["source"]["id"]: r for r in [json.loads(x) for x in (audit.ROOT / "outputs/placement/comparison.jsonl").read_text(encoding="utf8").splitlines()]}
        cls.generator = Generator()

    def test_mistagged_common_title_is_deferred_without_rewriting_text(self):
        # Before the casing patch (PLAN_NIR4.md Задача 8, research/method.md §17) the title tagged PROPN kept its
        # capital, the generator allowed the move and this dictionary check deferred it. Now the generator lowers it
        # itself and defers with uncertain_capital; the text is the baseline with that one letter lowered. The deferral
        # by the dictionary check after an ALLOW is tested in tests/test_candidates_mode.py (QualityExplanationTest).
        r = self.generator.generate(self.records[57412]["source"])
        c = r["candidates"][0]
        self.assertEqual(c["pre_quality_decision"]["status"], "DEFER")
        self.assertEqual(c["decision"]["status"], "DEFER")
        self.assertEqual(r["decision"]["status"], "DEFER")
        self.assertIn("uncertain_capital", c["decision"]["reason_codes"])
        baseline = self.records[57412]["baseline_candidates"][0]["context"]
        differing = [i for i, (a, b) in enumerate(zip(c["context"], baseline)) if a != b]
        self.assertEqual((len(c["context"]), len(differing)), (len(baseline), 1))
        self.assertEqual(c["context"][differing[0]], baseline[differing[0]].lower())

    def test_relative_clause_left_outside_the_subtree_is_detected(self):
        r = self.generator.generate(self.records[22868]["source"])
        c = r["candidates"][0]
        self.assertEqual(c["pre_quality_decision"]["status"], "ALLOW")
        self.assertEqual(c["decision"]["status"], "DEFER")
        self.assertIn("adjacent_modifier_left_behind", c["decision"]["reason_codes"])
        self.assertFalse(c["quality_check"]["semantic_guarantee"])

    def test_name_readings_in_other_cases_do_not_make_karl_a_common_word(self):
        t = {"text": "Карл", "feats": {"Case": "Nom", "Number": "Sing", "Gender": "Masc"}}
        self.assertEqual(common_readings(t), [])
        self.assertTrue(common_readings({"text": "Вера", "feats": {"Case": "Nom", "Number": "Sing", "Gender": "Fem"}}))

    def test_proper_name_remains_allowed_and_is_not_lowercased(self):
        context = "Мария читает книгу."
        r = self.generator.generate({"id": "name", "context": context, "question": "Кто читает книгу?",
                                     "answers": {"text": ["Мария"], "answer_start": [0]}})
        c = r["candidates"][0]
        self.assertIn("Мария", c["context"])
        self.assertNotIn("capitalization_conflict", c["decision"]["reason_codes"])

    def test_independent_clause_after_comma_is_not_called_a_relative_modifier(self):
        context = "Мария читает книгу, и Пётр пишет письмо."
        parsed = self.generator.parser.parse(context)
        c = {"group": {"end": context.index(",")}, "character_map": {"runs": []}, "context": context}
        review = inspect_candidate(parsed, {"sentence_index": 0}, c)
        self.assertNotIn("adjacent_modifier_left_behind", review["reason_codes"])

    def test_known_good_contexts_are_not_lost_by_these_two_checks(self):
        for q in [35286, 52394, 23811]:
            r = self.generator.generate(self.records[q]["source"])
            allowed = [c for c in r["candidates"] if c["decision"]["status"] == "ALLOW"]
            self.assertEqual(len(allowed), 1, q)
            self.assertFalse(allowed[0]["quality_check"]["reason_codes"])


class SavedQualityExperiment(unittest.TestCase):
    @needs.sberquad
    @needs.need(needs.QUALITY_RUN)
    def test_exact_fresh_fifty_and_unchanged_texts_after_checks(self):
        import pyarrow.parquet as pq
        directory = audit.ROOT / "outputs/quality"
        records = [json.loads(s) for s in (directory / "run.jsonl").read_text(encoding="utf8").splitlines()]
        rows = pq.read_table(AUDIT_PARQUET).to_pylist()
        selected, _ = audit.select_rows(rows, 250)
        self.assertEqual([r["source"] for r in records], selected[200:250])
        for r in records:
            self.assertEqual(r["source_sha256"], audit.digest(audit.canonical(r["source"])))
            for c in r["candidates"]:
                self.assertEqual(c["context_sha256"], audit.digest(c["context"]))
                if c["pre_quality_decision"]["status"] != "ALLOW":
                    self.assertEqual(c["decision"]["status"], c["pre_quality_decision"]["status"])
                if c["decision"]["status"] == "ALLOW":
                    self.assertEqual(c["context"][c["answer"]["start"]:c["answer"]["end"]], c["answer"]["text"])

    @needs.need(needs.QUALITY_RUN)
    def test_manifest_and_reviews_match_saved_results(self):
        directory = audit.ROOT / "outputs/quality"
        selection = json.loads((directory / "selection.json").read_text(encoding="utf8"))
        manifest = json.loads((directory / "run.manifest.json").read_text(encoding="utf8"))
        self.assertEqual(selection["rules"], manifest)
        self.assertEqual(manifest["input_sha256"], audit.digest((directory / "input.jsonl").read_bytes()))
        review_document = json.loads((directory / "reviews.json").read_text(encoding="utf8"))
        self.assertFalse(review_document["independent"])
        reviews = review_document["reviews"]
        needed = set()
        for line in (directory / "run.jsonl").read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            self.assertEqual(r["run_sha256"], audit.digest(audit.canonical(manifest)))
            self.assertEqual(r["record_sha256"], audit.digest(audit.canonical({k: v for k, v in r.items() if k != "record_sha256"})))
            for c in r["candidates"]:
                if c["pre_quality_decision"]["status"] == "ALLOW" or c["quality_check"]["reason_codes"]:
                    needed.add(c["context_sha256"])
                    self.assertEqual(reviews[c["context_sha256"]]["source_sha256"], r["source_sha256"])
        self.assertEqual(needed, set(reviews))


if __name__ == "__main__":
    unittest.main()
