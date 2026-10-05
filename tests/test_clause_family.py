"""Family adverbial_clause_swap (PLAN.md, З11)."""
import json
import unittest

from nir1.generator import Generator
from scripts import audit_sberquad as audit
from scripts.check_qa_export import validate


# research/method.md §17 (semester 4, PLAN_NIR4.md Задача 8): the patch of the casing rule lowers «Экспедицию» of D37
# (PROPN, only common readings in the dictionary) and defers it with uncertain_capital. The expectation recorded in
# data/diagnostic_cases.json (capital kept, capitalization_conflict) is the behaviour of the core before the patch.
AFTER_CASING_PATCH = {"D37": {"status": "DEFER", "reason_codes": ["uncertain_lowercase", "uncertain_capital"]}}


def diagnostic_cases():
    document = json.loads((audit.ROOT / "data/diagnostic_cases.json").read_text(encoding="utf8"))
    return [c for c in document["cases"] if c["family"] == "adverbial_clause_swap"]


def export(record, candidate):
    return {"schema": "qa_handoff", "id": "t", "input_index": 0, "source": record["source"],
            "source_sha256": record["source_sha256"], "context": candidate["context"],
            "question": record["source"]["question"], "answers": candidate["answers"],
            "mapped_answers": candidate["mapped_answers"], "character_map": candidate["character_map"],
            "capitalization_changes": candidate["capitalization_changes"],
            "status": "AUTOMATIC_ALLOW_NOT_SEMANTICALLY_VERIFIED"}


def as_source(context, question, answer):
    return {"context": context, "question": question, "answers": {"text": [answer], "answer_start": [context.index(answer)]}}


class ClauseDiagnosticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        generator = Generator(families=("adverbial_clause_swap",))
        cls.results = {}
        for case in diagnostic_cases():
            first = case["states"][0]
            cls.results[case["id"]] = (case, generator.generate(
                {"context": first["text"], "question": case["question"],
                 "answers": {"text": [first["answer"]["text"]], "answer_start": [first["answer"]["start"]]}}))

    def test_cases_match_recorded_expectations_and_certificates_pass(self):
        self.assertEqual(sorted(self.results), [f"D{i}" for i in range(34, 43)])
        for case, record in self.results.values():
            expected = case["generator_expectation"]
            if expected["status"] == "NO_CANDIDATE":
                self.assertEqual(record["decision"]["status"], "NO_CANDIDATE")
                blocked = [b["reason"] for b in record["opportunities"]["adverbial_clause_swap"]["blocked_groups"]]
                self.assertEqual(blocked, expected["reason_codes"])
                continue
            candidate = record["candidates"][0]
            expected = AFTER_CASING_PATCH.get(case["id"], expected)
            self.assertEqual([candidate["decision"]["status"], candidate["decision"]["reason_codes"]],
                             [expected["status"], expected["reason_codes"]], case["id"])
            self.assertNotIn("punctuation_changes", candidate)  # the boundary comma moves, nothing is edited
            if len(case["states"]) > 1:
                target = case["states"][1]
                if case["id"] in AFTER_CASING_PATCH:  # the same text with the formerly initial word lowered
                    differing = [i for i, (a, b) in enumerate(zip(candidate["context"], target["text"])) if a != b]
                    self.assertEqual(len(candidate["context"]), len(target["text"]))
                    self.assertEqual(differing, [target["text"].index("Экспедицию")])
                    self.assertEqual(candidate["context"][differing[0]], "э")
                else:
                    self.assertEqual(candidate["context"], target["text"])
                self.assertEqual(candidate["answers"], {"text": [target["answer"]["text"]], "answer_start": [target["answer"]["start"]]})
                self.assertEqual(validate(export(record, candidate)), 1)

    def test_both_layouts_are_exercised(self):
        layouts = {cid: record["candidates"][0]["family_check"]["layout"] for cid, (_, record) in self.results.items()
                   if record["candidates"]}
        self.assertEqual(layouts["D35"], "clause_first")
        self.assertEqual(layouts["D34"], "clause_last")
        self.assertEqual(self.results["D38"][1]["candidates"][0]["family_check"]["mark"], "после того как")

    def test_conjunction_pronoun_is_not_a_reference_risk(self):
        candidate = self.results["D38"][1]["candidates"][0]
        self.assertNotIn("reference_group", candidate["decision"]["reason_codes"])
        self.assertNotIn("clause_pronoun", candidate["decision"]["reason_codes"])


class ClauseIntegrationTest(unittest.TestCase):
    def test_default_generator_ignores_clause_family_and_positions_skip_it(self):
        source = as_source("Хотя шёл дождь, матч состоялся.", "Что состоялось?", "матч")
        default = Generator().generate(source)
        self.assertTrue(all(c["family"] != "adverbial_clause_swap" for c in default["candidates"]))
        extended = Generator(families=("adverbial_clause_swap",), positions="clause").generate(source)
        self.assertEqual([c["position"] for c in extended["candidates"]], ["clause_swap"])

    def test_reference_group_still_applies_to_other_families(self):
        source = as_source("Однажды она подписала договор в 1999 году.", "Что подписала она?", "договор")
        record = Generator(families=("time_group_move", "argument_group_move", "adverbial_clause_swap")).generate(source)
        argument = [c for c in record["candidates"] if c["family"] == "argument_group_move"]
        self.assertTrue(argument)
        self.assertIn("reference_group", argument[0]["decision"]["reason_codes"])


if __name__ == "__main__":
    unittest.main()
