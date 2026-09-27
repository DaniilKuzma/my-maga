"""Mutation experiment for the certificate checker (PLAN.md, З27; research/mutation_protocol.md)."""
import copy
import hashlib
import json
import unittest

from scripts import baseline_answer_check as baseline
from scripts import mutation_checker as mc

ROOT = mc.ROOT


def synthetic(context, answers, question="Когда?"):
    """A valid identity qa_handoff record (x' = x) with the given (text, start) annotations."""
    source = {"answers": {"answer_start": [s for _, s in answers], "text": [t for t, _ in answers]},
              "context": context, "id": 1, "question": question, "title": "synthetic"}
    digest = hashlib.sha256(json.dumps(source, ensure_ascii=False, sort_keys=True,
                                       separators=(",", ":")).encode("utf8")).hexdigest()
    return {
        "answers": copy.deepcopy(source["answers"]), "capitalization_changes": [],
        "character_map": {"end_exclusive": True, "unit": "python_unicode_codepoint",
                          "runs": [{"source_start": 0, "source_end": len(context), "target_start": 0}]},
        "context": context, "family": "time_group_move", "id": "0:synthetic", "input_index": 0,
        "mapped_answers": [{"source_answer_index": k, "source_start": s, "source_text": t, "start": s,
                            "end": s + len(t), "status": "MAPPED", "text": t} for k, (t, s) in enumerate(answers)],
        "question": question, "schema": "qa_handoff", "source": source, "source_sha256": digest,
        "status": "AUTOMATIC_ALLOW_NOT_SEMANTICALLY_VERIFIED",
    }


def verdicts(record):
    return {name: mc.detected(check, record)[0] for name, check in mc.CHECKERS.items()}


CONTEXT = "В 1990 году завод, по данным архива, открыли. Музей Истории открыли в 1990 году рядом."
REPEATED = synthetic(CONTEXT, [("1990 году", CONTEXT.rindex("1990 году"))])
MULTI = synthetic(CONTEXT, [("Музей Истории", CONTEXT.index("Музей")), ("завод", CONTEXT.index("завод"))])


class BaselineTest(unittest.TestCase):
    def test_squad_normalisation(self):
        self.assertEqual(baseline.normalize_answer("  The  Музей, «1990».  "), "музей «1990»")
        self.assertEqual(baseline.normalize_answer("19.90"), "1990")

    def test_synthetic_and_development_exports_pass_every_checker(self):
        records = [REPEATED, MULTI, *mc.load(mc.SUPPLEMENTARY.values())]
        for record in records:
            self.assertEqual(verdicts(record), {"C": False, "B1": False, "B2": False}, record["id"])

    def test_strict_mode_compares_count_and_index(self):
        swapped = mc.m15_annotations_reversed(copy.deepcopy(MULTI), None)
        self.assertEqual(verdicts(swapped), {"C": True, "B1": False, "B2": True})


class HelperTest(unittest.TestCase):
    """Consistent edits: inserting or deleting join whitespace keeps a valid certificate."""

    def test_join_space_edits_keep_certificates_valid(self):
        for record in [REPEATED, MULTI, *mc.load(mc.SUPPLEMENTARY.values())]:
            inserted = copy.deepcopy(record)
            mc.insert_target(inserted, 0, " ")
            mc.checker.validate(inserted)
            deleted = copy.deepcopy(record)
            answers = mc.spans(deleted)
            position = next(j for j, ch in enumerate(deleted["context"]) if ch == " "
                            and all(not (s - 2 <= j <= e + 1) for s, e in answers)
                            and mc.preimage(deleted, j) is not None)
            mc.delete_target(deleted, position)
            mc.checker.validate(deleted)
            self.assertEqual(len(deleted["context"]), len(record["context"]) - 1)


class MutantTest(unittest.TestCase):
    def test_first_occurrence_is_missed_by_both_baselines(self):
        kind, mutated = mc.mutate("M03_first_occurrence", REPEATED, None)
        self.assertEqual(kind, "mutated")
        self.assertEqual(mutated["answers"]["answer_start"], [2])
        self.assertEqual(verdicts(mutated), {"C": True, "B1": False, "B2": False})

    def test_first_occurrence_is_equivalent_for_a_unique_answer(self):
        self.assertEqual(mc.mutate("M03_first_occurrence", MULTI, None)[0], "equivalent")

    def test_answer_zone_mutants_hidden_by_normalisation(self):
        for name in ("M06_glued_answer", "M07_unlisted_case_change", "M09_stray_punct_in_answer"):
            kind, mutated = mc.mutate(name, REPEATED, None)
            self.assertEqual(kind, "mutated", name)
            self.assertEqual(verdicts(mutated), {"C": True, "B1": False, "B2": False}, name)

    def test_glued_answer_text(self):
        _, mutated = mc.mutate("M06_glued_answer", REPEATED, None)
        self.assertIn("1990 годурядом", mutated["context"])

    def test_every_mutant_is_detected_by_the_certificate_checker(self):
        for record, neighbour in ((REPEATED, "Где?"), (MULTI, "Где?")):
            for name in mc.MUTANTS:
                kind, mutated = mc.mutate(name, record, neighbour)
                if kind == "mutated":
                    self.assertTrue(verdicts(mutated)["C"], name)

    def test_applicability(self):
        self.assertEqual(mc.mutate("M04_drop_annotation", REPEATED, None)[0], "inapplicable")
        self.assertEqual(mc.mutate("M15_annotations_reversed", REPEATED, None)[0], "inapplicable")
        self.assertEqual(mc.mutate("M13_question_swapped", REPEATED, None)[0], "inapplicable")
        self.assertEqual(mc.mutate("M04_drop_annotation", MULTI, None)[0], "mutated")

    def test_comma_mutant_deletes_a_mapped_comma_outside_answers(self):
        _, mutated = mc.mutate("M14_comma_deleted_unlisted", MULTI, None)
        self.assertEqual(mutated["context"], CONTEXT.replace("завод,", "завод", 1))
        self.assertEqual(verdicts(mutated), {"C": True, "B1": False, "B2": False})

    def test_swapped_questions_are_cyclic_within_a_context(self):
        records = [synthetic("А б.", [("б", 2)], "Q1"), synthetic("В г.", [("г", 2)], "Q2"),
                   synthetic("А б.", [("А", 0)], "Q3")]
        self.assertEqual(mc.swapped_questions(records), ["Q3", None, "Q1"])


class SummaryTest(unittest.TestCase):
    def test_checker_is_the_frozen_one(self):
        self.assertEqual(mc.sha256_file(ROOT / "scripts/check_qa_export.py"), mc.CHECKER_SHA256)

    def test_supplementary_part_is_reproducible(self):
        first = mc.build_summary(include_main=False)
        self.assertEqual(first, mc.build_summary(include_main=False))
        if mc.OUTPUT.exists():
            saved = json.loads(mc.OUTPUT.read_text(encoding="utf-8"))
            self.assertEqual(saved["corpora"]["supplementary"], first["corpora"]["supplementary"])
            self.assertEqual(saved["code_sha256"], first["code_sha256"])
            self.assertEqual(saved["protocol"], first["protocol"])
            for name, (path, sha) in mc.MAIN.items():
                self.assertEqual(saved["inputs"][name], {"path": path, "sha256": sha})


if __name__ == "__main__":
    unittest.main()
