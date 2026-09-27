import unittest

from scripts.validate_admissibility import extend_decision, ordinary_reasons, structural_changes


def token(ident, text, start, head, rel, pos):
    return {"id": ident, "text": text, "start": start, "stop": start + len(text),
            "head_id": head, "rel": rel, "pos": pos, "feats": {}}


class StructuralComparison(unittest.TestCase):
    def test_reordering_and_case_do_not_break_token_identity(self):
        old = [token("1", "Он", 0, "2", "nsubj", "PRON"), token("2", "пришёл", 3, "0", "root", "VERB")]
        new = [token("a", "Пришёл", 0, "0", "root", "VERB"), token("b", "он", 7, "a", "nsubj", "PRON")]
        mapping = {0: 7, 1: 8, **{i: i-3 for i in range(3, 9)}}
        self.assertEqual(structural_changes(old, new, mapping), [])

    def test_same_word_with_changed_parent_is_detected(self):
        old = [token("1", "Он", 0, "2", "nsubj", "PRON"), token("2", "пришёл", 3, "0", "root", "VERB")]
        new = [dict(t) for t in old]
        new[0]["head_id"] = "0"
        changes = structural_changes(old, new, {i: i for i in range(9)})
        self.assertEqual(changes[0]["causes"], ["head"])

    def test_deletion_inside_token_is_not_an_alignment(self):
        old = [token("1", "пришёл", 0, "0", "root", "VERB")]
        new = [token("a", "пришёл", 0, "0", "root", "VERB")]
        result = structural_changes(old, new, {0: 0, 1: 1})
        self.assertIn("token_alignment", result[0]["causes"])

    def test_source_document_date_is_an_ordinary_guard(self):
        candidate = {"family": "time_group_move", "group": {"text": "от 17 марта", "parent_id": "v"}}
        self.assertEqual(ordinary_reasons({"tokens": []}, candidate), ["unsupported_time_from"])

    def test_coordinate_subjects_not_mistaken_for_two_direct_subjects(self):
        parsed = {"tokens": [token("a", "Анна", 0, "v", "nsubj", "PROPN"), token("b", "Иван", 7, "a", "conj", "PROPN")]}
        c = {"family": "argument_group_move", "group": {"text": "Анна и Иван", "parent_id": "v"}}
        self.assertEqual(ordinary_reasons(parsed, c), [])
        parsed["tokens"][1].update(head_id="v", rel="nsubj")
        self.assertEqual(ordinary_reasons(parsed, c), ["multiple_direct_subjects"])

    def test_disagreement_abstains_and_cannot_undo_ordinary_rejection(self):
        self.assertEqual(extend_decision({"status": "ELIGIBLE", "reasons": []}, [], True)["status"], "REVIEW")
        self.assertEqual(extend_decision({"status": "REJECT", "reasons": ["answer_transfer"]}, [], True)["status"], "REJECT")


if __name__ == "__main__":
    unittest.main()
