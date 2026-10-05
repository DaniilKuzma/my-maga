"""Coordinate/selection regressions and integrity checks, not semantic tests."""
import json
import random
import unittest

from razdel import tokenize, sentenize

from scripts.audit_sberquad import (
    ROOT, REVISION, attach_review, canonical, decisions, digest, initial_word_case, move_with_map,
    select_rows, source_disposition, temporal_group, transfer_answer, validate_answer,
)


def segments(text):
    return ([{"start": x.start, "stop": x.stop, "text": x.text, "pos": "NOUN"}
             for x in tokenize(text)],
            [{"start": x.start, "stop": x.stop} for x in sentenize(text)])


def check(text, answer, start):
    tokens, sentences = segments(text)
    return validate_answer(text, answer, start, tokens, sentences)


class InputChecks(unittest.TestCase):
    def test_negative_offset_never_uses_python_negative_slice(self):
        self.assertIn("invalid_bounds", check("Москва", "а", -1)["reasons"])

    def test_out_of_range(self):
        self.assertFalse(check("Москва", "Москва", 1)["bounds_valid"])

    def test_wrong_offset_is_not_repaired(self):
        result = check("В городе 461 мост.", "461", 0)
        self.assertEqual(result["status"], "DEFER")
        self.assertEqual(result["exact_occurrences"], 1)
        self.assertIn("text_mismatch", result["reasons"])

    def test_case_is_not_normalized(self):
        self.assertFalse(check("в городе", "В городе", 0)["exact_match"])

    def test_repeated_answer_uses_supplied_offset(self):
        text = "Москва и Москва."
        result = check(text, "Москва", text.rindex("Москва"))
        self.assertEqual(result["status"], "ELIGIBLE")
        self.assertEqual(result["exact_occurrences"], 2)

    def test_leading_and_trailing_spaces_are_preserved(self):
        result = check("Он увидел Москву вчера.", " Москву ", 9)
        self.assertEqual(result["status"], "ELIGIBLE")
        self.assertTrue(result["surrounding_whitespace"])

    def test_inside_word_and_left_boundary(self):
        for text, answer, offset in [("Воронежа", "Воронеж", 0), ("Воронеж", "оронеж", 1)]:
            with self.subTest(answer=answer):
                result = check(text, answer, offset)
                self.assertTrue(result["exact_match"])
                self.assertIn("inside_token", result["reasons"])

    def test_cross_sentence(self):
        result = check("Москва. Казань.", "Москва. Казань", 0)
        self.assertIn("not_single_sentence", result["reasons"])

    def test_empty_answer(self):
        self.assertIn("empty_answer", check("Москва", "", 0)["reasons"])


class CharacterTransfer(unittest.TestCase):
    def test_initial_time_group_before_predicate(self):
        text = "В 1900 году Макс Планк установил факт."
        tokens, _ = segments(text)
        tokens[0]["pos"] = "ADP"
        begin, end, dest = 0, len("В 1900 году"), text.index("установил")
        changed, mapping, casing = move_with_map(text, begin, end, dest, 0, tokens)
        self.assertEqual(changed, "Макс Планк в 1900 году установил факт.")
        result = transfer_answer(changed, mapping, 0, "В 1900 году")
        self.assertEqual(result["text"], "в 1900 году")
        self.assertEqual(result["start"], 11)
        self.assertTrue(casing)

    def test_repeated_answer_moves_selected_occurrence(self):
        text = "Лавуазье известен. Вместе с тем Лавуазье дал примеры."
        start = text.index("Вместе")
        tokens, _ = segments(text)
        tokens = [t for t in tokens if t["start"] >= start]
        begin = text.rindex("Лавуазье")
        changed, mapping, _ = move_with_map(text, begin, begin + 8, start, start, tokens)
        result = transfer_answer(changed, mapping, begin, "Лавуазье")
        self.assertEqual(result["start"], start)
        self.assertNotEqual(result["start"], changed.index("Лавуазье"))
        self.assertEqual(changed[:start], text[:start])

    def test_entire_answer_not_recovered_by_string_search(self):
        text = "Вчера цена была выше. Цена была выше."
        tokens, _ = segments(text)
        moved = move_with_map(text, 6, 10, 0, 0, tokens)
        result = transfer_answer(moved[0], moved[1], 6, "цена была выше")
        self.assertEqual(result["status"], "UNMAPPABLE")

    def test_boundary_whitespace_not_silently_trimmed(self):
        text = "Он увидел Москву вчера."
        tokens, _ = segments(text)
        changed, mapping, _ = move_with_map(text, 10, 16, 0, 0, tokens)
        self.assertEqual(transfer_answer(changed, mapping, 9, " Москву ")["status"], "UNMAPPABLE")

    def test_noop_and_adjacent_destination(self):
        text = "Вчера он пришёл."
        tokens, _ = segments(text)
        self.assertIsNone(move_with_map(text, 0, 5, 0, 0, tokens))
        self.assertIsNone(move_with_map(text, 0, 5, 6, 0, tokens))

    def test_proper_name_and_acronym_preserved(self):
        for text, pos in [("Москва встретила гостей.", "PROPN"), ("СССР принимал гостей.", "PROPN")]:
            tokens, _ = segments(text)
            tokens[0]["pos"] = pos
            begin = text.index("гостей")
            changed, _, _ = move_with_map(text, begin, begin + 6, 0, 0, tokens)
            self.assertIn(tokens[0]["text"], changed)


class SelectionAndReviews(unittest.TestCase):
    def test_selection_independent_of_source_order_numeric_id(self):
        rows = [{"context": "А", "id": "10"}, {"context": "А", "id": "2"},
                {"context": "Б", "id": "3"}, {"context": "В", "id": "1"}]
        expected, total = select_rows(rows, 3)
        random.Random(17).shuffle(rows)
        actual, _ = select_rows(rows, 3)
        self.assertEqual(expected, actual)
        self.assertEqual(total, 3)
        self.assertEqual(next(r for r in actual if r["context"] == "А")["id"], "2")

    def test_temporal_head_not_nested_year_in_recipient(self):
        words = [{"text": w} for w in ["Федеральному", "собранию", "1997", "года"]]
        self.assertFalse(temporal_group(words, words[1]))
        date = [{"text": w} for w in ["8", "января", "2016", "года"]]
        self.assertTrue(temporal_group(date, date[0]))

    def test_parser_agreement_does_not_override_common_rejection(self):
        result = decisions(["answer_transfer"], False, True)
        self.assertEqual(result["local"]["status"], "REJECT")

    def test_parser_disagreement_requires_review(self):
        result = decisions([], True, False)
        self.assertEqual(result["local"]["status"], "REVIEW")
        self.assertEqual(result["conservative"]["status"], "REJECT")

    def test_reviews_are_optional_but_not_fabricated(self):
        record = {"source": {"id": 1}, "candidates": [{}]}
        attach_review(record, {})
        self.assertEqual(record["analytical_review"]["status"], "PENDING")
        self.assertEqual(record["candidates"][0]["analytical_review"]["status"], "PENDING")

    def test_stale_review_rejected(self):
        record = {"source": {"id": 1}, "source_sha256": "new", "candidates": []}
        with self.assertRaisesRegex(ValueError, "Stale source"):
            attach_review(record, {"1": {"source_sha256": "old"}})

    def test_stale_candidate_review_rejected(self):
        record = {"source": {"id": 1}, "source_sha256": "source", "candidates": [
            {"family": "time_group_move", "context_sha256": "new"}]}
        reviews = {"1": {"source_sha256": "source", "candidates": {
            "time_group_move": {"context_sha256": "old"}}}}
        with self.assertRaisesRegex(ValueError, "Stale candidate"):
            attach_review(record, reviews)

    def test_source_semantic_deferral_separate_from_coordinates(self):
        record = {"input_check": {"status": "ELIGIBLE"}, "analytical_review": {"source_status": "REJECT"}}
        self.assertEqual(source_disposition(record), "DEFER_SEMANTICS")


@unittest.skipUnless((ROOT / "data/sberquad_pilot.jsonl").exists(), "Run corpus audit first")
class SavedCorpusIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = [json.loads(x) for x in (ROOT / "data/sberquad_pilot.jsonl").read_text(encoding="utf8").splitlines()]

    def test_all_50_sources_including_deferred(self):
        self.assertEqual(len(self.records), 50)
        self.assertEqual(len({r["source"]["context"] for r in self.records}), 50)
        self.assertEqual(sum(r["input_check"]["exact_match"] for r in self.records), 42)
        self.assertEqual(sum(r["input_check"]["status"] == "DEFER" for r in self.records), 9)

    def test_complete_reviews_and_hashes(self):
        # the script that made the records is the frozen one; after a documented post-freeze patch of it (PLAN_NIR4.md
        # Задача 8) the records keep the hash of the frozen file
        from scripts.main_experiment import MANIFEST, documented_patches
        script = digest((ROOT / "scripts/audit_sberquad.py").read_bytes())
        patch = documented_patches(json.loads(MANIFEST.read_text(encoding="utf8"))).get("scripts/audit_sberquad.py")
        if patch is not None and patch["patched_sha256"] == script:
            script = patch["frozen_sha256"]
        for record in self.records:
            self.assertEqual(record["source_sha256"], digest(canonical(record["source"])))
            self.assertEqual(record["provenance"]["script_sha256"], script)
            self.assertEqual(record["provenance"]["reviews_sha256"], digest((ROOT / "research/sberquad_reviews.json").read_bytes()))
            self.assertEqual(record["analytical_review"]["status"], "ASSISTANT_PRELIMINARY")
            self.assertFalse(record["analytical_review"]["independent"])
            for c in record["candidates"]:
                self.assertNotEqual(c["analytical_review"]["status"], "PENDING")
                self.assertEqual(c["context_sha256"], digest(c["context"]))
                self.assertEqual(c["analytical_review"]["context_sha256"], c["context_sha256"])

    def test_operation_reconstruction_and_unchanged_other_sentences(self):
        patched = 0
        for r in self.records:
            source = r["source"]["context"]
            for c in r["candidates"]:
                sent = r["parse"]["sentences"][r["input_check"]["sentence_index"]]
                tokens = [t for t in r["parse"]["tokens"] if t["id"] in sent["token_ids"]]
                moved = move_with_map(source, c["group"]["start"], c["group"]["end"],
                                      c["destination_original_offset"], sent["start"], tokens)
                self.assertIsNotNone(moved)
                text, mapping, _ = moved
                if text != c["context"]:
                    # the casing patch of PLAN_NIR4.md Задача 8 (research/method.md §17): the formerly initial word,
                    # tagged PROPN with only common readings, is lowered now; nothing else may differ
                    differing = [i for i, (a, b) in enumerate(zip(text, c["context"])) if a != b]
                    self.assertEqual((len(text), differing), (len(c["context"]), [mapping[tokens[0]["start"]]]))
                    self.assertEqual(initial_word_case(tokens[0]), (True, True))
                    patched += 1
                self.assertTrue(text.startswith(source[:sent["start"]]))
                self.assertTrue(text.endswith(source[sent["stop"]:]))
                answer = r["source"]["answers"]
                moved_answer = transfer_answer(text, mapping, answer["answer_start"][0], answer["text"][0])
                self.assertEqual({**moved_answer, "text": moved_answer.get("text", "").lower()},
                                 {**c["answer"], "text": c["answer"].get("text", "").lower()})
        self.assertLessEqual(patched, 1)  # «Писал» of the pilot corpus

    def test_pinned_source_records_preserved_exactly(self):
        cache = ROOT / f".cache/sberquad-audit/train-{REVISION}.parquet"
        if not cache.exists():
            self.skipTest("Pinned download not cached")
        import pyarrow.parquet as pq
        rows = pq.read_table(cache).to_pylist()
        selected, _ = select_rows(rows, 50)
        self.assertEqual([r["source"] for r in self.records], selected)

    def test_candidate_limit_noop_duplicates_and_audit_labels(self):
        for r in self.records:
            cs = r["candidates"]
            self.assertEqual(len(cs), len({c["family"] for c in cs}))
            self.assertEqual(len(cs), len({c["context_sha256"] for c in cs}))
            self.assertLessEqual(len(cs), 2)
            for c in cs:
                self.assertNotEqual(c["context"], r["source"]["context"])
                self.assertEqual(c["origin"], "automatic_exploratory_proposal_not_validated_test")


if __name__ == "__main__":
    unittest.main()
