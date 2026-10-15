"""Single-step tests of the NER experiment (PLAN_NER.md, Задача 4; nir_ner/suites.py; research/NER.md §4.5)."""
import importlib.util
import unittest
from unittest import mock

from nir_ner import definitions, suites
from scripts import check_qa_export, check_word_integrity

HAS_NATASHA = importlib.util.find_spec("natasha") is not None
CONTEXT = "Вчера в Москве Владимир Путин встретился с Виталием Мутко. Встреча прошла в Кремле."


def window():
    entities = []
    for kind, text in (("Location", "Москве"), ("Person", "Владимир Путин"), ("Person", "Виталием Мутко"),
                       ("Location", "Кремле")):
        entities.append({"type": kind, "start": CONTEXT.index(text), "text": text})
    first = CONTEXT.index(".") + 1
    return {"id": "devset/book_1#0-1", "document": "devset/book_1", "sentence_ids": [0, 1],
            "sentences": [[0, first], [first + 1, len(CONTEXT)]], "context": CONTEXT,
            "question": "Какие именованные сущности упомянуты в тексте?",
            "answers": {"text": [e["text"] for e in entities], "answer_start": [e["start"] for e in entities]},
            "entities": entities}


class MappedSentencesTest(unittest.TestCase):
    def test_sentences_follow_the_character_map(self):
        # «Аб вг. Де.» -> «Вг аб. Де.»: the first sentence is permuted inside, the second is shifted by nothing
        runs = [{"source_start": 0, "source_end": 2, "target_start": 3}, {"source_start": 3, "source_end": 5,
                                                                          "target_start": 0},
                {"source_start": 5, "source_end": 10, "target_start": 5}]
        self.assertEqual(suites.mapped_sentences([[0, 6], [7, 10]], {"runs": runs}), [[0, 6], [7, 10]])
        with self.assertRaises(suites.TransferFailure):
            suites.mapped_sentences([[0, 3], [3, 6]], {"runs": [{"source_start": 0, "source_end": 3, "target_start": 3},
                                                                 {"source_start": 3, "source_end": 6, "target_start": 0}]})


def fake_move(move_id, status, context, family="time_group_move", position="sentence_start", starts=None):
    row = window()
    starts = starts or row["answers"]["answer_start"]
    return {"move_id": move_id, "decision": {"status": status, "reason_codes": []}, "family": family,
            "position": position, "sentence_index": 0, "context": context,
            "answers": {"text": row["answers"]["text"], "answer_start": starts},
            "character_map": {"runs": [{"source_start": 0, "source_end": len(CONTEXT), "target_start": 0}]},
            "capitalization_changes": []}


class MergeTest(unittest.TestCase):
    """Moves with one key are one test with the best status (nir2/suite.py, research/NIR2.md §6.1)."""

    def build_of(self, moves, error=None):
        result = {"eligible": True, "reasons": [], "moves": moves}
        with mock.patch.object(suites.moves_, "enumerate_moves", lambda row, parse: result), \
                mock.patch.object(suites, "checked", lambda row, move, index: error(move) if error else None):
            return suites.window_tests(window(), parse=None)

    def test_merge_status_layers_and_checker_rules(self):
        same = CONTEXT  # the invariant needs the mentions at their places: the text is not changed here
        tests, counts = self.build_of([fake_move("b", "REJECT", same), fake_move("a", "ALLOW", same,
                                                                                family="argument_group_move")])
        [test] = tests
        self.assertEqual(test["status"], "ALLOW")
        self.assertEqual(test["layers"], ["ALLOW", "B"])
        self.assertEqual(test["primary"]["move_id"], "a")
        self.assertEqual([d["move_id"] for d in test["derivations"]], ["a", "b"])
        self.assertEqual(counts["moves_ALLOW"], 1)
        # a failing REJECT derivation drops the test; a failing ALLOW or DEFER move stops the build
        tests, counts = self.build_of([fake_move("b", "REJECT", same)], error=lambda move: "W1")
        self.assertEqual((tests, counts["moves_REJECT_checker_failed"]), ([], 1))
        for status in ("ALLOW", "DEFER"):
            with self.assertRaises(suites.CheckerFailure):
                self.build_of([fake_move("c", status, same)], error=lambda move: "W1")

    def test_a_lost_mention_stops_the_build(self):
        move = fake_move("d", "ALLOW", CONTEXT)
        move["answers"]["text"] = move["answers"]["text"][:-1] + ["Кремль"]  # a mention whose text changed
        with self.assertRaises(suites.TransferFailure):
            self.build_of([move])

    def test_unmapped_moves_are_not_tests(self):
        move = fake_move("e", "REJECT", CONTEXT)
        move["answers"] = None
        tests, counts = self.build_of([move])
        self.assertEqual((tests, counts["moves_REJECT_not_mapped"]), ([], 1))


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class RealMovesTest(unittest.TestCase):
    """The moves of nir3/moves.py on a synthetic window (parser without the disk cache: tests write no file)."""

    @classmethod
    def setUpClass(cls):
        from nir3 import moves
        cls.parse = moves.parser(disk=False)
        cls.tests, cls.summary = suites.build([window()], cls.parse)

    def test_every_test_carries_its_mentions_and_sentences(self):
        self.assertTrue(self.tests)
        row = window()
        for test in self.tests:
            self.assertEqual([e["type"] for e in test["entities"]], [e["type"] for e in row["entities"]])
            for entity in test["entities"]:
                self.assertEqual(test["context"][entity["start"]:entity["start"] + len(entity["text"])], entity["text"])
            self.assertEqual(len(test["sentences"]), 2)
            self.assertIn(test["invariant"], ("kept", "case"))
            self.assertEqual(test["layers"][-1], "B")
            mentions = definitions.gold(test["entities"])
            for _, start, end in mentions:  # every mention lies in one carried sentence
                definitions.sentence_of(test["sentences"], start, end)

    def test_allow_and_defer_tests_pass_both_checkers_again(self):
        from nir3 import moves
        generator = suites.generator_row(window())
        result = moves.enumerate_moves(generator, self.parse)
        checked = 0
        for index, move in enumerate(result["moves"]):
            if move["answers"] is not None and move["decision"]["status"] in ("ALLOW", "DEFER"):
                record = moves.export(generator, move, index)
                check_qa_export.validate(record)
                check_word_integrity.validate(record)
                checked += 1
        self.assertEqual(checked, self.summary["layers"]["ALLOW"]["tests"] + self.summary["layers"]["DEFER"]["tests"])


if __name__ == "__main__":
    unittest.main()
