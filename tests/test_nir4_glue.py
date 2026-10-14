"""The glue of sentences in the segment a move crosses (THIRD_REVIEW.md, finding 13; research/method.md §21.5;
PLAN_NIR4_FINISH.md, Задача 6, with the decision of the user 14.10.2026).

The guard boundaries fires `sentence_glue` when the characters of sigma between the group and the place of insertion
hold end marks right before a word with a capital, without whitespace, the word before the marks longer than one letter.
«т. е.», «г. Москва», «А.С.Пушкин» are no glue. On E #13005 five of its six ALLOW tests are flagged: the three of
local_start and two more moves to the start of sigma across the glue (a third such move is local_start already); the sixth — a time group moved after the predicate
inside the second real sentence — does not cross the glue and is a negative control (the expectation «six of six» of the
plan was its mistake, not a miss of the guard).
"""
from __future__ import annotations

import importlib.util
import unittest

from nir4 import detectors
from nir4.detectors import boundaries

HAS_NATASHA = importlib.util.find_spec("natasha") is not None
E_CONTEXT = ("sberquad_train_free", 13005)  # = scripts/review2.py::E_CONTEXT


def sentence(text):
    return {"text": text, "start": 0}


class GluesTest(unittest.TestCase):
    def test_a_glue(self):
        self.assertEqual(boundaries.glues(sentence("Данные агентства РБК.Рейтинг банка выросли.")), [20])
        self.assertEqual(boundaries.glues(sentence("Он сказал...Потом ушёл.")), [9])
        self.assertEqual(boundaries.glues(sentence("Город растёт!Жители рады.")), [12])
        self.assertEqual(boundaries.glues({"text": "Город РБК.Рейтинг.", "start": 100}), [109])

    def test_no_glue(self):
        for text in ("Это, т. е. главное, верно.", "Он жил в г. Москва долго.", "Стихи А.С.Пушкин написал в 1830 году.",
                     "Город основан в 1147 г. В 1990 году он вырос.", "Цена 5.Пять рублей.", "Он ушёл. Потом пришёл.",
                     "Версия 2.0 вышла."):
            with self.subTest(text=text):
                self.assertEqual(boundaries.glues(sentence(text)), [])


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class MovesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from nir3 import moves as mv
        cls.mv, cls.parse = mv, mv.parser(disk=False)

    def flagged(self, text, answer):
        """{(family, position, destination): boundaries codes} of the moves of the text."""
        row = {"context": text, "question": "Что?", "answers": {"text": [answer], "answer_start": [text.index(answer)]}}
        parsed = self.parse.parse(text)
        return {(m["family"], m["position"], m["destination_original_offset"]):
                detectors.check_move(parsed, parsed, m, ("boundaries",))["boundaries"]
                for m in self.mv.enumerate_moves(row, self.parse)["moves"]}

    def test_controls_crossed_by_a_move(self):
        for text, answer in (("Об этом сообщил А.С.Пушкин в 1830 году.", "Пушкин"),
                             ("Иван жил в г. Москва в 1990 году.", "Иван"),
                             ("Это, т. е. договор, подписали в 1990 году.", "договор")):
            with self.subTest(text=text):
                found = self.flagged(text, answer)
                self.assertTrue(found)
                self.assertFalse(any("sentence_glue" in codes for codes in found.values()), found)

    def test_e_13005(self):
        """The six ALLOW tests of E #13005 (sentence 0 of the context; the scan of §32.12 matched them)."""
        from scripts import nir4_detectors as det, review2
        row = review2.nir2_rows(E_CONTEXT[0])[E_CONTEXT[1]]
        det.init_worker(())
        parsed = det.WORKER["parse"].parse(row["context"])
        allow = [m for m in review2.enumerated_moves(row) if m["decision"]["status"] == "ALLOW"
                 and m["sentence_index"] == 0]
        self.assertEqual(len(allow), 6)
        codes = {(m["family"], m["position"], m["destination_original_offset"], m["group"]["start"]):
                 detectors.check_move(parsed, parsed, m, ("boundaries",))["boundaries"] for m in allow}
        self.assertEqual(len(codes), 6)
        glued = {k for k, c in codes.items() if "sentence_glue" in c}
        local = {k for k, c in codes.items() if "local_start" in c}
        self.assertEqual(len(local), 3)
        self.assertEqual({k[1:3] for k in glued}, {("sentence_start", 0)})
        # three moves to the start of sigma cross the glue; one of them (the group right after the glue) was already
        # local_start, so the glue adds two flagged tests
        self.assertEqual((len(glued), len(glued - local)), (3, 2))
        flagged = {k for k, c in codes.items() if c}
        self.assertEqual(len(flagged), 5)
        # the negative control: the time group moved after the predicate inside the second real sentence
        [silent] = [k for k in codes if k not in flagged]
        self.assertEqual(silent[:2], ("time_group_move", "after_predicate_block"))


if __name__ == "__main__":
    unittest.main()
