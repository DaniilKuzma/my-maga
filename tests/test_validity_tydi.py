"""validity/tydi.py and the recorded corpus of Задача 4 (research/validity.md §11)."""
import json
import unittest

import validity
from scripts.audit_sberquad import digest
from validity import tydi

FOLDER = validity.ROOT / "outputs/validity/tydi"
DATA = validity.ROOT / "data/tydiqa_ru.jsonl"


def row(context, *answers, title="t", id="1"):
    return {"id": id, "title": title, "context": context, "question": "q",
            "answers": {"text": [a for a, _ in answers], "answer_start": [s for _, s in answers]}}


class RestoreTest(unittest.TestCase):
    def test_a_right_start_stays_even_if_the_text_repeats(self):
        fixed, moved = tydi.restore(row("год 1957 и 1957", ("1957", 11)))
        self.assertEqual((fixed["answers"]["answer_start"], moved), ([11], [0]))

    def test_a_shifted_start_gets_the_only_place(self):
        fixed, moved = tydi.restore(row("в октябре 1962 года", ("октябре 1962", 4)))
        self.assertEqual((fixed["answers"]["answer_start"], moved), ([2], [-2]))

    def test_no_single_place(self):
        for context, answer in (("1957 и 1957", "1957"), ("нет ответа", "1957"), ("ааа", "аа"), ("текст", "")):
            self.assertIsNone(tydi.restore(row(context, (answer, 3)))[0], context)

    def test_one_lost_answer_drops_the_question_and_equal_answers_are_one(self):
        self.assertIsNone(tydi.restore(row("а б в б", ("а", 0), ("б", 1)))[0])
        fixed, _ = tydi.restore(row("а б в", ("б", 2), ("б", 1), ("в", 4)))
        self.assertEqual(fixed["answers"], {"text": ["б", "в"], "answer_start": [2, 4]})


class OverlapTest(unittest.TestCase):
    text = " ".join(f"слово{i}" for i in range(40))

    def test_the_stress_marks_and_the_case_do_not_hide_a_copy(self):
        self.assertEqual(tydi.words("Кари\u0301бский КРИЗИС, 1962"), ["карибский", "кризис", "1962"])
        self.assertEqual(tydi.words("Ёлка й"), ["ёлка", "й"])

    def test_a_copy_a_part_and_another_text(self):
        part = " ".join(self.text.split()[10:25])
        half = " ".join(self.text.split()[:12] + [f"иное{i}" for i in range(60)])
        got = tydi.shared([self.text, part, half, "совсем другой текст из восьми слов вот тут"], [self.text])
        self.assertEqual((got[self.text][0], got[part][0]), (1, 1))
        self.assertAlmostEqual(got[half][0], 5 / 33)
        self.assertEqual(len(got), 3)

    def test_units(self):
        other = " ".join(f"иное{i}" for i in range(30))
        rows = [row(self.text, title="А"), row(self.text + " ещё", title="Б"), row(other, title="В"), row("короткий", title="В")]
        unit, joined = tydi.units(rows)
        self.assertEqual(joined, 1)
        self.assertEqual(unit[self.text], unit[self.text + " ещё"])
        self.assertEqual(unit[other], unit["короткий"])
        self.assertEqual(len(set(unit.values())), 2)


class CorpusTest(unittest.TestCase):
    def test_the_recorded_corpus(self):
        facts = json.loads((FOLDER / "corpus.json").read_text(encoding="utf-8"))
        data = DATA.read_bytes()
        self.assertEqual(digest(data), facts["corpus"]["sha256"])
        rows = [json.loads(line) for line in data.split(b"\n") if line]
        self.assertEqual((len(rows), len({r["id"] for r in rows})), (facts["corpus"]["questions"],) * 2)
        for r in rows:
            for t, s in zip(r["answers"]["text"], r["answers"]["answer_start"]):
                self.assertTrue(t and r["context"][s:s + len(t)] == t)
        units = json.loads((FOLDER / "units.json").read_text(encoding="utf-8"))
        self.assertEqual({digest(r["context"]) for r in rows}, set(units))
        self.assertEqual(len(set(units.values())), facts["corpus"]["units"])

    def test_no_shared_passage_with_the_training_part_of_the_control_model(self):
        read = lambda p: {" ".join(tydi.words(c)) for c in {json.loads(x)["context"] for x in p.read_bytes().split(b"\n") if x}}
        self.assertFalse(read(DATA) & read(validity.ROOT / "data/ctrl_train.jsonl"))


if __name__ == "__main__":
    unittest.main()
