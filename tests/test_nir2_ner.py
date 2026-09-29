"""NER adapter of the generator (PLAN_NIR2.md, задачи 17–18; nir2/ner.py)."""
import json
from pathlib import Path
import tempfile
import unittest

from nir2 import ner

TEXT = "Мэр Москвы Юрий Лужков приехал.\r\nВ Твери холодно."


def corpus(root):
    """One FactRuEval-like document: CRLF text, tokens with a sentence break, spans and objects."""
    part = Path(root) / "devset"
    part.mkdir(parents=True)
    (part / "book_1.txt").write_bytes(TEXT.encode("utf-8"))
    text = TEXT.replace("\r\n", "\n")
    words, position = [], 0
    for word in ["Мэр", "Москвы", "Юрий", "Лужков", "приехал", "."]:
        position = text.index(word, position)
        words.append((word, position))
        position += len(word)
    second, position = [], text.index("\n")
    for word in ["В", "Твери", "холодно", "."]:
        position = text.index(word, position)
        second.append((word, position))
        position += len(word)
    tokens = "\r\n".join(f"{i} {s} {len(w)} {w}" for i, (w, s) in enumerate(words)) + "\r\n\r\n" + \
        "\r\n".join(f"{10 + i} {s} {len(w)} {w}" for i, (w, s) in enumerate(second)) + "\r\n"
    (part / "book_1.tokens").write_bytes(tokens.encode("utf-8"))
    spans = [("1", "loc_name", text.index("Москвы"), 6), ("2", "name", text.index("Юрий"), 4),
             ("3", "surname", text.index("Лужков"), 6), ("4", "loc_name", text.index("Твери"), 5)]
    (part / "book_1.spans").write_bytes("\r\n".join(f"{i} {t} {s} {n} 0 1  # x" for i, t, s, n in spans).encode())
    objects = ["10 LocOrg 1 # Москвы", "11 Person 3 2 # Лужков Юрий", "12 Location 4 # Твери", "13 Org 99 # lost"]
    (part / "book_1.objects").write_bytes("\r\n".join(objects).encode("utf-8"))


class AdapterTest(unittest.TestCase):
    def test_rows_of_a_document(self):
        with tempfile.TemporaryDirectory() as name:
            corpus(name)
            rows = list(ner.sentence_rows(name))
        self.assertEqual([r["id"] for r in rows], ["devset/book_1#0", "devset/book_1#1"])
        first = rows[0]
        self.assertEqual(first["context"], "Мэр Москвы Юрий Лужков приехал.")
        self.assertEqual(first["question"], ner.QUESTION)
        self.assertEqual([(e["type"], e["text"]) for e in first["entities"]],
                         [("LocOrg", "Москвы"), ("Person", "Юрий Лужков")])
        for text, start in zip(first["answers"]["text"], first["answers"]["answer_start"]):
            self.assertEqual(first["context"][start:start + len(text)], text)
        self.assertEqual(rows[1]["context"], "В Твери холодно.")
        self.assertEqual(rows[1]["answers"], {"text": ["Твери"], "answer_start": [2]})

    def test_selection_needs_two_mentions_and_is_deterministic(self):
        with tempfile.TemporaryDirectory() as name:
            corpus(name)
            rows = list(ner.sentence_rows(name))
        self.assertEqual([r["id"] for r in ner.select(rows, 10)], ["devset/book_1#0"])
        self.assertEqual(ner.select(rows, 10, minimum=1), ner.select(list(reversed(rows)), 10, minimum=1))

    def test_transfer_invariant(self):
        row = {"entities": [{"type": "LocOrg", "text": "Москвы"}, {"type": "Person", "text": "Юрий Лужков"}]}
        kept = [{"text": "Москвы", "start": 5}, {"text": "Юрий Лужков", "start": 0}]
        self.assertEqual(ner.transfer_check(row, kept)["status"], "kept")
        case = [{"text": "москвы", "start": 5}, {"text": "Юрий Лужков", "start": 0}]
        self.assertEqual(ner.transfer_check(row, case)["status"], "case")
        self.assertEqual(ner.transfer_check(row, kept[:1])["status"], "lost")
        swapped = [{"text": "Юрий Лужков", "start": 0}, {"text": "Москвы", "start": 5}]
        self.assertEqual(ner.transfer_check(row, swapped)["status"], "lost")


INPUT = ner.Path(__file__).resolve().parents[1] / "outputs/nir2/ner/input.jsonl"


@unittest.skipUnless(INPUT.exists(), "NER input not built (python scripts/nir2_ner.py input)")
class InputTest(unittest.TestCase):
    def test_rows_are_generator_inputs(self):
        rows = ner.load_jsonl(INPUT)
        self.assertEqual(len(rows), 300)
        self.assertEqual(len({r["id"] for r in rows}), 300)
        for row in rows:
            self.assertGreaterEqual(len(row["entities"]), 2)
            self.assertEqual(len(row["answers"]["text"]), len(row["entities"]))
            for entity, text, start in zip(row["entities"], row["answers"]["text"], row["answers"]["answer_start"]):
                self.assertEqual(row["context"][start:start + len(text)], text)
                self.assertEqual((entity["text"], entity["start"]), (text, start))
        manifest = json.loads((INPUT.parent / "manifest.json").read_text(encoding="utf8"))
        self.assertEqual(manifest["input_sha256"], ner.digest(INPUT.read_bytes()))
        self.assertIn("MIT", manifest["license"])


TRANSFER = INPUT.parent / "transfer.json"


@unittest.skipUnless(TRANSFER.exists(), "NER generator run not checked (python scripts/nir2_ner.py run)")
class TransferTest(unittest.TestCase):
    def test_every_allow_test_carries_every_entity(self):
        document = json.loads(TRANSFER.read_text(encoding="utf8"))
        self.assertTrue(document["checker"]["formal_checks_passed"])
        self.assertEqual(document["checker"]["records"], document["allow_tests"])
        self.assertEqual(document["candidates_by_status"]["ALLOW"], document["allow_tests"])
        self.assertEqual(sum(document["entity_invariant"].values()), document["allow_tests"])
        self.assertNotIn("lost", document["entity_invariant"])
        for exception in document["invariant_exceptions"]:
            self.assertEqual(exception["status"], "case")
            for before, after in exception["changed"]:
                self.assertEqual(before[1:], after[1:])      # only the first letter, by the position
        self.assertEqual(document["records"], 300)


if __name__ == "__main__":
    unittest.main()
