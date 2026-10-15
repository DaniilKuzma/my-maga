"""Adapters of the NER models (PLAN_NER.md, Задача 3; nir_ner/models.py; research/NER.md §3)."""
import json
import unittest

from nir_ner import definitions, models
from tests import needs

TEXT = "Вчера Юрий Лужков, мэр Москвы, приехал в «Газпром»."


def tokens(text, pieces):
    """Offsets and word ids of whitespace words cut into the given pieces: [(word, [piece lengths])]."""
    offsets, words, position = [], [], 0
    for number, (word, lengths) in enumerate(pieces):
        start = text.index(word, position)
        at = start
        for length in lengths:
            offsets.append((at, at + length))
            words.append(number)
            at += length
        position = start + len(word)
    return offsets, words


class DecodeTest(unittest.TestCase):
    def test_entities_over_words_with_the_first_token_label(self):
        pieces = [("Вчера", [5]), ("Юрий", [2, 2]), ("Лужков,", [6, 1]), ("мэр", [3]), ("Москвы,", [6, 1]),
                  ("приехал", [7]), ("в", [1]), ("«Газпром».", [1, 7, 2])]
        offsets, words = tokens(TEXT, pieces)
        labels = ["O", "B-PER", "I-ORG", "I-PER", "O", "O", "B-LOC", "O", "O", "O", "B-ORG", "I-ORG", "O"]
        self.assertEqual(len(labels), len(offsets))
        spans = models.decode(TEXT, offsets, words, labels)
        self.assertEqual([(s["type"], TEXT[s["start"]:s["end"]]) for s in spans],
                         [("PER", "Юрий Лужков"), ("LOC", "Москвы"), ("ORG", "Газпром")])

    def test_bio_rules(self):
        text = "А Б В Г"
        offsets = [(0, 1), (2, 3), (4, 5), (6, 7)]
        words = [0, 1, 2, 3]
        decode = lambda labels: [(s["type"], text[s["start"]:s["end"]]) for s in models.decode(text, offsets, words, labels)]
        self.assertEqual(decode(["B-PER", "B-PER", "I-PER", "O"]), [("PER", "А"), ("PER", "Б В")])
        self.assertEqual(decode(["I-PER", "I-LOC", "I-LOC", "O"]), [("PER", "А"), ("LOC", "Б В")])  # I after another type
        self.assertEqual(decode(["PER", "PER", "O", "ORG"]), [("PER", "А Б"), ("ORG", "Г")])        # labels without prefix
        self.assertEqual(decode(["O"] * 4), [])
        self.assertEqual(models.split_label("S-LOC"), ("B", "LOC"))
        self.assertEqual(models.split_label("E-LOC"), ("I", "LOC"))

    def test_special_tokens_are_skipped_and_spans_trimmed(self):
        text = "«Тверь»"
        spans = models.decode(text, [(0, 0), (0, 7), (7, 7)], [None, 0, None], ["O", "B-LOC", "O"])
        self.assertEqual([(s["start"], s["end"]) for s in spans], [(1, 6)])
        self.assertIsNone(models.trim("«—»", 0, 3))
        self.assertEqual(models.trim(" В. Путин.", 0, 10), (1, 9))

    def test_offsets_are_checked(self):
        self.assertEqual(models.check_offsets("Тверь и", [(0, 5), (6, 7)]), 2)
        with self.assertRaises(models.OffsetError):  # a character left out
            models.check_offsets("Тверь и", [(0, 4), (6, 7)])
        with self.assertRaises(models.OffsetError):  # outside the text
            models.check_offsets("Тверь", [(0, 6)])
        with self.assertRaises(models.OffsetError):  # going back
            models.check_offsets("Тверь и", [(6, 7), (0, 5)])

    def test_central_window(self):
        # 10 tokens, windows [0, 6) and [4, 10): tokens 4 and 5 lie in both
        choice = models.central_choice(10, [(0, 6), (4, 10)])
        self.assertEqual(choice, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1])  # 4: 1 from the edge of w0, 0 of w1; 5: the reverse
        choice = models.central_choice(12, [(0, 8), (4, 12)])
        self.assertEqual(choice[4:8], [0, 0, 1, 1])


class DevCheckTest(unittest.TestCase):
    def test_quality_and_recall_by_position(self):
        from scripts import ner_eval
        context = "Путин прибыл в Тверь. Мэр Москвы молчит."
        row = {"id": "w", "context": context, "sentences": [[0, 21], [22, len(context)]],
               "entities": [{"type": "Person", "start": 0, "text": "Путин"},
                            {"type": "Location", "start": 15, "text": "Тверь"},
                            {"type": "Org", "start": 22, "text": "Мэр Москвы"}]}
        predicted = {"w": [("PER", 0, 5), ("LOC", 15, 20), ("LOC", 26, 32), ("ORG", 26, 32)]}
        soft = ner_eval.quality([row], predicted, "soft")
        self.assertEqual((soft["all"]["gold_found"], soft["all"]["predicted_matched"]), (3, 3))
        self.assertEqual((soft["all"]["recall"], soft["all"]["precision"]), (1.0, 0.75))
        strict = ner_eval.quality([row], predicted, "strict")
        self.assertEqual(strict["ORG"]["recall"], 0.0)
        self.assertEqual((strict["ORG"]["precision"], strict["ORG"]["f1"]), (0.0, 0.0))
        positions = ner_eval.recall_by_position([row], predicted, "soft")
        self.assertEqual(positions["PER"], {"initial": {"found": 1, "of": 1, "recall": 1.0}})
        self.assertEqual(positions["ORG"]["initial"]["of"], 1)
        self.assertEqual(positions["LOC"]["internal"]["found"], 1)


class RegistryTest(unittest.TestCase):
    def test_the_chosen_models(self):
        self.assertEqual(list(models.MODELS), ["natasha", "wikineural_mbert", "xlmr_large_wikiann", "rubert_collection3"])
        corpora = [s["corpus"] for s in models.MODELS.values()]
        self.assertEqual(len(set(corpora)), len(corpora))        # one model per training corpus
        for name, spec in models.MODELS.items():
            with self.subTest(model=name):
                self.assertTrue(set(spec["type_map"].values()) <= set(definitions.TYPES))
                if spec["kind"] == "transformer":
                    self.assertRegex(spec["revision"], r"^[0-9a-f]{40}$")
                    self.assertIn("model.safetensors", spec["files"])
                    self.assertEqual(spec["device"], "cuda")
                else:
                    self.assertEqual(spec["device"], "cpu")

    def test_records(self):
        candidates = json.loads((models.RECORDS / "candidates.json").read_text(encoding="utf8"))
        chosen = [c["id"] for c in candidates["candidates"] if c["decision"] == "admitted"]
        self.assertEqual(chosen, [models.MODELS[n]["hf_id"] for n in models.TRANSFORMERS])
        for name in models.MODELS:
            with self.subTest(model=name):
                record = models.record(name)
                self.assertEqual(record["name"], name)
                self.assertEqual(record["type_map"], models.MODELS[name]["type_map"])
                self.assertTrue(record["files_sha256"])


class NatashaTest(unittest.TestCase):
    def test_natasha_spans_in_window_characters(self):
        try:
            model = models.load("natasha")
        except ImportError as error:  # natasha is in requirements-lock.txt; never expected
            self.fail(error)
        text = "Мэр Москвы Сергей Собянин встретился с Путиным. Встреча прошла в Кремле."
        predicted = model.predict(text)
        for kind, start, end in predicted:
            self.assertIn(kind, definitions.TYPES)
            self.assertEqual(text[start:end].strip(), text[start:end])
        self.assertIn(("PER", text.index("Путиным"), text.index("Путиным") + 7), predicted)
        self.assertEqual(models.files_sha256("natasha"), models.record("natasha")["files_sha256"])


class TransformerTest(unittest.TestCase):
    """The real weights on the CPU (the GPU is not needed for this check)."""

    def test_each_transformer_on_a_window(self):
        text = "Мэр Москвы Сергей Собянин встретился с Путиным. Встреча прошла в Кремле."
        for name in models.TRANSFORMERS:
            with self.subTest(model=name):
                needs.require(*[f".cache/ner_models/{name}/{f}" for f in models.MODELS[name]["files"]])
                model = models.load(name, device="cpu")
                predicted = model.predict(text)
                self.assertTrue(any(k == "PER" and "Путин" in text[s:e] for k, s, e in predicted), predicted)
                self.assertEqual(model.predict(text), predicted)
                # a long text is cut into overlapping windows, every window is read: predictions in every third of
                # the text (how many names a model finds in a long repeated text is its behaviour, not checked here)
                long = " ".join([text] * 60)
                spans = model.predict(long)
                self.assertGreater(model.long_texts, 0)
                for third in range(3):
                    self.assertTrue(any(third * len(long) // 3 <= s < (third + 1) * len(long) // 3 for _, s, _ in spans))


if __name__ == "__main__":
    unittest.main()
