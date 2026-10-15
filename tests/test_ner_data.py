"""Data of the NER experiment (PLAN_NER.md, Задача 2; nir_ner/data.py; research/NER.md §2)."""
import json
from pathlib import Path
import tempfile
import unittest

from nir_ner import data, definitions
from tests import needs

# one document: a title paragraph, then a paragraph of five sentences; CRLF line ends
TEXT = ("Визит Путина\r\n\r\nПутин прибыл в Тверь. Встреча прошла в мэрии Москвы. Было холодно. "
        "Об этом сообщил Песков. Газпром молчит.")
SENTENCES = ["Визит Путина", "Путин прибыл в Тверь.", "Встреча прошла в мэрии Москвы.", "Было холодно.",
             "Об этом сообщил Песков.", "Газпром молчит."]
MENTIONS = [("Person", "Путина", 0), ("Person", "Путин", 1), ("Location", "Тверь", 1), ("Org", "мэрии Москвы", 2),
            ("Person", "Песков", 4), ("Org", "Газпром", 5), ("Project", "Визит", 0)]


def corpus(root, part="testset", name="book_7"):
    """One FactRuEval-like document (the format of tests/test_nir2_ner.py)."""
    folder = Path(root) / part
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.txt").write_bytes(TEXT.encode("utf-8"))
    text = TEXT.replace("\r\n", "\n")
    lines, position, starts, number = [], 0, [], 0
    for sentence in SENTENCES:
        position = text.index(sentence, position)
        starts.append(position)
        for word in sentence.replace(".", " .").split():
            at = text.index(word, position)
            lines.append(f"{number} {at} {len(word)} {word}")
            number, position = number + 1, at + len(word)
        lines.append("")
    (folder / f"{name}.tokens").write_bytes("\r\n".join(lines).encode("utf-8"))
    spans, objects = [], []
    for i, (kind, word, sentence) in enumerate(MENTIONS):
        at = text.index(word, starts[sentence])
        spans.append(f"{i} name {at} {len(word)} 0 1  # {word}")
        objects.append(f"{100 + i} {kind} {i} # {word}")
    (folder / f"{name}.spans").write_bytes("\r\n".join(spans).encode("utf-8"))
    (folder / f"{name}.objects").write_bytes("\r\n".join(objects).encode("utf-8"))


class WindowTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        corpus(directory.name)
        (Path(directory.name) / "testset/book_8.txt").write_bytes(b"no layers")
        self.docs, self.incomplete = data.documents(directory.name, "testset")

    def test_reading_normalizes_crlf_and_checks_every_token(self):
        self.assertEqual(self.incomplete, ["testset/book_8"])
        [document] = self.docs
        self.assertNotIn("\r", document["text"])
        self.assertEqual(document["token_mismatches"], 0)
        self.assertEqual(document["tokens"], sum(len(s.replace(".", " .").split()) for s in SENTENCES))
        self.assertEqual([document["text"][s:e] for s, e in document["sentences"]], SENTENCES)

    def test_a_paragraph_break_and_the_size_end_a_window(self):
        [document] = self.docs
        self.assertEqual(data.cut(document), [[0], [1, 2, 3, 4], [5]])
        self.assertEqual(data.cut(document, size=2), [[0], [1, 2], [3, 4], [5]])

    def test_an_excluded_sentence_is_left_out_and_breaks_the_window(self):
        [document] = self.docs
        excluded = {data.sentence_id("testset/book_7", 2)}
        self.assertEqual(data.cut(document, excluded), [[0], [1], [3, 4, 5]])
        rows, counts = data.windows(self.docs, excluded)
        self.assertEqual([r["id"] for r in rows], ["testset/book_7#0-0", "testset/book_7#1-1", "testset/book_7#3-5"])
        self.assertEqual(counts["sentences_excluded"], 1)
        self.assertNotIn("мэрии", " ".join(r["context"] for r in rows))

    def test_window_rows_are_generator_inputs_in_window_characters(self):
        rows, counts = data.windows(self.docs)
        self.assertEqual(counts["paragraph_breaks"], 1)
        self.assertEqual(counts["mentions_across_sentences"], 0)
        middle = rows[1]
        self.assertEqual(middle["sentence_ids"], [1, 2, 3, 4])
        self.assertEqual(middle["context"], " ".join(SENTENCES[1:5]))
        self.assertEqual([middle["context"][s:e] for s, e in middle["sentences"]], SENTENCES[1:5])
        self.assertEqual(middle["question"], data.ner.QUESTION)
        self.assertEqual([(e["type"], e["text"]) for e in middle["entities"]],
                         [("Person", "Путин"), ("Location", "Тверь"), ("Org", "мэрии Москвы"), ("Person", "Песков")])
        for row in rows:
            self.assertNotIn("\n", row["context"])
            for text, start in zip(row["answers"]["text"], row["answers"]["answer_start"]):
                self.assertEqual(row["context"][start:start + len(text)], text)
        # the title keeps its Project as an answer, as in the pilot; it has a gold PER, so the window is kept
        self.assertEqual([e["type"] for e in rows[0]["entities"]], ["Project", "Person"])

    def test_a_window_without_gold_is_dropped(self):
        [document] = self.docs
        document = dict(document, mentions=[m for m in document["mentions"] if m[1] < 5])  # only Project «Визит»
        rows, counts = data.windows([document])
        self.assertEqual(rows, [])
        self.assertEqual(counts["windows_without_gold"], 3)

    def test_counts(self):
        rows, raw = data.windows(self.docs)
        counts = data.counts_of(rows, self.docs, self.incomplete, raw)
        self.assertEqual(counts["windows_by_sentences"], {"1": 2, "2": 0, "3": 0, "4": 1})
        self.assertEqual(counts["sentences_in_windows"], 6)
        self.assertEqual(counts["gold_by_type"], {"LOC": 1, "ORG": 2, "PER": 3})
        # initial: «Путин» (sentence 1), «Газпром» (sentence 5); «Путина» in the title is not first («Визит» is)
        self.assertEqual(counts["initial_by_type"], {"ORG": 1, "PER": 1})
        self.assertEqual(counts["sentences_with_person_at_start"], 1)
        self.assertEqual(counts["mentions_by_corpus_type"]["Project"], 1)

    def test_overlap_and_split(self):
        rows, _ = data.windows(self.docs)
        self.assertEqual(data.overlap(self.docs, self.docs, rows, rows)["windows_by_text"], 3)
        with tempfile.TemporaryDirectory() as other:
            corpus(other, part="devset", name="book_9")
            docs, _ = data.documents(other, "devset")
        self.assertEqual(data.overlap(self.docs, docs, rows, rows)["documents_by_name"], 0)
        row = rows[1]
        agreeing = {"sentences": [{"start": s, "stop": e} for s, e in row["sentences"]]}
        merged = {"sentences": [{"start": 0, "stop": row["sentences"][1][1]}] + agreeing["sentences"][2:]}
        self.assertTrue(data.split_agrees(row, agreeing))
        self.assertFalse(data.split_agrees(row, merged))
        self.assertEqual(data.disagreeing(row, agreeing), [])
        self.assertEqual(data.disagreeing(row, merged), ["testset/book_7#1", "testset/book_7#2"])

    def test_disagreeing_sentences_are_excluded_until_the_splits_agree(self):
        class Parser:
            """Merges «Было холодно.» with the next sentence, as the parser merges direct speech."""
            def parse(self, text):
                bounds, start = [], 0
                for sentence in SENTENCES[1:] + SENTENCES[:1]:
                    at = text.find(sentence, start)
                    if at >= 0:
                        bounds.append([at, at + len(sentence)])
                        start = at + len(sentence)
                merged = [i for i, (s, e) in enumerate(bounds) if text[s:e] == "Было холодно."]
                if merged and merged[0] + 1 < len(bounds):
                    i = merged[0]
                    bounds[i:i + 2] = [[bounds[i][0], bounds[i + 1][1]]]
                return {"sentences": [{"start": s, "stop": e} for s, e in bounds]}
        rows, counts, split, history = data.agreeing_windows(self.docs, frozenset(), Parser())
        self.assertEqual(split, ["testset/book_7#3", "testset/book_7#4"])
        self.assertEqual(history, [[3, 2], [3, 0]])
        self.assertEqual([r["id"] for r in rows], ["testset/book_7#0-0", "testset/book_7#1-2", "testset/book_7#5-5"])
        self.assertEqual(counts["sentences_excluded"], 2)
        with self.assertRaises(ValueError):
            data.agreeing_windows(self.docs, frozenset(), Parser(), passes=1)


MANIFEST = needs.ROOT / "outputs/ner/data/manifest.json"


class CorpusTest(unittest.TestCase):
    """The windows of the real corpus are those of outputs/ner/data/ (in git)."""

    @classmethod
    def setUpClass(cls):
        needs.require(f"{needs.NER_CORPUS}/devset", f"{needs.NER_CORPUS}/testset")
        cls.manifest = json.loads(MANIFEST.read_text(encoding="utf8"))

    def test_rebuilt_windows_are_the_recorded_ones(self):
        from scripts import ner_eval
        pilot = frozenset(data.pilot_ids(ner_eval.PILOT_INPUT))
        self.assertEqual(self.manifest["rule"]["pilot"]["sha256"], data.digest(ner_eval.PILOT_INPUT.read_bytes()))
        for name, folder in data.PARTS.items():
            with self.subTest(part=name):
                docs, incomplete = data.documents(needs.ROOT / needs.NER_CORPUS, folder)
                split = self.manifest["counts"][name]["parser_split"]["sentences_excluded"]
                rows, raw = data.windows(docs, (pilot if name == "eval" else frozenset()) | frozenset(split))
                recorded = self.manifest["files"][name]
                self.assertEqual(data.digest(data.jsonl(rows).encode("utf-8")), recorded["sha256"])
                path = needs.ROOT / recorded["path"]
                self.assertEqual(data.digest(path.read_bytes()), recorded["sha256"])
                counts = data.counts_of(rows, docs, incomplete, raw)
                for field, value in counts.items():
                    self.assertEqual(self.manifest["counts"][name][field], value, field)
                self.assertEqual(counts["token_mismatches"], 0)
                for d in docs:
                    self.assertEqual(self.manifest["corpus_files_sha256"][d["name"]], d["files_sha256"])

    def test_pilot_is_out_of_eval_and_parts_do_not_overlap(self):
        pilot = set(self.manifest["rule"]["pilot"]["by_part"])
        self.assertEqual(pilot, {"devset", "testset"})
        counts = self.manifest["counts"]["eval"]
        self.assertEqual(counts["sentences_excluded_pilot"], self.manifest["rule"]["pilot"]["by_part"]["testset"])
        self.assertEqual(self.manifest["counts"]["dev"]["sentences_excluded_pilot"], 0)
        for part in ("dev", "eval"):
            split = self.manifest["counts"][part]["parser_split"]
            self.assertEqual(split["passes"][-1][1], 0)                       # the splits agree in the end
            self.assertEqual(self.manifest["counts"][part]["sentences_excluded"],
                             self.manifest["counts"][part]["sentences_excluded_pilot"] + len(split["sentences_excluded"]))
            self.assertEqual(split["variants"]["exclude_sentences"]["windows"], self.manifest["counts"][part]["windows"])
        rows = [json.loads(line) for line in (needs.ROOT / "outputs/ner/data/eval.jsonl").read_text(
            encoding="utf8").splitlines()]
        from scripts import ner_eval
        excluded = set(data.pilot_ids(ner_eval.PILOT_INPUT))
        for row in rows:
            for index in row["sentence_ids"]:
                self.assertNotIn(data.sentence_id(row["document"], index), excluded)
        overlap = self.manifest["overlap_dev_eval"]
        self.assertEqual((overlap["documents_by_name"], overlap["documents_by_text"], overlap["windows_by_text"]),
                         (0, 0, 0))
        for part in ("dev", "eval"):
            self.assertLessEqual(self.manifest["counts"][part]["windows_by_sentences"].keys(), {"1", "2", "3", "4"})
        self.assertEqual(definitions.WINDOW, 4)


if __name__ == "__main__":
    unittest.main()
