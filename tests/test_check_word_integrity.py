"""The integrity of words (research/method.md §20; scripts/check_word_integrity.py; PLAN_SECOND_REVIEW.md, Задача 9).

The nine forgeries of SECOND_REVIEW.md §8 are built from a real export of the demonstration with a consistent character
map: each passes scripts/check_qa_export.py (the gap of the review) and fails the check of the integrity of words.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import subprocess
import sys
import unittest

from scripts import check_qa_export, check_word_integrity as words

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "outputs/generator/demo.allowed.jsonl"


def demo_records():
    return [json.loads(line) for line in DEMO.read_text(encoding="utf8").splitlines() if line.strip()]


def runs_of(mapping):
    """The compact runs of a {source: target} map."""
    runs = []
    for i in sorted(mapping):
        j = mapping[i]
        if runs and runs[-1]["source_end"] == i and runs[-1]["target_start"] + i - runs[-1]["source_start"] == j:
            runs[-1]["source_end"] = i + 1
        else:
            runs.append({"source_start": i, "source_end": i + 1, "target_start": j})
    return runs


def forge(record, text, mapping, inserted=(), deleted=(), family=None):
    """A qa_handoff record of the source of `record` with the new text and the {source: target} map, every other field
    made consistent: case changes, comma edits, answers and their annotations."""
    out = copy.deepcopy(record)
    source = record["source"]["context"]
    out["context"] = text
    out["character_map"] = {**record["character_map"], "runs": runs_of(mapping)}
    out["capitalization_changes"] = [{"source_index": i, "from": source[i], "to": text[j]}
                                     for i, j in sorted(mapping.items()) if text[j] != source[i]]
    edits = [{"change": "deleted", "source_index": i, "char": source[i]} for i in sorted(deleted)] + \
        [{"change": "inserted", "target_index": j, "char": text[j]} for j in sorted(inserted)]
    out.pop("punctuation_changes", None)
    if edits:
        out["punctuation_changes"] = edits
    starts = [mapping[s] for s in record["source"]["answers"]["answer_start"]]
    texts = record["source"]["answers"]["text"]
    out["answers"] = {"text": [text[s:s + len(t)] for s, t in zip(starts, texts)], "answer_start": starts}
    out["mapped_answers"] = [{**a, "text": text[s:s + len(t)], "start": s, "end": s + len(t)}
                             for a, s, t in zip(record["mapped_answers"], starts, texts)]
    if family:
        out["family"] = family
    return out


def transform(record, positions, text, inserted=()):
    """Compose the map of the export with a transformation of its text: positions {old index: new index} of the kept
    characters of the export text, `text` — the new text."""
    base = words.mapping_of(record["character_map"])
    mapping = {i: positions[j] for i, j in base.items() if j in positions}
    deleted = [e["source_index"] for e in record.get("punctuation_changes", []) if e["change"] == "deleted"]
    kept = [positions[e["target_index"]] for e in record.get("punctuation_changes", []) if e["change"] == "inserted"]
    return forge(record, text, mapping, inserted=list(inserted) + kept, deleted=deleted)


def answer_span(record):
    start = record["answers"]["answer_start"][0]
    return start, start + len(record["answers"]["text"][0])


def outside(record, i, margin=1):
    a, b = answer_span(record)
    return i < a - margin or i >= b + margin


def move_block(text, begin, end, at):
    """The text with [begin, end) moved to `at` (an index of the text without the block) and the map of positions."""
    rest = text[:begin] + text[end:]
    new = rest[:at] + text[begin:end] + rest[at:]

    def position(i):
        if begin <= i < end:
            return at + i - begin
        r = i if i < begin else i - (end - begin)
        return r if r < at else r + end - begin
    return new, {i: position(i) for i in range(len(text))}


class Forgeries:
    """The nine forgeries of SECOND_REVIEW.md §8 on one export (the rule each must break)."""

    def __init__(self, record):
        self.record = record

    def reversed_letters(self):
        text = list(self.record["context"])
        positions = {}
        for a, b in words.words(self.record["context"]):
            if all(outside(self.record, i, 0) for i in range(a, b)):
                for k in range(a, b):
                    positions[k] = a + b - 1 - k
        positions = {j: positions.get(j, j) for j in range(len(text))}
        new = [""] * len(text)
        for j, k in positions.items():
            new[k] = text[j]
        return transform(self.record, positions, "".join(new)), "W1"

    def glued(self):
        text = self.record["context"]
        drop = {j for j, ch in enumerate(text) if ch == " " and outside(self.record, j, 2)
                and j > 0 and text[j - 1].isalnum() and j + 1 < len(text) and text[j + 1].isalnum()}
        positions, new = {}, []
        for j, ch in enumerate(text):
            if j not in drop:
                positions[j] = len(new)
                new.append(ch)
        return transform(self.record, positions, "".join(new)), "W1"

    def split(self):
        text = self.record["context"]
        cut = {a + 2 for a, b in words.words(text) if b - a >= 4 and all(outside(self.record, i, 0)
                                                                          for i in range(a, b))}
        positions, new = {}, []
        for j, ch in enumerate(text):
            if j in cut:
                new.append(" ")
            positions[j] = len(new)
            new.append(ch)
        return transform(self.record, positions, "".join(new)), "W1"

    def upper_case(self):
        text = self.record["context"]
        new = "".join(ch.upper() if outside(self.record, j, 0) else ch for j, ch in enumerate(text))
        return transform(self.record, {j: j for j in range(len(text))}, new), "W2"

    def commas(self):
        text = self.record["context"]
        positions, new, inserted = {}, [], []
        for j, ch in enumerate(text):
            positions[j] = len(new)
            new.append(ch)
            if ch.isalnum() and j + 1 < len(text) and text[j + 1] == " " and outside(self.record, j, 1):
                inserted.append(len(new))
                new.append(",")
        return transform(self.record, positions, "".join(new), inserted), "W3"

    def unchanged(self):
        source = self.record["source"]["context"]
        return forge(self.record, source, {i: i for i in range(len(source))}), "W4"

    def shuffled(self):
        text = self.record["context"]
        a, b = answer_span(self.record)
        movable = [j for j in range(len(text)) if j < a - 1 or j > b]
        target = movable[:]
        random.Random(20261012).shuffle(target)
        positions = {j: j for j in range(len(text))}
        positions.update(dict(zip(movable, target)))
        new = [""] * len(text)
        for j, k in positions.items():
            new[k] = text[j]
        return transform(self.record, positions, "".join(new)), "W1"

    def inserted_inside_word(self, which):
        """A group of the source (a word and its space) moved two characters into another word (SECOND_REVIEW.md §8:
        «Мав 1990 году рия…»): the map is honest, a word of the source is broken."""
        source = self.record["source"]["context"]
        a = self.record["source"]["answers"]["answer_start"][0]
        b = a + len(self.record["source"]["answers"]["text"][0])
        group = [(x, y) for x, y in words.words(source)
                 if (y < a - 1 or x > b + 1) and y < len(source) and source[y] == " "][0]
        begin, end = group[0], group[1] + 1
        rest, shift = source[:begin] + source[end:], end - begin
        ra, rb = (a, b) if a < begin else (a - shift, b - shift)
        targets = [x for x, y in words.words(rest) if y - x >= 4 and (y < ra - 1 or x > rb + 1)]
        text, mapping = move_block(source, begin, end, targets[which] + 2)
        return forge(self.record, text, mapping, family=self.record.get("family")), "W1"

    def all(self):
        return {"reversed_letters": self.reversed_letters(), "glued": self.glued(), "split": self.split(),
                "upper_case": self.upper_case(), "commas": self.commas(), "unchanged": self.unchanged(),
                "shuffled": self.shuffled(), "inserted_inside_word_1": self.inserted_inside_word(0),
                "inserted_inside_word_2": self.inserted_inside_word(1)}


class RealExportsTest(unittest.TestCase):
    def test_the_exports_of_the_demonstration_pass(self):
        for path in sorted((ROOT / "outputs/generator").glob("*.allowed.jsonl")):
            if path.name == "holdout.allowed.jsonl":  # an export of the format before qa_handoff
                with self.assertRaisesRegex(ValueError, "unsupported export schema"):
                    words.consume(path)
                continue
            summary = words.consume(path)
            self.assertTrue(summary["word_integrity_passed"], (path.name, summary["first_failures"]))
            self.assertGreater(summary["records"], 0)

    def test_standalone_run(self):
        done = subprocess.run([sys.executable, "-I", "-S", str(ROOT / "scripts/check_word_integrity.py"), str(DEMO)],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(json.loads(done.stdout)["records"], len(demo_records()))


class ForgeriesTest(unittest.TestCase):
    """SECOND_REVIEW.md §8: every forgery passes scripts/check_qa_export.py and fails the integrity of words."""

    def test_nine_forgeries(self):
        record = max(demo_records(), key=lambda r: len(r["context"]))
        forged = Forgeries(record).all()
        self.assertEqual(len(forged), 9)
        for name, (fake, rule) in forged.items():
            with self.subTest(name):
                check_qa_export.validate(fake)  # consistent: the former checker passes it
                found = {r for r, _ in words.record_failures(fake)}
                self.assertIn(rule, found, name)
        self.assertEqual(words.record_failures(record), [])  # the real export itself passes

    def test_written_forgeries_fail_the_command(self):
        import tempfile
        record = max(demo_records(), key=lambda r: len(r["context"]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "forged.jsonl"
            path.write_text("".join(json.dumps(f, ensure_ascii=False) + "\n" for f, _ in Forgeries(record).all().values()),
                            encoding="utf-8")
            summary = words.consume(path)
        self.assertEqual((summary["records"], summary["records_failed"]), (9, 9))
        self.assertFalse(summary["word_integrity_passed"])


class RulesTest(unittest.TestCase):
    """research/method.md §20 on synthetic texts."""

    def certificate(self, before, after, mapping, case=(), punctuation=()):
        return {"character_map": {"runs": runs_of(mapping)},
                "capitalization_changes": [{"source_index": i, "from": before[i], "to": after[mapping[i]]} for i in case],
                **({"punctuation_changes": list(punctuation)} if punctuation else {})}

    def test_case_not_at_the_first_letter(self):
        before, after = "Иван жил.", "ИВан жил."
        self.assertEqual(words.certificate_failures(before, after, self.certificate(before, after, {i: i for i in range(9)},
                                                                                    case=[1]), ["time_group_move"]),
                         ["W2"])

    def test_commas(self):
        before, after = "Кроме того, Иван жил.", "Кроме того Иван жил."
        mapping = {i: i for i in range(10)} | {i: i - 1 for i in range(11, len(before))}
        deleted = [{"change": "deleted", "source_index": 10, "char": ","}]
        cert = self.certificate(before, after, mapping, punctuation=deleted)
        self.assertEqual(words.certificate_failures(before, after, cert, ["source_group_move"]), [])
        self.assertEqual(words.certificate_failures(before, after, cert, ["time_group_move"]), ["W3"])
        self.assertEqual(words.certificate_failures(before, after, cert, None), [])  # unknown family: one edit at most
        two = self.certificate(before, after, mapping, punctuation=deleted * 2)
        self.assertEqual(words.certificate_failures(before, after, two, ["source_group_move"]), ["W3"])
        self.assertEqual(words.certificate_failures(before, after, two, ["source_group_move", "source_group_move"]), [])

    def test_a_dropped_word(self):
        before, after = "Иван жил там.", "Иван жил ."
        mapping = {i: i for i in range(9)} | {12: 9}
        self.assertIn("W1", words.certificate_failures(before, after, self.certificate(before, after, mapping), None))

    def chain(self):
        context = "Иван жил в Твери в 1990 году долго."
        source = {"context": context, "answers": {"text": ["Иван"], "answer_start": [0]}}
        group = context.index("в 1990 году ")
        one, step1 = move_block(context, group, group + 12, context.index("в Твери"))  # before «в Твери»
        two, step2 = move_block(one, one.index("в 1990 году "), one.index("в 1990 году ") + 12, one.index("жил"))
        composite = {i: step2[step1[i]] for i in range(len(context))}
        moves = [{"step": k + 1, "family": "time_group_move", "move_id": str(k),
                  "step_certificate": {"character_map": {"runs": runs_of(m)}, "capitalization_changes": []}}
                 for k, m in enumerate((step1, step2))]
        return {"schema": "qa_handoff", "source": source, "context": two,
                "character_map": {"runs": runs_of(composite)}, "capitalization_changes": [],
                "chain": {"moves": moves}}

    def test_a_chain_step_by_step(self):
        record = self.chain()
        self.assertEqual(words.record_failures(record), [])
        texts = words.rebuild(record["source"]["context"], record["chain"]["moves"], record["context"])
        self.assertEqual(texts[-1], record["context"])
        broken = copy.deepcopy(record)
        broken["chain"]["moves"][0]["step_certificate"]["character_map"]["runs"] = \
            runs_of({i: i for i in range(len(record["source"]["context"]))})  # the first step claims nothing moved
        self.assertIn(("W0", "composite"), words.record_failures(broken))
        same = copy.deepcopy(record)
        same["chain"]["moves"][0]["step_certificate"]["character_map"]["runs"] = \
            runs_of({i: i for i in range(len(record["source"]["context"]))})
        same["chain"]["moves"][1]["step_certificate"]["character_map"]["runs"] = record["character_map"]["runs"]
        self.assertIn(("W4", "step 1"), words.record_failures(same))


class OneBlockTest(unittest.TestCase):
    """W5 (research/method.md §20.3; THIRD_REVIEW.md, finding 13): the words of the new text are those of the source
    with one contiguous block moved. A full reversal and a swap of two non-adjacent words have an honest map and keep
    every word whole (they pass W1–W4) and fail W5."""

    SOURCE = "Иван переехал в Москву в 1990 году."

    def permuted(self, order):
        """A one-step export of SOURCE with its words in `order`, joined by single spaces, the final dot kept."""
        spans = words.words(self.SOURCE)
        pieces, mapping, at = [], {}, 0
        for n, k in enumerate(order):
            a, b = spans[k]
            if n:
                pieces.append(" ")
                at += 1
            mapping.update({i: at + i - a for i in range(a, b)})
            pieces.append(self.SOURCE[a:b])
            at += b - a
        mapping[len(self.SOURCE) - 1] = at
        pieces.append(".")
        return {"schema": "qa_handoff", "source": {"context": self.SOURCE}, "context": "".join(pieces),
                "character_map": {"runs": runs_of(mapping)}, "capitalization_changes": [], "family": "time_group_move"}

    def rules(self, record):
        return {rule for rule, _ in words.record_failures(record)}

    def test_reversal_and_a_swap_of_two_words_are_refused(self):
        self.assertEqual(self.rules(self.permuted([6, 5, 4, 3, 2, 1, 0])), {"W5"})
        self.assertEqual(self.rules(self.permuted([0, 5, 2, 3, 4, 1, 6])), {"W5"})  # «переехал» and «1990» swapped

    def test_one_block_moved_passes(self):
        for order in ([4, 5, 6, 0, 1, 2, 3], [0, 1, 4, 5, 6, 2, 3], [1, 0, 2, 3, 4, 5, 6], [0, 2, 3, 4, 5, 6, 1]):
            with self.subTest(order=order):
                self.assertEqual(self.rules(self.permuted(order)), set())
        self.assertEqual(self.rules(self.permuted(list(range(7)))), {"W4"})  # unchanged: W4, not W5

    def test_the_order_of_the_words(self):
        self.assertTrue(words.one_block([2, 3, 0, 1]))
        self.assertTrue(words.one_block([0, 2, 3, 1]))
        self.assertFalse(words.one_block([3, 2, 1, 0]))
        self.assertFalse(words.one_block([0, 3, 2, 1, 4]))

    def test_not_on_the_composite_certificate_of_a_chain(self):
        record = self.permuted([6, 5, 4, 3, 2, 1, 0])
        certificate = {k: record[k] for k in ("character_map", "capitalization_changes")}
        self.assertIn("W5", words.certificate_failures(self.SOURCE, record["context"], certificate, None))
        self.assertNotIn("W5", words.certificate_failures(self.SOURCE, record["context"], certificate, None,
                                                         block=False))


if __name__ == "__main__":
    unittest.main()
