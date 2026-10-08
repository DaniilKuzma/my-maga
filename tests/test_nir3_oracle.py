"""Queries and signal of NIR-3 (PLAN_NIR3.md, Задача 11; nir3/signal.py, nir3/oracle.py).

The signal on synthetic windows; the oracle and the session on a fake model: cache, physical calls, logical count
(source not counted, repeats not counted, cache hits counted), budget stop, violations; on a real model the answers
with the signal equal predict() and an incorrect answer never has a negative margin.
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from nir2 import models
from nir3 import oracle, signal
from tests import needs

HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None


def ready(name):
    # the weights lie in .cache/, which a clone does not have: missing files are a skip, not FileNotFoundError
    return (HAS_TORCH and models.record_path(name).exists() and not needs.missing(*needs.weights(name))
            and not models.verify_files(name))


CONTEXT = "Пушкин родился в 1799 году в Москве"
# tokens: Пушкин | родился | в | 1799 | году | в | Москве ; sequence ids: [CLS] q [SEP] context [SEP]
OFFSETS = [(0, 0), (0, 0), (0, 0), (0, 6), (7, 14), (15, 16), (17, 21), (22, 26), (27, 28), (29, 35), (0, 0)]
SEQUENCE = [None, 0, None, 1, 1, 1, 1, 1, 1, 1, None]


def logits(start_at, end_at, high=5.0):
    starts, ends = [0.0] * len(OFFSETS), [0.0] * len(OFFSETS)
    for index, value in start_at.items():
        starts[index] = value
    for index, value in end_at.items():
        ends[index] = value
    return starts, ends


class SignalTest(unittest.TestCase):
    def test_gold_and_incorrect_competitor(self):
        # the model prefers "Москве" (tokens 9..9) to the gold "1799" (token 6)
        starts, ends = logits({6: 3.0, 9: 4.0}, {6: 3.0, 9: 4.0})
        part = signal.window_signal(starts, ends, SEQUENCE, OFFSETS, CONTEXT, [("1799", 17)], 1.0)
        self.assertEqual(part["gold"], 6.0)
        self.assertEqual(part["competitor"], 8.0)
        combined = signal.combine([part], abstains=False)
        self.assertEqual((combined["margin"], combined["abstain"]), (2.0, None))

    def test_correct_variant_is_not_a_competitor(self):
        # "1799 году" overlaps the gold with F1 = 0.67 < 0.8: incorrect; "в 1799" likewise; the gold itself is correct
        starts, ends = logits({6: 5.0, 5: 1.0}, {6: 5.0, 7: 1.0})
        part = signal.window_signal(starts, ends, SEQUENCE, OFFSETS, CONTEXT, [("1799", 17)], None)
        self.assertEqual(part["gold"], 10.0)
        self.assertLess(part["competitor"], 10.0)
        self.assertLess(signal.combine([part], False)["margin"], 0)

    def test_gold_span_covers_partial_tokens(self):
        starts, ends = logits({6: 2.0}, {7: 2.0})
        part = signal.window_signal(starts, ends, SEQUENCE, OFFSETS, CONTEXT, [("99 го", 19)], None)
        self.assertEqual(part["gold"], 4.0)  # tokens 6..7 cover the annotation

    def test_abstention_is_a_competitor_only_for_abstaining_models(self):
        parts = [{"gold": 6.0, "competitor": 2.0, "null": 9.0}, {"gold": None, "competitor": 3.0, "null": 7.0}]
        self.assertEqual(signal.combine(parts, abstains=True), {"gold": 6.0, "competitor": 7.0, "abstain": 7.0,
                                                              "margin": 1.0})
        self.assertEqual(signal.combine(parts, abstains=False)["margin"], -3.0)
        self.assertIsNone(signal.combine([{"gold": None, "competitor": 1.0, "null": None}], False)["margin"])


class FakeReader:
    """Answers "Москве" on every context that contains it, else the first word; the margin is the context length."""

    def __init__(self):
        self.pairs = 0

    def predict_with_signal(self, pairs, golds):
        self.pairs += len(pairs)
        result = []
        for (context, _), gold in zip(pairs, golds):
            text = "Москве" if "Москве" in context else context.split()[0]
            start = context.index(text)
            result.append(({"text": text, "start": start, "end": start + len(text), "score": 1.0, "empty": False},
                           {"gold": 1.0, "competitor": 1.0 + len(context) / 100, "abstain": None,
                            "margin": round(len(context) / 100, 4)}))
        return result


def row(context, answer="1799"):
    return {"context": context, "question": "Когда родился Пушкин?",
            "answers": {"text": [answer], "answer_start": [context.index(answer)]}}


IDENTITY = {"model": "fake", "revision": "0", "settings_sha256": "s", "signal": oracle.SIGNAL}


class OracleTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.reader = FakeReader()
        self.oracle = oracle.Oracle("fake", cache_dir=self.temp.name, reader=self.reader, identity=IDENTITY, chunk=2)

    def tearDown(self):
        self.temp.cleanup()

    def test_cache_and_physical_calls(self):
        a, b = row("1799 Пушкин"), row("Пушкин 1799")
        first = self.oracle.ask([a, b, a])
        self.assertEqual(self.reader.pairs, 2)
        self.assertEqual((self.oracle.calls, self.oracle.hits), (2, 1))
        self.assertEqual(first[0], first[2])
        self.assertTrue(first[0]["correct"])
        self.oracle.flush()
        again = oracle.Oracle("fake", cache_dir=self.temp.name, reader=FakeReader(), identity=IDENTITY)
        self.assertEqual(again.ask([b]), [first[1]])
        self.assertEqual(again.calls, 0)
        # the references are part of the key: the same text with another reference is another entry
        self.assertNotEqual(self.oracle.key(a), self.oracle.key(row("1799 Пушкин", "Пушкин")))

    def test_session_counts_distinct_states_and_stops_at_the_budget(self):
        source = row("1799 Пушкин")
        session = oracle.Session(self.oracle, source, budget=2)
        self.assertEqual(session.queries, 0)
        self.assertTrue(session.source_correct)
        moved = row("Пушкин 1799 в Москве")
        entry = session.query("s1", moved)
        self.assertTrue(session.violation(entry))
        session.query("s1", moved)
        self.assertEqual(session.queries, 1)
        session.query("s2", row("Пушкин 1799"))
        with self.assertRaises(oracle.BudgetExhausted):
            session.query("s3", row("1799 год Пушкин"))
        self.assertTrue(session.exhausted)
        self.assertEqual(session.order, ["s1", "s2"])
        # another session on the same oracle: its queries are logical queries although served from the cache
        calls = self.oracle.calls
        other = oracle.Session(self.oracle, source, budget=5)
        other.query("s1", moved)
        self.assertEqual((other.queries, self.oracle.calls), (1, calls))

    def test_query_many_truncates_at_the_budget(self):
        session = oracle.Session(self.oracle, row("1799 Пушкин"), budget=3)
        items = [(f"s{i}", row(f"Пушкин 1799 {i}" if i % 2 else f"{i} 1799 Пушкин")) for i in range(6)]
        result = session.query_many(items[:2])
        self.assertEqual([k for k, _ in result], ["s0", "s1"])
        result = session.query_many(items)
        self.assertEqual([k for k, _ in result], ["s0", "s1", "s2"])
        self.assertEqual(session.queries, 3)
        self.assertTrue(session.exhausted)
        self.assertEqual(session.queried_sha256(), oracle.digest(oracle.canonical(["s0", "s1", "s2"])))


class CacheDirectoryTest(unittest.TestCase):
    """PLAN_REVIEW_FIXES.md, Задача 5: the hash of the adapter code is a part of the directory of the oracle cache, not
    of the key; the directory of the former layout (the identity alone) is read only by its entry cache_legacy."""

    def test_directory_and_key(self):
        with tempfile.TemporaryDirectory() as temp:
            a = oracle.Oracle("fake", cache_dir=temp, reader=FakeReader(), identity=IDENTITY, adapter_sha256="a" * 64)
            b = oracle.Oracle("fake", cache_dir=temp, reader=FakeReader(), identity=IDENTITY, adapter_sha256="b" * 64)
            self.assertNotEqual(a.directory, b.directory)
            self.assertEqual(a.key(row("1799 Пушкин")), b.key(row("1799 Пушкин")))
            self.assertEqual(a.legacy_directory, b.legacy_directory)
            self.assertNotIn(a.directory, (a.legacy_directory,))

    def test_legacy_directory_only_by_its_entry(self):
        from nir2 import runner
        with tempfile.TemporaryDirectory() as temp:
            first = oracle.Oracle("fake", cache_dir=temp, reader=FakeReader(), identity=IDENTITY, chunk=1)
            first.ask([row("1799 Пушкин")])
            first.flush()
            first.directory.rename(first.legacy_directory)  # as the former layout wrote it
            _, hashes = runner.read_chunks(first.legacy_directory)
            entry = {runner.shown(first.legacy_directory): {"chunks": len(hashes),
                                                             "composition_sha256": runner.composition_sha256(hashes)}}
            unregistered = oracle.Oracle("fake", cache_dir=temp, reader=FakeReader(), identity=IDENTITY, legacy={})
            unregistered.ask([row("1799 Пушкин")])
            self.assertEqual((unregistered.calls, unregistered.legacy["status"]), (1, "no_entry"))
            registered = oracle.Oracle("fake", cache_dir=temp, reader=FakeReader(), identity=IDENTITY, legacy=entry)
            registered.ask([row("1799 Пушкин")])
            self.assertEqual((registered.calls, registered.legacy["status"]), (0, "read"))


# placed above CacheDirectoryTest by Задача 5 by mistake (found by the run on a clone, Задача 17)
@unittest.skipUnless(ready("mbert_squad1"), needs.reason(*needs.weights("mbert_squad1")) or "mBERT not downloaded")
class RealModelTest(unittest.TestCase):
    def test_signal_agrees_with_the_answers(self):
        from nir2 import oracle as nir2_oracle
        from nir3 import adapter
        lines = (Path(__file__).resolve().parents[1] / "data/sberquad_val_dev.jsonl").read_text(encoding="utf8").splitlines()
        rows = [json.loads(line) for line in lines]
        rows = [r for r in rows if r["context"][r["answers"]["answer_start"][0]:][:len(r["answers"]["text"][0])]
                == r["answers"]["text"][0]][:24]
        import torch
        reader = adapter.Reader("mbert_squad1", "cuda" if torch.cuda.is_available() else "cpu")
        pairs = [(r["context"], r["question"]) for r in rows]
        golds = [list(zip(r["answers"]["text"], r["answers"]["answer_start"])) for r in rows]
        plain = reader.predict(pairs)
        rich = reader.predict_with_signal(pairs, golds)
        for r, a, (b, sig) in zip(rows, plain, rich):
            self.assertEqual((a["text"], a["start"], a["end"]), (b["text"], b["start"], b["end"]))
            if not nir2_oracle.correct(*nir2_oracle.score(b["text"], r["answers"]["text"])) and sig["margin"] is not None:
                self.assertGreaterEqual(sig["margin"], 0)


if __name__ == "__main__":
    unittest.main()
