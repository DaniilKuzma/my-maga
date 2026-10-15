"""Chains of the NER experiment (PLAN_NER.md, Задача 9; nir_ner/chain_oracle.py, nir_ner/chains.py): the search and the
minimization of NIR-3, unchanged, with the oracle by entities."""
import importlib.util
import tempfile
import unittest

from nir_ner import chains, runner
from nir_ner.chain_oracle import ChainOracle

HAS_NATASHA = importlib.util.find_spec("natasha") is not None
FIRST = "Вчера в Москве Владимир Путин встретился с Виталием Мутко."
SECOND = "Сегодня в Твери Дмитрий Медведев открыл завод."
CONTEXT = f"{FIRST} {SECOND}"
NAMES = (("Location", "LOC", "Москве"), ("Person", "PER", "Владимир Путин"), ("Person", "PER", "Виталием Мутко"),
         ("Location", "LOC", "Твери"), ("Person", "PER", "Дмитрий Медведев"))
IDENTITY = {"model": "stub", "version": "1", "settings_sha256": "s", "files_sha256": "f"}


def window():
    entities = [{"type": kind, "start": CONTEXT.index(text), "text": text} for kind, _, text in NAMES]
    return {"id": "devset/book_1#0-1", "document": "devset/book_1", "sentence_ids": [0, 1],
            "sentences": [[0, len(FIRST)], [len(FIRST) + 1, len(CONTEXT)]], "context": CONTEXT,
            "question": "Какие именованные сущности упомянуты в тексте?",
            "answers": {"text": [e["text"] for e in entities], "answer_start": [e["start"] for e in entities]},
            "entities": entities}


class Stub:
    """Finds every name by its text; with `interaction`, misses «Дмитрий Медведев» once both sentences are changed;
    with `single`, misses «Владимир Путин» at the start of a text."""

    def __init__(self, interaction=False, single=False):
        self.interaction, self.single, self.calls = interaction, single, 0

    def predict(self, text):
        self.calls += 1
        both = FIRST not in text and SECOND not in text
        result = []
        for _, kind, name in NAMES:
            if self.interaction and both and name == "Дмитрий Медведев":
                continue
            start = text.find(name)
            if self.single and name == "Владимир Путин" and start == 0:
                continue
            if start >= 0:
                result.append((kind, start, start + len(name)))
        return result


class OracleTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name

    def oracle(self, model):
        return ChainOracle("stub", IDENTITY, window(), lambda: model, runner.Cache("stub", IDENTITY, self.directory))

    def test_entries(self):
        oracle = self.oracle(Stub(single=True))
        w = window()
        source = oracle.ask([{"context": w["context"], "question": w["question"], "answers": w["answers"]}])[0]
        self.assertTrue(source["correct"])            # mentions are found on the window: the search goes on
        self.assertTrue(source["ner"]["source"])
        moved = "Владимир Путин вчера в Москве встретился с Виталием Мутко. " + SECOND
        starts = [moved.index(t) for _, _, t in NAMES]
        state = oracle.ask([{"context": moved, "question": w["question"],
                             "answers": {"text": [t for _, _, t in NAMES], "answer_start": starts}}])[0]
        self.assertFalse(state["correct"])            # «Владимир Путин» at the start is lost
        self.assertEqual(state["ner"]["violated"], [1])
        self.assertEqual((state["em"], state["answer"]["empty"], state["signal"]["margin"]), (None, True, None))
        self.assertEqual(oracle.identity, {"model": "stub", "revision": "1", "settings_sha256": "s"})

    def test_nothing_found_on_the_window_is_not_correct(self):
        class Blind:
            def predict(self, text):
                return []
        w = window()
        entry = self.oracle(Blind()).ask([{"context": w["context"], "question": w["question"], "answers": w["answers"]}])
        self.assertFalse(entry[0]["correct"])


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class SearchTest(unittest.TestCase):
    """nir3.search.run and nir3.minimize on a two-sentence window (parser without the disk cache: no file written)."""

    @classmethod
    def setUpClass(cls):
        from nir3 import moves
        cls.parse = moves.parser(disk=False)

    def run_window(self, model):
        with tempfile.TemporaryDirectory() as directory:
            oracle = ChainOracle("stub", IDENTITY, window(), lambda: model, runner.Cache("stub", IDENTITY, directory))
            return chains.run_window(window(), 0, "ner_test", self.parse, {"stub": oracle}, budgets=(16, 64))

    def test_an_interaction_is_found_only_by_chains_and_is_minimal(self):
        searches, minimizations, space = self.run_window(Stub(interaction=True))
        self.assertEqual(space["depth"], 2)
        self.assertGreater(space["layers"][1], 0)
        by = {(r["strategy"], r["budget"]): r for r in searches}
        self.assertEqual(by[("S0", 64)]["violations"], [])         # every single step is clean
        s2 = by[("S2", 64)]
        self.assertTrue(s2["violations"])
        self.assertEqual({v["depth"] for v in s2["violations"]}, {2})
        self.assertEqual(s2["violations"][0]["violated"], [{"type": "PER", "transition": "internal"}])
        self.assertNotIn("prediction", s2["violations"][0])        # the QA placeholders are dropped
        self.assertNotIn("source_prediction", s2)
        found = [m for m in minimizations if (m["strategy"], m["budget"]) == ("S2", 64)]
        self.assertTrue(found)
        for m in found:
            self.assertEqual((m["minimal"]["length"], m["class"], m["fully_checked"]), (2, "interaction", True))
            self.assertTrue(m["recertified"])

    def test_a_single_step_violation_minimizes_to_one_move(self):
        searches, minimizations, _ = self.run_window(Stub(single=True))
        by = {(r["strategy"], r["budget"]): r for r in searches}
        self.assertTrue(by[("S0", 16)]["violations"])
        self.assertEqual(by[("S0", 16)]["violations"][0]["violated"], [{"type": "PER", "transition": "internal->initial"}])
        self.assertTrue(all(m["minimal"]["length"] == 1 and m["class"] == "single_step" for m in minimizations))
        summary = chains.summarize(searches, minimizations, [_])
        self.assertEqual(summary["searches"]["stub|S0|16"]["windows_with_violation"], 1)


if __name__ == "__main__":
    unittest.main()
