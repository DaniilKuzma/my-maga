"""The minimization of the pipeline with the re-derivation of R2 subchains by the current state (PLAN_NIR4.md,
Задача 14; nir4/minimize.py; research/method.md §19).

R1 is the minimization of NIR-3 itself; in R2 every subchain the rule of NIR-3 derives is derived alike, and only
subchains it could not derive may become applicable; the inapplicable subchains are listed with their reasons; on a
question of dev the rule by position derives a subchain the rule of NIR-3 could not; the saved measurement agrees with
its items.
"""
import importlib.util
import itertools
import json
import unittest

from nir3 import minimize as nir3_minimize, moves as mv, search
from nir4 import minimize as nir4_minimize
from nir4.pipeline import code_hashes
from scripts import nir4_detectors as det
from scripts import nir4_minimize as script
from scripts.audit_sberquad import digest

HAS_NATASHA = importlib.util.find_spec("natasha") is not None


def r2_space(row, index):
    parse = mv.parser(disk=False)
    space = search.Space(row, "sberquad_val_dev", index, "R2", "P-base", parse, [search.sentence_moves("P-base")],
                         cap=1000)
    space.traverse(3)
    return space


def states_of(space, limit=8):
    states = [s for layer in space.traverse(3)[1:3] for s in layer]
    return sorted(states, key=lambda s: digest(s.state_id))[:limit]


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class RederivationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = det.read_jsonl(det.DEV_FILE)
        cls.space = r2_space(rows[5], 5)  # a question of dev where the rule by position applies (method.md §19.2)

    def test_everything_the_rule_of_nir3_derives_is_derived_alike(self):
        derived_by_new = 0
        for state in states_of(self.space):
            chain_ = nir3_minimize.Chain(self.space, state)
            old = nir3_minimize.Minimizer(self.space, None, set())
            new = nir4_minimize.Minimizer(self.space, None, set())
            for size in range(1, chain_.length + 1):
                for sub in itertools.combinations(range(chain_.length), size):
                    a, b = old.build(chain_, list(sub)), new.build(chain_, list(sub))
                    if a is not None:
                        self.assertIsNotNone(b)
                        self.assertEqual(a.state_id, b.state_id)
                    elif b is not None:
                        derived_by_new += 1
                    else:
                        reason, move = new.reasons[(state.state_id, sub)]
                        self.assertIn(reason, nir4_minimize.REASONS)
                        self.assertIn(move, sub)
            self.assertLessEqual(set(new.rules), set(nir4_minimize.RULES))
        self.assertGreater(derived_by_new, 0)

    def test_the_rule_by_position(self):
        """Somewhere on this question a subchain is derived only through the rule by position."""
        found = False
        for state in states_of(self.space):
            chain_ = nir3_minimize.Chain(self.space, state)
            for size in range(1, chain_.length):
                for sub in itertools.combinations(range(chain_.length), size):
                    new = nir4_minimize.Minimizer(self.space, None, set())
                    old = nir3_minimize.Minimizer(self.space, None, set())
                    if new.build(chain_, list(sub)) is not None and old.build(chain_, list(sub)) is None:
                        self.assertGreater(new.rules["position"] + new.rules["anchor"], 0)
                        found = found or new.rules["position"] > 0
        self.assertTrue(found)

    def test_rederive_reasons(self):
        state = states_of(self.space)[0]
        chain_ = nir3_minimize.Chain(self.space, state)
        family, position, group, anchor = chain_.signatures[0]
        move, rule = nir4_minimize.rederive(self.space, self.space.root, (family, position, group, anchor))
        self.assertTrue(move is None or rule in nir4_minimize.RULES)
        missing, reason = nir4_minimize.rederive(self.space, self.space.root, (family, position, frozenset({-1}),
                                                                               anchor))
        self.assertIsNone(missing)
        self.assertEqual(reason, "no_group")


class FakeOracle:
    """Every state other than the source violates: the minimal chains are single moves."""

    def ask(self, rows):
        return [{"correct": False, "em": 0.0, "f1": 0.0,
                 "answer": {"text": "", "start": -1, "end": -1, "score": 0.0, "empty": True}} for _ in rows]


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class MinimizeRecordTest(unittest.TestCase):
    def test_record_lists_the_inapplicable_subchains(self):
        rows = det.read_jsonl(det.DEV_FILE)
        space = r2_space(rows[5], 5)
        for state in states_of(space, 3):
            result, export = nir4_minimize.Minimizer(space, FakeOracle(), set()).minimize(state)
            self.assertEqual(result["rederivation"], nir4_minimize.REDERIVATION)
            self.assertEqual(len(result["inapplicable_subchains"]), result["tests"]["not_derived"])
            self.assertEqual(sum(result["inapplicable_reasons"].values()), result["tests"]["not_derived"])
            self.assertEqual(result["class"], "single_step")
            self.assertEqual(export["chain"]["state_id"], result["minimal"]["state_id"])


class InteractionDocumentTest(unittest.TestCase):
    """outputs/nir4/minimize/interaction.json: made by the current code, its counts are those of its items."""

    @classmethod
    def setUpClass(cls):
        cls.document = json.loads((script.OUTPUT / "interaction.json").read_text(encoding="utf-8"))

    def test_code_and_counts(self):
        self.assertEqual(self.document["code"],
                         code_hashes(["nir3/minimize.py", "nir4/minimize.py", "scripts/nir4_minimize.py"]))
        self.assertEqual(script.counts_of(self.document["items"]), self.document["counts"])
        counts = self.document["counts"]
        self.assertEqual(counts["items"], 442)
        self.assertEqual((counts["nir3_item_fully_checked"], counts["nir3_item_fully_checked_sound"]), (234, 170))
        for path, sha in self.document["sources"].items():
            self.assertEqual(digest((script.ROOT / path).read_bytes()), sha)

    def test_r1_does_not_change(self):
        for item in self.document["items"]:
            if item["reproduced"] and item["origin"]["combo"].startswith("R1"):
                old, new = item["nir3_rule"], item["nir4_rule"]
                self.assertEqual((old["state_id"], old["class"], old["fully_checked"]),
                                 (new["state_id"], new["class"], new["fully_checked"]))
                self.assertEqual(new["inapplicable_subchains"], [])

    def test_no_texts(self):
        text = (script.OUTPUT / "interaction.json").read_text(encoding="utf-8")
        self.assertNotIn("context", text)
        self.assertNotIn("question", text)


if __name__ == "__main__":
    unittest.main()
