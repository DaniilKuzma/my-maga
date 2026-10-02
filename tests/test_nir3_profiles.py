"""Admissibility profiles and space sizes of NIR-3 (PLAN_NIR3.md, Задача 10; nir3/profiles.py, scripts/nir3_spaces.py).

Counting formulas; P-strict equals the generator with --parser-check subtree and --locality boundary on the sentence
of the first annotation; the profile of a move must be the profile of the state; the saved dev counts are
consistent with each other and with the moves of Задача 8.
"""
import copy
import importlib.util
import json
import math
import unittest

from nir3 import chain, profiles
from nir3 import moves as mv
from scripts import nir3_spaces as spaces

HAS_PARSERS = (importlib.util.find_spec("natasha") is not None
               and importlib.util.find_spec("ufal") is not None)
SAVED = spaces.OUTPUT / "dev.json"
MOVES = spaces.ROOT / "outputs/nir3/moves/dev.json"


class FormulaTest(unittest.TestCase):
    def test_elementary_symmetric_polynomials(self):
        self.assertEqual(spaces.elementary([2, 1, 3], 3), [1, 6, 11, 6])
        self.assertEqual(spaces.elementary([], 2), [1, 0, 0])
        self.assertEqual(spaces.elementary([5], 2), [1, 5, 0])

    def test_naive_sets_and_sequences(self):
        sets, sequences = spaces.naive([2, 1, 3], 3)
        self.assertEqual(sets, [6, 17, 23])
        self.assertEqual(sequences, [6, 6 + 2 * 11, 6 + 2 * 11 + 6 * 6])
        # one move per sentence: sequences of length k are k! orders of each set
        counts = [1, 1, 1, 1]
        sets, sequences = spaces.naive(counts, 4)
        self.assertEqual(sequences[-1] - sequences[-2], math.factorial(4))

    def test_unknown_profile(self):
        with self.assertRaises(ValueError):
            profiles.apply({"moves": []}, {}, None, "P-other")


@unittest.skipUnless(HAS_PARSERS, "natasha or ufal.udpipe not installed")
class ProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parse, cls.second = mv.parser(), profiles.SecondParser()
        cls.rows = spaces.rows_of(spaces.DEV)[:40]

    def test_p_strict_equals_the_generator_with_both_conditions(self):
        from nir1.ext.locality import LocalityGenerator
        generator = LocalityGenerator(parser=self.parse, parser_check="subtree", candidates="all", positions="clause",
                                      families=mv.CONFIG["families"], locality="boundary")
        compared = 0
        for row in self.rows:
            record = generator.generate(row)
            result = mv.enumerate_moves(row, self.parse)
            if not result["eligible"]:
                continue
            profiles.apply(result, row, self.parse, "P-strict", self.second)
            ours = [m for m in result["moves"] if m["sentence_index"] == record["input_check"]["sentence_index"]]
            self.assertEqual([m["profile_status"] for m in ours], [c["decision"]["status"] for c in record["candidates"]])
            compared += len(ours)
        self.assertGreater(compared, 50)

    def test_strict_admits_a_subset_of_base(self):
        for row in self.rows:
            result = mv.enumerate_moves(row, self.parse)
            if not result["eligible"]:
                continue
            base = copy.deepcopy(result)
            profiles.apply(base, row, self.parse, "P-base")
            profiles.apply(result, row, self.parse, "P-strict", self.second)
            self.assertTrue({m["move_id"] for m in profiles.admitted(result["moves"])}
                            <= {m["move_id"] for m in profiles.admitted(base["moves"])})
            for move in base["moves"]:
                self.assertEqual(move["profile_status"], move["decision"]["status"])
                self.assertIsNone(move["profile_checks"])

    def test_move_profile_must_match_the_state(self):
        row = next(r for r in self.rows if profiles.admitted(
            profiles.apply(mv.enumerate_moves(r, self.parse), r, self.parse, "P-base")))
        result = mv.enumerate_moves(row, self.parse)
        profiles.apply(result, row, self.parse, "P-base")
        move = profiles.admitted(result["moves"])[0]
        strict = chain.State.initial(row, "dev", 0, "R1", "P-strict")
        with self.assertRaises(chain.ChainError):
            chain.apply_r1(strict, move)
        state = chain.apply_r1(chain.State.initial(row, "dev", 0, "R1", "P-base"), move)
        self.assertEqual(state.moves[0]["status"], "ALLOW")


@unittest.skipUnless(SAVED.exists() and MOVES.exists(), "run scripts/nir3_moves.py dev and scripts/nir3_spaces.py dev")
class SavedSpacesTest(unittest.TestCase):
    def test_consistent_counts(self):
        document = json.loads(SAVED.read_text(encoding="utf8"))
        moves = json.loads(MOVES.read_text(encoding="utf8"))
        base, strict = document["profiles"]["P-base"], document["profiles"]["P-strict"]
        allow = moves["totals"]["answer_sentence"]["allow"] + moves["totals"]["other"]["allow"]
        mapped = (moves["totals"]["answer_sentence"]["moves"] + moves["totals"]["other"]["moves"]
                  - sum(c.get("not_exportable", 0) for c in moves["checker"].values()))
        self.assertEqual(base["R1"]["sets"]["1"]["total"], allow)
        self.assertEqual(base["R1"]["all_sets"]["1"]["total"], mapped)
        for profile in (base, strict):
            r1 = profile["R1"]
            for depth in ("1", "2", "3", "4"):
                self.assertLessEqual(r1["states"][depth]["total"], r1["sets"][depth]["total"])
                self.assertLessEqual(r1["sets"][depth]["total"], r1["sequences"][depth]["total"])
                self.assertLessEqual(r1["sequences"][depth]["total"], r1["all_sequences"][depth]["total"])
            r2 = profile["R2"]
            self.assertLessEqual(r2["states"]["1"]["total"], r2["states"]["3"]["total"])
            self.assertLessEqual(r2["states"]["3"]["total"], r2["sequences"]["3"]["total"])
            self.assertEqual(r2["states"]["1"]["total"], r1["states"]["1"]["total"])
        for depth in ("1", "2", "3"):
            self.assertLessEqual(strict["R1"]["states"][depth]["total"], base["R1"]["states"][depth]["total"])
            self.assertLessEqual(strict["R2"]["states"][depth]["total"], base["R2"]["states"][depth]["total"])


if __name__ == "__main__":
    unittest.main()
