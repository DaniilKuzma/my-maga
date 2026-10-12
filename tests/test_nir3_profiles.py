"""Admissibility profiles and space sizes of NIR-3 (PLAN_NIR3.md, задачи 10 и 14а; nir3/profiles.py,
scripts/nir3_spaces.py).

Counting formulas; P-strict equals the generator with --parser-check subtree and --locality boundary on the sentence
of the first annotation; the profile of a move must be the profile of the state; the saved dev counts are
consistent with each other and with the moves of Задача 8. P-wide (Задача 14а): P-base ⊆ P-wide; P-wide admits
exactly the generator ALLOW and DEFER with mapped answers and a passing single-step record; the decision of the
generator is kept in the record of a step; the space of P-base lies in the space of P-wide; the saved dev checks. The
integrity of words in the same branch (PLAN_SECOND_REVIEW.md, Задача 10).
"""
from collections import Counter
import copy
import importlib.util
import json
import math
import unittest

from nir3 import chain, profiles, search
from nir3 import moves as mv
from scripts import check_qa_export
from scripts import check_word_integrity as words
from scripts import nir3_spaces as spaces
from tests import needs

HAS_PARSERS = (importlib.util.find_spec("natasha") is not None
               and importlib.util.find_spec("ufal") is not None)
SAVED = spaces.OUTPUT / "dev.json"
SAVED_WIDE = spaces.OUTPUT / "wide_dev.json"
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

    def test_chain_knows_every_profile(self):
        self.assertEqual(chain.PROFILES, profiles.PROFILES)


@unittest.skipUnless(HAS_PARSERS, "natasha or ufal.udpipe not installed")
@needs.udpipe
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


@unittest.skipUnless(importlib.util.find_spec("natasha") is not None, "natasha not installed")
class WideTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parse = mv.parser()
        cls.rows = spaces.rows_of(spaces.DEV)[:40]

    def test_wide_admits_generator_allow_and_defer(self):
        admitted = Counter()
        for row in self.rows:
            result = mv.enumerate_moves(row, self.parse)
            if not result["eligible"]:
                continue
            base, wide = copy.deepcopy(result), copy.deepcopy(result)
            profiles.apply(base, row, self.parse, "P-base")
            profiles.apply(wide, row, self.parse, "P-wide")
            self.assertTrue({m["move_id"] for m in profiles.admitted(base["moves"])}
                            <= {m["move_id"] for m in profiles.admitted(wide["moves"])})
            for move in wide["moves"]:
                generator = move["decision"]["status"]
                expected = generator in ("ALLOW", "DEFER") and move["answers"] is not None
                if expected:
                    check_qa_export.validate(mv.export(row, move))
                self.assertEqual(move["profile_status"], "ALLOW" if expected else "REJECT")
                self.assertEqual(move["profile_checks"]["answers_mapped"], move["answers"] is not None)
                admitted[generator] += move["profile_status"] == "ALLOW"
        self.assertGreater(admitted["DEFER"], 10)
        self.assertEqual(admitted["REJECT"], 0)

    def test_word_integrity_refuses_a_wide_move(self):
        """PLAN_SECOND_REVIEW.md, Задача 10: beside scripts/check_qa_export.py (moves ALLOW and DEFER) the integrity of
        words (scripts/check_word_integrity.py); a move whose record passes the checker of the annotation but breaks a
        word rule (W2: the letters outside the answer upper-cased, the changes listed) is refused like a checker
        failure."""
        from tests.test_check_word_integrity import Forgeries
        for row in self.rows:
            result = mv.enumerate_moves(row, self.parse)
            wide = [i for i, m in enumerate(result["moves"]) if result["eligible"]
                    and m["decision"]["status"] in profiles.WIDE and m["answers"] is not None]
            if wide:
                break
        index = wide[0]
        honest = copy.deepcopy(result)
        profiles.apply(honest, row, self.parse, "P-wide")
        self.assertEqual(honest["moves"][index]["profile_status"], "ALLOW")
        record, rule = Forgeries(mv.export(row, result["moves"][index], index)).upper_case()
        check_qa_export.validate(record)  # the gap: the checker of the annotation passes it
        self.assertIn(rule, [r for r, _ in words.record_failures(record)])
        forged = copy.deepcopy(result)
        move = forged["moves"][index]
        for key in ("context", "character_map", "capitalization_changes", "answers", "mapped_answers"):
            move[key] = record[key]
        move.pop("punctuation_changes", None)
        if "punctuation_changes" in record:
            move["punctuation_changes"] = record["punctuation_changes"]
        self.assertEqual(mv.export(row, move, index), record)
        profiles.apply(forged, row, self.parse, "P-wide")
        self.assertEqual(forged["moves"][index]["profile_status"], "REJECT")
        self.assertEqual(forged["moves"][index]["profile_checks"], {"answers_mapped": True, "export_checker": False})
        self.assertEqual(forged["moves"][index]["decision"], result["moves"][index]["decision"])

    def test_generator_decision_is_kept_and_spaces_nest(self):
        deferred = 0
        for index, row in enumerate(self.rows):
            for mode in chain.MODES:
                base = search.Space(row, "dev", index, mode, "P-base", self.parse, [search.sentence_moves("P-base")])
                wide = search.Space(row, "dev", index, mode, "P-wide", self.parse, [search.sentence_moves("P-wide")])
                states = [s for layer in wide.traverse(2) for s in layer]
                self.assertTrue({s.state_id for layer in base.traverse(2) for s in layer}
                                <= {s.state_id for s in states})
                for state in states:
                    if any(m["generator_status"] == "DEFER" for m in state.moves):
                        deferred += 1
                        self.assertTrue(all(m["status"] == "ALLOW" for m in state.moves))
                        self.assertEqual(check_qa_export.validate(state.export(state.checks)), 1)
                        self.assertEqual(state.export()["chain"]["profile"], "P-wide")
                if mode == "R1" and wide.admitted_source_moves:
                    move = wide.admitted_source_moves[0]
                    with self.assertRaises(chain.ChainError):  # a P-wide move in a P-base state
                        chain.apply_r1(base.root, move)
        self.assertGreater(deferred, 20)


@unittest.skipUnless(SAVED_WIDE.exists(), "run scripts/nir3_spaces.py wide")
class SavedWideTest(unittest.TestCase):
    def test_wide_checks_on_dev(self):
        document = json.loads(SAVED_WIDE.read_text(encoding="utf8"))
        questions, moves = document["sources"]["questions"], document["sources"]["moves"]
        self.assertEqual(questions["base_subset_of_wide"], questions["eligible"])
        self.assertEqual(moves["admitted_wide"], moves["admitted_ALLOW"] + moves.get("admitted_DEFER", 0))
        self.assertEqual(moves["admitted_base"], moves["admitted_ALLOW"])
        for mode, walk in document["walks_by_mode"].items():
            self.assertEqual(walk["checker_failures"], 0, mode)
            self.assertEqual(walk.get("visited_checker_failed", 0), 0, mode)
            self.assertEqual(walk["visited_checker_passed"], walk["visited"])
        self.assertEqual(document["task10_reproduced"], {"P-base": True, "P-strict": True})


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
