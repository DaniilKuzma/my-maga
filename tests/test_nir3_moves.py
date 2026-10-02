"""Moves of NIR-3 (PLAN_NIR3.md, Задача 8; nir3/moves.py, scripts/nir3_moves.py).

The configuration is S2 of NIR-2; move ids; on dev questions the moves of the sentence of the first annotation
equal the generator's candidates; in other sentences the answers keep their text; every ALLOW move passes the
independent checker; the saved dev counts agree with NIR-2 (1241 candidates and 138 ALLOW in answer sentences).
"""
import importlib.util
import json
import unittest

from nir2 import suite
from nir3 import moves as mv
from scripts import check_qa_export
from scripts import nir3_moves as cli
from scripts.audit_sberquad import canonical

HAS_NATASHA = importlib.util.find_spec("natasha") is not None
SAVED = cli.OUTPUT / "dev.json"


class ConfigTest(unittest.TestCase):
    def test_profile_p_base_is_the_s2_configuration(self):
        self.assertEqual({k: v for k, v in mv.CONFIG.items() if k != "families"},
                         {k: v for k, v in suite.CONFIG.items() if k != "families"})
        self.assertEqual(sorted(mv.CONFIG["families"]), suite.CONFIG["families"])
        # the order of the NIR-2 command line: the historical families first (dedup across families)
        self.assertEqual(mv.CONFIG["families"][:2], ["time_group_move", "argument_group_move"])

    def test_move_id(self):
        candidate = {"family": "time_group_move", "position": "sentence_start", "group": {"start": 5, "end": 16},
                     "destination_original_offset": 0}
        first = mv.move_id("a" * 64, 2, candidate)
        self.assertEqual(first, mv.move_id("a" * 64, 2, dict(candidate)))
        self.assertNotEqual(first, mv.move_id("b" * 64, 2, candidate))
        self.assertNotEqual(first, mv.move_id("a" * 64, 3, candidate))
        self.assertNotEqual(first, mv.move_id("a" * 64, 2, dict(candidate, position="before_head")))
        self.assertNotEqual(first, mv.move_id("a" * 64, 2, dict(candidate, destination_original_offset=3)))


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class DevMovesTest(unittest.TestCase):
    """The first 30 questions of the dev part."""

    @classmethod
    def setUpClass(cls):
        from nir1.generator import Generator
        cls.rows = cli.rows_of(cli.DEV)[:30]
        cls.parse = mv.parser()
        cls.generator = Generator(parser=cls.parse, candidates="all", positions="clause",
                                  families=mv.CONFIG["families"], casing="strict")
        cls.results = [mv.enumerate_moves(row, cls.parse) for row in cls.rows]

    def test_answer_sentence_equals_the_generator(self):
        compared = 0
        for row, result in zip(self.rows, self.results):
            record = self.generator.generate(row)
            if not result["eligible"]:
                self.assertEqual(record["candidates"], [])
                continue
            anchor = record["input_check"]["sentence_index"]
            ours = [cli.stripped(m) for m in result["moves"] if m["sentence_index"] == anchor]
            self.assertEqual(canonical(ours), canonical(record["candidates"]), row["id"])
            compared += 1
        self.assertGreater(compared, 15)

    def test_other_sentences_shift_the_answers(self):
        seen = 0
        for row, result in zip(self.rows, self.results):
            for move in result["moves"]:
                self.assertEqual(move["answer_sentence"], move["sentence_index"] in result["answer_sentences"])
                if not move["answer_sentence"]:
                    seen += 1
                    self.assertEqual(move["answers"]["text"], row["answers"]["text"])
                    self.assertTrue(all(a["status"] == "MAPPED" for a in move["mapped_answers"]))
        self.assertGreater(seen, 50)

    def test_allow_moves_pass_the_checker(self):
        allowed = 0
        for index, (row, result) in enumerate(zip(self.rows, self.results)):
            for move in result["moves"]:
                if move["decision"]["status"] == "ALLOW":
                    allowed += 1
                    self.assertEqual(check_qa_export.validate(mv.export(row, move, index)), len(row["answers"]["text"]))
        self.assertGreater(allowed, 10)

    def test_move_fields_and_sentence_restriction(self):
        row, result = next((r, x) for r, x in zip(self.rows, self.results) if x["eligible"] and x["sentences"] > 1)
        ids = [m["move_id"] for m in result["moves"]]
        self.assertEqual(len(ids), len(set(ids)))
        for move in result["moves"]:
            self.assertEqual(move["base"], mv.digest(mv.canonical(row)))
            self.assertIn(move["position"], suite.POSITION_ORDER)
            self.assertIn(move["family"], suite.FAMILY_ORDER)
        index = result["moves"][-1]["sentence_index"]
        only = mv.enumerate_moves(row, self.parse, sentences=[index])
        self.assertEqual([m["move_id"] for m in only["moves"]],
                         [m["move_id"] for m in result["moves"] if m["sentence_index"] == index])

    def test_ineligible_row_has_no_moves(self):
        row = dict(self.rows[0], answers={"text": ["нет такого текста"], "answer_start": [0]})
        result = mv.enumerate_moves(row, self.parse)
        self.assertFalse(result["eligible"])
        self.assertEqual(result["moves"], [])
        self.assertIn("text_mismatch", result["reasons"])


@unittest.skipUnless(SAVED.exists(), "run scripts/nir3_moves.py dev")
class SavedDevTest(unittest.TestCase):
    def test_counts_agree_with_nir2(self):
        document = json.loads(SAVED.read_text(encoding="utf8"))
        nir2 = json.loads((cli.ROOT / "outputs/nir2/attachment/dev.json").read_text(encoding="utf8"))
        self.assertEqual(document["input_sha256"], nir2["input_sha256"])
        self.assertEqual(document["equivalence"]["identical"], document["questions"])
        self.assertEqual(document["equivalence"]["different_ids"], [])
        self.assertEqual(document["totals"]["answer_sentence"], {"moves": nir2["candidates"], "allow": nir2["allow_S2"]})
        for status in ("ALLOW", "DEFER"):
            self.assertNotIn("failed", document["checker"][status])
        self.assertFalse([e for e in document["checker_errors"] if "/other" in e])
        self.assertEqual(document["answers_in_other_sentences"], {"kept": document["totals"]["other"]["moves"]})


if __name__ == "__main__":
    unittest.main()
