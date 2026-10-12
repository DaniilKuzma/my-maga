"""Chain states of NIR-3 (PLAN_NIR3.md, Задача 9; nir3/chain.py, scripts/nir3_chain.py).

Composition of maps, case changes and comma edits on synthetic steps (checked by the unchanged checker); mode
rules; on dev questions: every R1 set of ALLOW moves gives the same state in every order, passes the checker and
equals the direct application of its moves; R2 walks; the mutants of NIR-1 are rejected on composite exports;
the saved dev run; the integrity of words in the checks of a state (PLAN_SECOND_REVIEW.md, Задача 10).
"""
import importlib.util
import json
import unittest

from nir3 import chain
from nir3 import moves as mv
from scripts import check_qa_export
from scripts import check_word_integrity as words
from scripts import nir3_chain as cli

HAS_NATASHA = importlib.util.find_spec("natasha") is not None
SAVED = cli.OUTPUT / "dev.json"
SOURCE = {"id": "t1", "context": "Итак, Пётр пришёл домой.", "question": "Кто пришёл домой?",
          "answers": {"text": ["Пётр"], "answer_start": [6]}}


COMMAS = {"id": "t3", "context": "Вчера Пётр пришёл в Москву. Потом он работал в Твери.", "question": "Кто пришёл?",
          "answers": {"text": ["Пётр"], "answer_start": [6]}}


def comma_move(sentence_index):
    """An R1 move of source_group_move that inserts a comma (nir1/families.py::move_source, «A G.» -> «G, A.»): the
    group «в Москву» of the first sentence or «в Твери» of the second one moves to the start of its sentence."""
    from nir1 import families
    from nir1.generator import compact_mapping
    from scripts import audit_sberquad as engine
    text = COMMAS["context"]
    sent_start, begin, end, first = ((0, 18, 26, {"text": "Вчера", "pos": "ADV", "start": 0, "end": 5}),
                                     (28, 45, 52, {"text": "Потом", "pos": "ADV", "start": 28, "end": 33}))[sentence_index]
    context, positions, case, punctuation, _ = families.move_source(text, begin, end, sent_start, [first])
    mapped = engine.transfer_answer(context, positions, 6, "Пётр")
    return {"move_id": f"comma{sentence_index}", "base": chain.digest(chain.canonical(COMMAS)),
            "sentence_index": sentence_index, "answer_sentence": sentence_index == 0, "family": "source_group_move",
            "position": "sentence_start", "group": {"text": text[begin:end], "start": begin, "end": end,
                                                    "relation": "obl", "token_ids": [0]},
            "destination_original_offset": sent_start, "context": context, "character_map": compact_mapping(positions),
            "capitalization_changes": case, "punctuation_changes": punctuation,
            "answers": {"text": [mapped["text"]], "answer_start": [mapped["start"]]},
            "decision": {"status": "ALLOW", "reason_codes": []}, "profile_checks": None}


def record(sentence=0):
    return {"move_id": "m", "step": 1, "sentence_index": sentence, "status": "ALLOW"}


class ComposeTest(unittest.TestCase):
    """method.md §16.2: composite comma lists, case changes, the same checker."""

    def step(self, state, context, step, deleted=(), inserted=()):
        return chain.compose(state, context, step, list(deleted), list(inserted), record())

    def test_comma_deleted_inserted_and_removed_again(self):
        state = chain.State.initial(SOURCE, "synthetic")
        text = SOURCE["context"]
        # step 1: the source comma at 4 is deleted
        one = text[:4] + text[5:]
        state = self.step(state, one, {i: i if i < 4 else i - 1 for i in range(len(text)) if i != 4}, deleted=[4])
        self.assertEqual(state.deleted, {4})
        # step 2: a comma is inserted after "Пётр"
        two = one[:9] + "," + one[9:]
        state = self.step(state, two, {i: i if i < 9 else i + 1 for i in range(len(one))}, inserted=[9])
        self.assertEqual((state.deleted, state.inserted), ({4}, {9}))
        record_two = state.export()
        self.assertEqual(check_qa_export.validate(record_two), 1)
        self.assertEqual(record_two["punctuation_changes"],
                         [{"change": "deleted", "source_index": 4, "char": ","},
                          {"change": "inserted", "target_index": 9, "char": ","}])
        # step 3: the inserted comma is deleted again: it is listed nowhere
        state = self.step(state, one, {i: i if i < 9 else i - 1 for i in range(len(two)) if i != 9}, deleted=[9])
        self.assertEqual((state.deleted, state.inserted), ({4}, set()))
        self.assertEqual(check_qa_export.validate(state.export()), 1)
        self.assertEqual(state.depth, 3)

    def test_an_inserted_comma_is_carried_by_a_later_step(self):
        """PLAN_REVIEW_FIXES.md, Задача 16 (REVIEW.md, finding 9): two R1 moves of nir1/families.py::move_source that
        insert a comma each («A G.» -> «G, A.»); the move of the earlier sentence, applied second, adds a character
        before the comma of the first step, whose position must move with it (compose: {step[j] for j in inserted})."""
        first, second = comma_move(0), comma_move(1)
        self.assertEqual([m["punctuation_changes"] for m in (first, second)],
                         [[{"change": "inserted", "target_index": 8, "char": ","}],
                          [{"change": "inserted", "target_index": 35, "char": ","}]])
        one = chain.apply_r1(chain.State.initial(COMMAS, "synthetic"), second)
        self.assertEqual(one.inserted, {35})
        two = chain.apply_r1(one, first)
        self.assertEqual(two.context, "В Москву, вчера Пётр пришёл. В Твери, потом он работал.")
        self.assertEqual(two.inserted, {8, 36})
        exported = two.export()
        self.assertEqual(check_qa_export.validate(exported), 1)
        self.assertEqual(exported["punctuation_changes"], [{"change": "inserted", "target_index": 8, "char": ","},
                                                           {"change": "inserted", "target_index": 36, "char": ","}])

    def test_case_changes_are_composed_from_the_map(self):
        state = chain.State.initial(SOURCE, "synthetic")
        text = SOURCE["context"]
        lower = "и" + text[1:]
        state = self.step(state, lower, {i: i for i in range(len(text))})
        self.assertEqual(state.capitalization_changes(), [{"source_index": 0, "from": "И", "to": "и"}])
        self.assertEqual(check_qa_export.validate(state.export()), 1)
        state = self.step(state, text, {i: i for i in range(len(text))})
        self.assertEqual(state.capitalization_changes(), [])

    def test_broken_composite_is_rejected_by_the_checker(self):
        state = chain.State.initial(SOURCE, "synthetic")
        text = SOURCE["context"]
        one = text[:4] + text[5:]
        state = self.step(state, one, {i: i if i < 4 else i - 1 for i in range(len(text)) if i != 4}, deleted=[])
        with self.assertRaises(ValueError):  # the deleted comma is not listed
            check_qa_export.validate(state.export())

    def test_state_id_is_the_nir2_test_id(self):
        state = chain.State.initial(SOURCE, "synthetic")
        self.assertEqual(state.state_id, chain.digest(chain.canonical(
            ["synthetic", state.source_sha256, SOURCE["context"], [6]])))
        exported = state.export({"export_checker": True})
        self.assertEqual(exported["chain"]["schema"], "nir3_chain")
        self.assertEqual(exported["id"], f"0:chain:{state.state_id}")


LOWER = {"id": "t2", "context": "Он жил в Твери. он работал в Москве долго.", "question": "Где он работал?",
         "answers": {"text": ["Москве"], "answer_start": [29]}}


def lower_case_move():
    """REVIEW.md, finding 1: the second sentence begins with a lower-case letter (as Natasha splits after «гг.»); the
    move puts «в Москве» before «работал» and the core raises the first letter of the sentence, which does not move
    (scripts/audit_sberquad.py::move_with_map, built by hand without Natasha)."""
    from nir1.generator import compact_mapping
    from scripts import audit_sberquad as engine
    text = LOWER["context"]
    tokens = [{"text": "он", "pos": "PRON", "start": 16, "end": 18}]
    context, positions, case = engine.move_with_map(text, 27, 35, 19, 16, tokens)
    mapped = engine.transfer_answer(context, positions, 29, "Москве")
    return {"move_id": "lower", "base": chain.digest(chain.canonical(LOWER)), "sentence_index": 1,
            "answer_sentence": True, "family": "place_group_move", "position": "before_predicate",
            "group": {"text": "в Москве", "start": 27, "end": 35, "relation": "obl", "token_ids": [5, 6]},
            "destination_original_offset": 19, "context": context, "character_map": compact_mapping(positions),
            "capitalization_changes": case, "answers": {"text": [mapped["text"]], "answer_start": [mapped["start"]]},
            "decision": {"status": "ALLOW", "reason_codes": []}, "profile_checks": None}


class LowerCaseSentenceTest(unittest.TestCase):
    """PLAN_REVIEW_FIXES.md, Задача 2: a case change outside the window of the map is a part of the R1 move."""

    def test_single_step_text_and_test_id(self):
        move = lower_case_move()
        self.assertEqual(move["context"], "Он жил в Твери. Он в Москве работал долго.")
        self.assertEqual(chain.window(move, LOWER["context"])[:3], (16, 36, 0))
        state = chain.apply_r1(chain.State.initial(LOWER, "synthetic"), move)
        self.assertEqual(state.context, move["context"])
        certificate = state.certificate()
        self.assertEqual(certificate["capitalization_changes"], [{"source_index": 16, "from": "о", "to": "О"}])
        self.assertEqual(state.moves[0]["step_certificate"]["capitalization_changes"],
                         [{"source_index": 16, "from": "о", "to": "О"}])
        self.assertEqual(check_qa_export.validate(state.export()), 1)
        test_id = chain.digest(chain.canonical(["synthetic", state.source_sha256, move["context"],
                                                move["answers"]["answer_start"]]))
        self.assertEqual(state.state_id, test_id)
        self.assertEqual(state.moves[0]["window"], [16, 36])

    def test_a_change_outside_the_window_is_refused(self):
        move = lower_case_move()
        move["capitalization_changes"] = move["capitalization_changes"] + [
            {"source_index": 0, "from": "О", "to": "О"}]
        with self.assertRaisesRegex(chain.ChainError, "outside the window"):
            chain.apply_r1(chain.State.initial(LOWER, "synthetic"), move)

    def test_the_window_of_the_map_alone_is_caught(self):
        """With the former window (by the map only) the move is refused instead of giving a wrong state."""
        from unittest import mock

        def by_the_map(move, source):
            step, after = chain.positions_of(move["character_map"]), move["context"]
            delta = len(after) - len(source)
            left = [i for i in range(len(source)) if step.get(i) != i]
            right = [i for i in range(len(source)) if step.get(i) != i + delta]
            return left[0], right[-1] + 1, delta, step
        with mock.patch.object(chain, "window", by_the_map):
            with self.assertRaises(chain.ChainError):
                chain.apply_r1(chain.State.initial(LOWER, "synthetic"), lower_case_move())

    def test_the_single_step_invariant(self):
        state = chain.State.initial(LOWER, "synthetic")
        move = lower_case_move()
        one = chain.apply_r1(state, move)
        with self.assertRaisesRegex(chain.ChainError, "single-step"):
            one.single_step_check({**move, "context": LOWER["context"]})
        with self.assertRaisesRegex(chain.ChainError, "single-step"):
            one.single_step_check({**move, "answers": {"text": ["Москве"], "answer_start": [29]}})
        one.single_step_check(move)


class ModeTest(unittest.TestCase):
    def test_mode_rules(self):
        r1 = chain.State.initial(SOURCE, "synthetic", mode="R1")
        r2 = chain.State.initial(SOURCE, "synthetic", mode="R2")
        with self.assertRaises(chain.ChainError):
            chain.apply_r2(r1, {"base": r1.state_id})
        with self.assertRaises(chain.ChainError):
            chain.apply_r1(r2, {"base": r2.source_sha256})
        with self.assertRaises(chain.ChainError):
            chain.apply_r1(r1, {"base": "other", "sentence_index": 0})
        busy = chain.State(SOURCE, "synthetic", 0, "R1", "P-base", SOURCE["context"],
                           {i: i for i in range(len(SOURCE["context"]))}, (), (), (record(0),))
        with self.assertRaises(chain.ChainError):
            chain.apply_r1(busy, {"base": busy.source_sha256, "sentence_index": 0})
        with self.assertRaises(ValueError):
            chain.State.initial(SOURCE, "synthetic", mode="R3")


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class DevChainTest(unittest.TestCase):
    """The first 60 questions of the dev part."""

    @classmethod
    def setUpClass(cls):
        cls.parse = mv.parser()
        rows = [(i, row) for i, row in enumerate(cli.rows_of(cli.DEV)[:60])]
        cls.rows = [(i, row) for i, row in rows if mv.enumerate_moves(row, cls.parse, sentences=[])["eligible"]]
        cls.exports = {"r1": [], "r2": []}
        cls.r1 = cli.r1(cls.rows, cls.parse, cls.exports["r1"])
        cls.r2 = cli.r2(cls.rows[:15], cls.parse, cls.exports["r2"])

    def test_r1_sets(self):
        total = sum(v for k, v in self.r1.items() if k.startswith("sets_size_"))
        self.assertGreater(self.r1["sets_size_2"], 10)
        self.assertEqual(self.r1["order_independent"], total)
        self.assertEqual(self.r1["export_checker_ok"], total)
        self.assertEqual(self.r1["answer_tokens_ok"], total)
        self.assertEqual(self.r1["direct_same"], sum(int(k[-1]) * v for k, v in self.r1.items() if k.startswith("sets_size_")))
        self.assertNotIn("direct_different", self.r1)

    def test_r2_walks(self):
        states = sum(v for k, v in self.r2.items() if k.startswith("states_depth_"))
        self.assertGreater(states, 5)
        # second review, Задача 10 (decision of the user 12.10.2026): the integrity of words refuses a state equal to its
        # source (W4 of the composite); the walk does not set such states aside, the search and the minimization do so
        # before the checks (tests.test_nir3_minimize.ToSourceBeforeChecksTest)
        back = [e for e in self.exports["r2"] if e["context"] == e["source"]["context"]]
        for exported in back:
            self.assertIn(("W4", "composite"), words.record_failures(exported))
        self.assertEqual(self.r2.get("export_checker_failed", 0), len(back))
        self.assertEqual(self.r2["export_checker_ok"] + len(back), states)

    def test_mutants_are_rejected(self):
        result = cli.mutation(self.exports["r1"] + self.exports["r2"])
        detected = sum(c.get("detected", 0) for c in result.values())
        self.assertGreater(detected, 100)
        self.assertFalse([name for name, c in result.items() if c.get("missed")])

    def test_word_integrity_in_the_checks_of_a_state(self):
        """PLAN_SECOND_REVIEW.md, Задача 10: the export check of a state applies scripts/check_word_integrity.py beside
        scripts/check_qa_export.py, refusing the same way (export_checker False, the error kept). Two honest steps —
        the first letter lowered, then raised again — give a state equal to its source: the checker of the annotation
        passes it, the integrity of words refuses it (W4 of the composite)."""
        text = SOURCE["context"]
        lower = "и" + text[1:]
        identity = {i: i for i in range(len(text))}

        def step(state, number, before, after, case):
            move = {**record(), "step": number, "family": "time_group_move",
                    "step_certificate": chain.step_certificate(identity, case, [], [], before, after)}
            return chain.compose(state, after, identity, [], [], move)
        state = step(chain.State.initial(SOURCE, "synthetic"), 1, text, lower,
                     [{"source_index": 0, "from": "И", "to": "и"}])
        result = chain.checks(state, self.parse)
        self.assertEqual((result["export_checker"], result["checker_error"]), (True, None))
        state = step(state, 2, lower, text, [{"source_index": 0, "from": "и", "to": "И"}])
        self.assertEqual(state.context, text)
        check_qa_export.validate(state.export())
        result = chain.checks(state, self.parse)
        self.assertFalse(result["export_checker"])
        self.assertIn("W4 composite", result["checker_error"])
        self.assertFalse(chain.admissible(result))


@unittest.skipUnless(SAVED.exists(), "run scripts/nir3_chain.py dev")
class SavedDevTest(unittest.TestCase):
    def test_saved_run(self):
        document = json.loads(SAVED.read_text(encoding="utf8"))
        r1 = document["r1"]
        total = sum(v for k, v in r1.items() if k.startswith("sets_size_"))
        self.assertEqual(r1["order_independent"], total)
        self.assertEqual(r1["export_checker_ok"], total)
        self.assertEqual(r1["answer_tokens_ok"], total)
        self.assertEqual(r1["sentences_stable_ok"] + r1.get("sentences_stable_failed", 0), total)
        self.assertNotIn("direct_different", r1)
        stress = document["stress"]
        self.assertEqual(stress["checker_ok_with_commas"], stress["sets_with_commas"])
        self.assertEqual(stress["checker_ok"], stress["sets_without_commas"])
        self.assertGreater(stress["sets_with_commas"], 100)
        r2 = document["r2"]
        states = sum(v for k, v in r2.items() if k.startswith("states_depth_"))
        for key in ("export_checker", "answer_tokens", "sentences_stable"):
            self.assertEqual(r2[f"{key}_ok"], states)
        self.assertGreater(r2["two_moves_in_one_sentence"], 0)
        self.assertFalse([n for n, c in document["mutation"]["mutants"].items() if c.get("missed")])


if __name__ == "__main__":
    unittest.main()
