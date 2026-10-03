"""The context-level move sentence_swap (PLAN_NIR3.md, Задача 14б; nir3/context_moves.py, method.md §16.12).

The block map and the unchanged checker on a synthetic text; the hard conditions and the risk detectors on crafted
sentences; on dev questions: R1 combinations are independent of the order or refused in every order, a double swap
in R2 returns the source and is merged, the generalized sentence check, minimization and re-derivation with swaps,
the mutants of Задача 9 on exports with a swap; the saved dev run.
"""
import importlib.util
import itertools
import json
import tempfile
import unittest

from nir3 import chain, context_moves as cm, minimize, moves as mv, oracle, search
from scripts import check_qa_export
from scripts import nir3_chain
from scripts import nir3_swaps as cli

HAS_NATASHA = importlib.util.find_spec("natasha") is not None
EMPTY = {"text": "", "start": -1, "end": -1, "score": 0.0, "empty": True}
TEXT = ("Москва — столица России. Пушкин родился в Москве в 1799 году. Лермонтов родился в Москве в 1814 году. "
        "Однако он вырос в Тарханах.")


TEXT_ALLOW = ("Москва — столица России. Пушкин написал «Полтаву» в Михайловском. Лермонтов создал «Мцыри» на Кавказе. "
              "Тверь лежит на Волге.")


def row(context, answer):
    return {"id": "s", "context": context, "question": "Где родился поэт?",
            "answers": {"text": [answer], "answer_start": [context.index(answer)]}}


class ConditionsTest(unittest.TestCase):
    def test_block_positions(self):
        text = "P. AAA. BB. Q."
        a0, a1, b0, b1 = 3, 7, 8, 11
        new = cm.swapped(text, a0, a1, b0, b1)
        self.assertEqual(new, "P. BB. AAA. Q.")
        positions = cm.block_positions(len(text), a0, a1, b0, b1)
        self.assertEqual(sorted(positions.values()), list(range(len(text))))
        self.assertTrue(all(new[j] == text[i] for i, j in positions.items()))

    def test_abbreviations_and_initials(self):
        self.assertTrue(cm.abbreviation_end("Это было в 1812 г."))
        self.assertTrue(cm.abbreviation_end("Перечислим их, и т.д."))
        self.assertTrue(cm.abbreviation_end("Книгу написал А. С."))
        self.assertTrue(cm.abbreviation_end("В XIX в.»"))
        self.assertFalse(cm.abbreviation_end("Он жил в Москве."))
        self.assertFalse(cm.abbreviation_end("Он жил в Москве?"))

    def test_start_and_balance(self):
        self.assertTrue(cm.starts_upper("«Война и мир» — роман."))
        self.assertFalse(cm.starts_upper("1812 год стал переломным."))
        self.assertFalse(cm.starts_upper("— Да, — сказал он."))
        self.assertTrue(cm.unbalanced("Он (поэт сказал."))
        self.assertTrue(cm.unbalanced('Он сказал "да.'))
        self.assertFalse(cm.unbalanced("Он написал «Онегина» и “Полтаву”."))
        self.assertFalse(cm.unbalanced("Он написал „Онегина“."))

    def test_revision_helpers(self):
        words = [{"text": t, "pos": "X"} for t in ("В", "1812", "и", "2025", "годах", "12345")]
        self.assertEqual(cm.years(words), [1812, 2025])
        self.assertTrue(cm.starts_with([{"text": "Параллельно", "pos": "ADV"}], cm.STARTS))
        self.assertTrue(cm.starts_with([{"text": t, "pos": "X"} for t in ("В", "связи", "с", "этим")], cm.STARTS))
        self.assertFalse(cm.starts_with([{"text": "Пушкин", "pos": "PROPN"}], cm.STARTS))

    def test_fixed_expressions_mask_words_not_at_the_start(self):
        words = ["город", "в", "том", "числе", "центр"]
        self.assertEqual(cm.masked(words), {1, 2, 3})
        self.assertEqual(cm.masked(["в", "том", "числе", "центр"]), set())
        self.assertTrue(cm.match(["так", "называемого", "поэта"], ("так", "называем*"), 0))


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class DecisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parse = mv.parser()

    def swaps(self, context, answer):
        return {m["sentence_index"]: m for m in cm.enumerate_swaps(row(context, answer), self.parse)["moves"]}

    def test_decisions_on_a_crafted_text(self):
        swaps = self.swaps(TEXT, "Москве в 1799")
        self.assertIn("swap_a_first", swaps[0]["decision"]["reason_codes"])
        # the round of revision (Задача 14в): years in order, a reference in the next sentence, a noun of A in B
        second = swaps[1]["decision"]
        self.assertEqual(second["status"], "DEFER")
        for code in ("swap_years_order", "swap_c_reference", "swap_b_new_noun"):
            self.assertIn(code, second["reason_codes"])
        allow = self.swaps(TEXT_ALLOW, "Пушкин")
        self.assertEqual(allow[1]["decision"]["status"], "ALLOW", allow[1]["decision"])
        third = swaps[2]["decision"]
        self.assertEqual(third["status"], "DEFER")
        self.assertIn("swap_b_connective", third["reason_codes"])
        self.assertIn("swap_b_pronoun", third["reason_codes"])

    def test_the_swap_record_passes_the_checker_and_moves_the_answer(self):
        source = row(TEXT, "Москве в 1799")
        move = self.swaps(TEXT, "Москве в 1799")[1]
        self.assertEqual(check_qa_export.validate(mv.export(source, move)), 1)
        self.assertEqual(move["answers"]["text"], ["Москве в 1799"])
        self.assertGreater(move["answers"]["answer_start"][0], source["answers"]["answer_start"][0])
        self.assertEqual((move["family"], move["position"], move["group"]["relation"]),
                         (cm.FAMILY, cm.POSITION, "sentence"))

    def test_hard_conditions(self):
        double_space = TEXT.replace("году. Лермонтов", "году.  Лермонтов")
        self.assertIn("swap_separator", self.swaps(double_space, "Москве в 1799")[1]["decision"]["reason_codes"])
        # an annotation across two sentences makes the source ineligible (validate_answer), so the condition is
        # checked on the function itself
        sentences = self.parse.parse(TEXT)["sentences"]
        start = TEXT.index("1799 году. Лермонтов")
        self.assertIn("swap_answer_across", cm.hard_reasons(TEXT, sentences, 1, [("1799 году. Лермонтов", start)], False))
        self.assertEqual(cm.enumerate_swaps(row(TEXT, "1799 году. Лермонтов"), self.parse)["moves"], [])


def table_oracle(directory, wrong):
    class Reader:
        def predict_with_signal(self, pairs, golds):
            result = []
            for (context, _), references in zip(pairs, golds):
                text, start = references[0]
                answer = dict(EMPTY) if context in wrong else {"text": text, "start": start,
                                                              "end": start + len(text), "score": 1.0, "empty": False}
                result.append((answer, {"gold": 1.0, "competitor": 0.0, "abstain": None, "margin": -1.0}))
            return result
    return oracle.Oracle("table", cache_dir=directory, reader=Reader(),
                         identity={"model": "table", "revision": "0", "settings_sha256": "s", "signal": "t"})


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class ChainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parse = mv.parser()
        cls.rows = cli.rows_of(cli.DEV)[:20]

    def spaces(self, mode):
        for index, source in enumerate(self.rows):
            space = search.Space(source, cli.CORPUS, index, mode, "P-base", self.parse, cli.enumerators())
            if any(m["family"] == cm.FAMILY for m in space.admitted_source_moves):
                yield space

    def test_r1_order_independence(self):
        kinds = {}
        for space in self.spaces("R1"):
            for size in (2, 3):
                for combo in itertools.combinations(space.admitted_source_moves, size):
                    if cli.static_ok(combo):
                        results = cli.outcome(space.root, combo)
                        kind = ("independent" if None not in results and len(set(results)) == 1
                                else "refused" if set(results) == {None} else "dependent")
                        kinds[kind] = kinds.get(kind, 0) + 1
        self.assertGreater(kinds.get("independent", 0), 100)
        self.assertEqual(kinds.get("dependent", 0), 0)

    def test_r2_double_swap_returns_to_the_source(self):
        returned = 0
        for space in self.spaces("R2"):
            space.grow(1)
            for move in space.admitted_source_moves:
                if move["family"] != cm.FAMILY:
                    continue
                first = chain.apply(space.root, move)
                representative = space.representative.get(first.state_id)
                if representative is None:
                    continue
                kids, counts = space.children(representative)
                self.assertGreater(counts["to_source"], 0)
                self.assertNotIn(space.root.state_id, {k.state_id for k in kids})
                returned += 1
        self.assertGreater(returned, 20)

    def test_generalized_sentence_check(self):
        space = next(self.spaces("R1"))
        move = next(m for m in space.admitted_source_moves if m["family"] == cm.FAMILY)
        state = chain.apply(space.root, move)
        self.assertEqual(state.order(), {move["sentence_index"]: move["sentence_index"] + 1,
                                         move["sentence_index"] + 1: move["sentence_index"]})
        checks = chain.checks(state, self.parse)
        self.assertTrue(chain.admissible(checks), checks)
        forged = chain.State(state.source, state.corpus, state.input_index, state.mode, state.profile, state.context,
                             state.mapping, state.deleted, state.inserted,
                             [dict(state.moves[0], family="time_group_move")])  # the swap forgotten: identity order
        self.assertFalse(chain.checks(forged, self.parse)["sentences_stable"])

    def test_minimization_and_rederivation_with_swaps(self):
        checked = 0
        for mode in chain.MODES:
            for space in self.spaces(mode):
                states = [s for s in space.traverse(2)[1] if any(m["family"] == cm.FAMILY for m in s.moves)]
                for state in states[:3]:
                    chain_ = minimize.Chain(space, state)
                    m = minimize.Minimizer(space, None, [])
                    self.assertEqual(m.build(chain_, list(range(chain_.length))).state_id, state.state_id)
                    swap_index = next(i for i, move in enumerate(state.moves) if move["family"] == cm.FAMILY)
                    single = m.build(chain_, [swap_index])
                    if single is None:
                        continue
                    wrong = {s.context for s in (state, single)}
                    with tempfile.TemporaryDirectory() as directory:
                        result, _ = minimize.Minimizer(space, table_oracle(directory, wrong), []).minimize(state)
                    self.assertEqual((result["minimal"]["indices"], result["class"]), ([swap_index], "single_step"))
                    self.assertEqual(result["minimal"]["families"], [cm.FAMILY])
                    checked += 1
        self.assertGreater(checked, 5)

    def test_mutants_on_exports_with_a_swap(self):
        exports = []
        for space in self.spaces("R2"):
            for state in space.traverse(2)[1][:4]:
                if any(m["family"] == cm.FAMILY for m in state.moves):
                    exports.append(state.export(state.checks))
        result = nir3_chain.mutation(exports)
        self.assertGreater(len(exports), 10)
        self.assertEqual(sum(c.get("missed", 0) for c in result.values()), 0)
        self.assertGreater(sum(c.get("detected", 0) for c in result.values()), 100)


SAVED = cli.OUTPUT / "dev.json"


class SavedTest(unittest.TestCase):
    @unittest.skipUnless(SAVED.exists(), "scripts/nir3_swaps.py dev not run")
    def test_dev_checks(self):
        report = json.loads(SAVED.read_text(encoding="utf8"))
        self.assertEqual(report["pairs"]["checker"].get("failed", 0), 0)
        for mode, walk in report["walks_by_mode"].items():
            self.assertEqual(walk["checker_failures"], 0, mode)
            self.assertEqual(walk.get("visited_checker_failed", 0), 0, mode)
            self.assertGreater(walk["visited_with_swap"], 0)
        self.assertFalse(any(k.endswith("order_dependent") for k in report["order_r1"]))
        double = report["double_r2"]
        self.assertEqual(double["returned_to_source"], double["swaps"])
        self.assertEqual(sum(c.get("missed", 0) for c in report["mutation"]["mutants"].values()), 0)
        off = report["family_off"]
        self.assertTrue(off["task8_moves"] and off["task9_chain"] and all(off["task10_spaces"].values()))


if __name__ == "__main__":
    unittest.main()
