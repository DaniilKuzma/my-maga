"""Reading rules of the main experiment (PLAN_NIR3.md, Задача 19; nir3/reading.py, scripts/nir3_eval.py analysis,
research/nir3_protocol.md §8).

Verdicts of differences (interval, low data, small events with the Wilson bound) and the majority rule; Ц1, Ц2 and Ц6
on synthetic runs with a known answer.
"""
import unittest

from nir3 import reading
from scripts import nir3_eval as ev

COMBO = "R1|P-base"
MODELS = ["m1", "m2", "m3", "m4", "m5"]


def run(searched=True, q=(), d=(), complete=True, by_depth=None, source_correct=True):
    return {"searched": searched, "source_correct": source_correct, "skip": None, "queries": 16, "q": list(q),
            "d": list(d) or [1] * len(q), "complete": complete, "capped": None, "by_depth": by_depth or {"1": 4},
            "divergence": []}


class RuleTest(unittest.TestCase):
    def test_majority(self):
        self.assertEqual(reading.majority(["above_0"] * 3 + ["contains_0"] * 2), "confirmed")
        self.assertEqual(reading.majority(["below_0"] * 3 + ["above_0"] * 2), "refuted")
        self.assertEqual(reading.majority(["above_0"] * 2 + ["few_events"] * 3), "not_confirmed")
        self.assertEqual(reading.majority(["above_0"] * 2 + ["insufficient_data"] * 3), "insufficient")

    def test_share_verdict(self):
        boot = reading.Bootstrap([f"c{i}" for i in range(50)], count=2000)
        questions = list(range(100))
        cluster = {i: f"c{i % 50}" for i in questions}

        def compare(flag_a, flag_b, n=None):
            qs = questions[:n] if n else questions
            return ev.share_comparison(boot, qs, cluster, flag_a, flag_b)
        self.assertEqual(compare(lambda i: i < 10, lambda i: i < 40)["verdict"], "above_0")
        self.assertEqual(compare(lambda i: i < 40, lambda i: i < 10)["verdict"], "below_0")
        self.assertEqual(compare(lambda i: i < 20, lambda i: i < 21)["verdict"], "contains_0")
        self.assertEqual(compare(lambda i: i < 2, lambda i: i < 3)["verdict"], "few_events")
        self.assertEqual(compare(lambda i: i < 2, lambda i: i < 40)["verdict"], "above_0")  # Wilson bound of a
        self.assertEqual(compare(lambda i: i < 2, lambda i: i < 6)["verdict"], "few_events")
        self.assertEqual(compare(lambda i: i < 2, lambda i: i < 10, n=15)["verdict"], "insufficient_data")


def synthetic(questions=60, contexts=30):
    data = {"cluster": {i: f"c{i % contexts}" for i in range(questions)},
            "spaces": {i: {COMBO: {"layers": [3, 4 if i % 6 else 0, 2 if i % 6 else 0, 0]}} for i in range(questions)},
            "models": MODELS, "boot": reading.Bootstrap([f"c{i}" for i in range(contexts)], count=2000), "runs": {}}
    return data


class KnownIntervalTest(unittest.TestCase):
    """PLAN_REVIEW_FIXES.md, Задача 15 (REVIEW.md, finding 9): the share of 20 events in 40 contexts of one observation
    each — its 95 % interval about [0.35; 0.65] (Binomial(40, 0.5) / 40); the percentiles 25–75 or 0.05–99.95 fail."""

    def test_known_interval(self):
        contexts = [f"c{i:02d}" for i in range(40)]
        boot = reading.Bootstrap(contexts)  # the seed and resamples of the protocol
        num = boot.vector([(c, 1.0 if i < 20 else 0.0) for i, c in enumerate(contexts)])
        den = boot.vector([(c, 1.0) for c in contexts])
        share = boot.ratio(num, den)
        low, high = share["ci95"]
        self.assertTrue(0.30 < low < 0.40 and 0.60 < high < 0.70, (low, high))
        self.assertEqual((share["value"], share["n"], share["events"]), (0.5, 40, 20.0))
        self.assertAlmostEqual(low, 0.35, delta=1e-9)  # regression: seed 20260924, 10 000 resamples
        self.assertAlmostEqual(high, 0.65, delta=1e-9)
        difference = boot.paired(den * 0, num, den)  # the same share as a paired difference from zero
        self.assertEqual(difference["ci95"], [0.35, 0.65])


class ReadTest(unittest.TestCase):
    def test_c1(self):
        data = synthetic()
        for m in MODELS:
            data["runs"][m] = {
                (COMBO, "S0"): {i: run(q=[2] if i < 3 else []) for i in range(60)},
                **{(COMBO, s): {i: run(q=[2] if i < 3 else ([5] if 10 <= i < 35 else [])) for i in range(60)}
                   for s in ("S1", "S2", "S3", "S4")}}
        result = ev.read_c1(data, COMBO)
        self.assertEqual(result["best_chain_strategy"], "S1")
        part = result["per_model"]["m1"]
        self.assertEqual(part["chain_questions"], 50)  # every sixth question has no state of depth 2
        self.assertEqual(part["protocol"]["verdict"], "above_0")
        self.assertEqual(part["comparisons"]["S1|8"]["only_beyond_depth_1"],
                         sum(1 for i in range(10, 35) if i % 6))
        self.assertEqual(part["comparisons"]["S1|8"]["b"]["events"], 3 - 1 + sum(1 for i in range(10, 35) if i % 6))
        self.assertEqual(result["corpus_verdict"], "confirmed")
        late = synthetic()
        for m in MODELS:  # the chain strategy finds them only after the budget of Ц1
            late["runs"][m] = {(COMBO, "S0"): {i: run(q=[2] if i < 3 else []) for i in range(60)},
                               **{(COMBO, s): {i: run(q=[2] if i < 3 else ([30] if 10 <= i < 35 else []))
                                               for i in range(60)} for s in ("S1", "S2", "S3", "S4")}}
        self.assertEqual(ev.read_c1(late, COMBO)["corpus_verdict"], "not_confirmed")

    def test_c2(self):
        data = synthetic(questions=80, contexts=40)
        for i in data["spaces"]:
            data["spaces"][i][COMBO]["layers"] = [3, 10, 0, 0] if i < 60 else [2, 1, 0, 0]
        for m in MODELS:
            data["runs"][m] = {
                (COMBO, "S1"): {i: run(q=[7] if i < 5 else [3] if i >= 70 else []) for i in range(80)},
                (COMBO, "S3"): {i: run(q=[7] if i < 5 else [1] if i >= 70 else []) for i in range(80)},
                (COMBO, "S4"): {i: run(q=[4] if i < 40 else [1] if i >= 70 else []) for i in range(80)},
                (COMBO, "S2"): {i: run(q=[2] if i >= 70 else []) for i in range(80)}}
        result = ev.read_c2(data, COMBO)
        s4 = result["comparisons"]["S4 - S1"]
        self.assertEqual(s4["per_model"]["m1"]["budgets"]["8"]["over_budget"]["questions"], 60)
        self.assertEqual(s4["corpus_verdict"], "confirmed")
        self.assertEqual(result["comparisons"]["S3 - S1"]["corpus_verdict"], "not_confirmed")
        within = s4["per_model"]["m1"]["budgets"]["8"]["queries_to_first"]
        self.assertEqual(within["questions"], 10)  # spaces of 3 states with a violation of the full traversal
        self.assertEqual((within["mean_a"], within["mean_b"], within["difference"]["value"]), (1.0, 3.0, 2.0))
        self.assertEqual(within["verdict"], "insufficient_data")  # fewer than 20 questions

    def test_c6(self):
        data = synthetic(questions=60, contexts=30)
        for m in MODELS:
            data["runs"][m] = {(COMBO, "S2"): {i: run(q=[1] if i % 10 == 0 else [], by_depth={"1": 10})
                                               for i in range(60)}}
        # minimal chains of length 1 found by m1 on every question; half of them violate every other model
        data["mins"] = {"m1": [{"type": "min", "combo": COMBO, "input_index": i, "context_cluster": f"c{i % 30}",
                                "class": "single_step", "fully_checked": None, "recertified": True,
                                "minimal": {"state_id": f"s{i}", "length": 1, "families": ["f"], "positions": ["p"],
                                            "divergence": "wrong_span"}} for i in range(60)]}
        data["transfer"] = [{"state_id": f"s{i}", "answers": {m: {"correct": m != "m1" and i % 2 == 0}
                                                               for m in MODELS}} for i in range(60)]
        result = ev.read_c6(data, COMBO)
        m2 = result["per_model"]["m2"]
        self.assertEqual((m2["pairs"], m2["transfers"]), (60, 30))
        self.assertAlmostEqual(m2["baseline_share"], 6 / 600)  # 6 violations of 600 queries at depth 1
        self.assertEqual(m2["verdict"], "above_0")
        self.assertEqual(result["per_model"]["m1"]["pairs"], 0)  # the source model is not its own recipient
        self.assertEqual(result["corpus_verdict"], "confirmed")

    def test_c6_few_baseline_events(self):
        """PLAN_REVIEW_FIXES.md, Задача 18 (REVIEW.md, finding 10): with fewer than 5 events on the baseline side the
        difference is read by the small-events rule (nir3_protocol.md §8): the Wilson interval of the baseline
        (3 of 60: up to 0.137) against the lower bootstrap bound of the transfer share, not by the bootstrap of the
        difference."""
        def m2_of(violated):
            data = synthetic(questions=60, contexts=30)
            for m in MODELS:  # S2 asked one state of depth 1 on each question; 3 of them violate
                data["runs"][m] = {(COMBO, "S2"): {i: run(q=[1] if i in (0, 20, 40) else [], by_depth={"1": 1})
                                                   for i in range(60)}}
            data["mins"] = {"m1": [{"type": "min", "combo": COMBO, "input_index": i, "context_cluster": f"c{i % 30}",
                                    "class": "single_step", "fully_checked": None, "recertified": True,
                                    "minimal": {"state_id": f"s{i}", "length": 1, "families": ["f"],
                                                "positions": ["p"], "divergence": "wrong_span"}} for i in range(60)]}
            data["transfer"] = [{"state_id": f"s{i}", "answers": {m: {"correct": m == "m1" or i >= violated}
                                                                   for m in MODELS}} for i in range(60)]
            return ev.read_c6(data, COMBO)["per_model"]["m2"]
        upper = reading.wilson(3, 60)[1]
        few = m2_of(10)  # 10 of 60 transferred: the bootstrap of the difference lies above 0, the rule does not show it
        self.assertEqual((few["pairs"], few["transfers"], few["baseline_share"]), (60, 10, 0.05))
        self.assertEqual(reading.sign(few["difference"]["ci95"]), "above_0")  # the former reading
        self.assertLess(few["transfer_share"]["ci95"][0], upper)
        self.assertEqual(few["verdict"], "few_events")
        shown = m2_of(15)  # 15 of 60: the lower bound of the transfer share is above the Wilson bound of the baseline
        self.assertGreater(shown["transfer_share"]["ci95"][0], upper)
        self.assertEqual(shown["verdict"], "above_0")


class ChainsTest(unittest.TestCase):
    def test_c4_and_c5(self):
        data = synthetic(questions=12, contexts=6)
        def item(model, i, state, length, combo=COMBO):
            return {"type": "min", "combo": combo, "input_index": i, "context_cluster": f"c{i % 6}",
                    "class": "single_step" if length == 1 else "interaction", "fully_checked": None if length == 1
                    else True, "recertified": True,
                    "minimal": {"state_id": state, "length": length, "families": ["a"] * length,
                                "positions": ["p"] * length, "divergence": "wrong_span"}}
        data["mins"] = {"m1": [item("m1", 1, "s1", 1), item("m1", 2, "s2", 2), item("m1", 6, "s6", 1)],
                        "m2": [item("m2", 1, "s1", 1), item("m2", 3, "s3", 2, combo="R2|P-wide")]}
        result = ev.read_c4(data, COMBO)
        self.assertEqual((result["all"]["chains"], result["all"]["interaction"]), (3, 1))  # s1 counted once
        self.assertEqual(result["all"]["lengths"], {"1": 2, "2": 1})
        self.assertEqual(result["chain_questions"]["chains"], 2)  # question 6 has no state of depth 2
        self.assertEqual(result["per_model"]["m2"]["chains"], 1)
        self.assertEqual(result["all"]["families"], {"a": 2, "a+a": 1})
        c5 = ev.read_c5("sberquad_val_eval")
        self.assertTrue(c5["both_factors_above_1"])
        self.assertAlmostEqual(c5["combos"][COMBO]["factors"]["total"], 34009265 / 13217, places=3)


if __name__ == "__main__":
    unittest.main()
