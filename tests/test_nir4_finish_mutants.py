"""Tests against the mutations of the scientific core that survived (THIRD_REVIEW.md, finding 10; PLAN_NIR4_FINISH.md,
Задача 4, item 8).

One test per mutation O1, M2, O3, M3, M4, M5 (nir2/oracle.py, nir2/metrics.py) and N1 (nir3/minimize.py): synthetic
inputs with known answers, no file of .cache/ and none left out of git, so they run in CI. Each passes on the code and
fails on its mutation; scripts/review2.py mutations --series "Доработка комплекса" applies every mutation to a copy of
its module and runs the tests named for it -> outputs/nir4/finish/mutations.json.
"""
from __future__ import annotations

import unittest

import numpy as np

from nir2 import metrics, oracle
from nir3 import minimize


def record(context, source_correct, violation, consistent=None, divergence=None):
    consistent = (not violation) if consistent is None else consistent
    return {"context_cluster": context, "source_correct": source_correct, "violation": violation,
            "consistent": consistent, "divergence": divergence if not consistent else None,
            "test_em": 0.0, "test_f1": 0.0, "source_em": float(source_correct), "source_f1": float(source_correct),
            "degradation": 0.0}


class OracleMutantsTest(unittest.TestCase):
    def test_o1_f1_counts_repeated_tokens(self):
        """Token F1 on multisets: «а а б» against «а а» — common 2, precision 2/3, recall 1 → 0.8 (on sets — 0.4)."""
        self.assertAlmostEqual(oracle.token_f1("а а б", "а а"), 0.8)
        self.assertEqual(oracle.score("а а б", ["а а", "в"]), (0.0, 0.8))

    def test_o3_touching_spans_do_not_overlap(self):
        """[0, 5) and [5, 8) touch, they do not overlap; [0, 6) and [5, 8) do."""
        self.assertFalse(oracle.overlaps(0, 5, 5, 8))
        self.assertFalse(oracle.overlaps(5, 8, 0, 5))
        self.assertTrue(oracle.overlaps(0, 6, 5, 8))


class MetricsMutantsTest(unittest.TestCase):
    def corpus(self, weights):
        corpus = metrics.Corpus(["a", "b"], count=3)
        corpus.weights = np.array(weights, dtype=float)
        return corpus

    def test_m2_the_denominator_is_resampled(self):
        """Context a: one correct source, violated; context b: three correct sources. A resample with a twice and b
        never gives 2/2 = 1.0 (with the denominator of the sample, 2/4 = 0.5)."""
        corpus = self.corpus([[2, 0], [0, 2], [1, 1]])
        records = [record("a", True, True, divergence="wrong_span")] + [record("b", True, False) for _ in range(3)]
        result, draws = metrics.group(corpus, records)
        self.assertEqual(result["violation_rate"]["value"], 0.25)
        self.assertEqual([round(float(v), 4) for v in draws["violation_rate"]], [1.0, 0.0, 0.25])

    def test_m3_one_side_with_little_data_marks_the_difference(self):
        a = {"violation_rate": {"value": 0.1, "low_data": True}}
        b = {"violation_rate": {"value": 0.3}}
        draws = {"violation_rate": np.array([0.1, 0.2])}
        entry = metrics.difference(a, b, draws, {"violation_rate": np.array([0.3, 0.5])}, "violation_rate")
        self.assertEqual(entry, {"value": 0.2, "ci95": [0.2025, 0.2975], "low_data": True})
        both = metrics.difference(b, b, {"violation_rate": np.array([0.3])}, {"violation_rate": np.array([0.3])},
                                  "violation_rate")
        self.assertNotIn("low_data", both)

    def test_m4_contexts_are_distinct_clusters(self):
        corpus = self.corpus([[1, 1]])
        records = [record("a", True, False), record("a", True, False), record("b", False, False)]
        result, _ = metrics.group(corpus, records)
        self.assertEqual((result["tests"], result["contexts"]), (3, 2))

    def test_m5_the_interval_leaves_out_nan_and_inf(self):
        self.assertEqual(metrics.interval(np.array([1.0, np.nan, 2.0, np.inf, -np.inf])), [1.025, 1.975])
        self.assertIsNone(metrics.interval(np.array([np.nan, np.inf])))


class Predicate:
    """A monotone test of subchains: a violation when the part holds one of the sets of `family`."""

    def __init__(self, family):
        self.family, self.asked = [frozenset(f) for f in family], []

    def test(self, chain_, part, counts):
        self.asked.append(tuple(part))
        violated = any(f <= set(part) for f in self.family)
        return minimize.VIOLATION if violated else minimize.NO, None, None


class MinimizeMutantsTest(unittest.TestCase):
    def test_n1_ddmin_keeps_the_granularity_after_a_complement(self):
        """ddmin of Zeller and Hildebrandt (fig. 5): after a violating complement the granularity becomes max(n − 1, 2).
        On seven steps with the 1-minimal violating sets {0, 3, 4}, {1, 6}, {2, 4}: [1, 6] after 15 distinct tests
        (with n = 2 after a complement — [2, 4] after 17)."""
        test = Predicate([{0, 3, 4}, {1, 6}, {2, 4}])
        found = minimize.Minimizer.ddmin(test, None, list(range(7)), {})
        self.assertEqual(found, [1, 6])
        self.assertEqual(len(set(test.asked)), 15)


if __name__ == "__main__":
    unittest.main()
