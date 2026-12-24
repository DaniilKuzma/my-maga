"""validity/estimate.py (research/validity.md §2–4, §9.1): the example of §4, the edge cases, the refusals and the negative
controls. No files of the project are read."""
import random
import unittest

import numpy as np

from tests.test_validity import EXAMPLE
import validity
from validity import estimate as e

FAST = {"resamples": 400}


def corpus(contexts=300, valid=(.9, .7, .2), sound=(.05, .05, .05), broken=(.3, .3, .3), seed=1):
    """One model; every context has two tests of each layer. A valid test fails with the probability sound[g], a broken one
    with broken[g]. -> pairs, labels of all tests."""
    r, pairs, labels = random.Random(seed), {}, {}
    for c in range(contexts):
        for g, layer in enumerate(validity.LAYERS):
            for k in range(2):
                t = f"{c}-{layer}-{k}"
                labels[t] = r.random() < valid[g]
                pairs["m", t] = (f"c{c}", layer, r.random() < (sound if labels[t] else broken)[g])
    return pairs, labels


def sample(pairs, violation, n=None, seed=2, among=None):
    """n random pairs of every layer from the violations or from the other pairs, weight 1; n = None — all of them."""
    out = {}
    for layer in validity.LAYERS:
        keys = sorted(k for k, p in pairs.items() if p[1] == layer and (among == "all" or bool(p[2]) == violation))
        out.update(dict.fromkeys(keys if n is None else random.Random(f"{seed}{layer}").sample(keys, min(n, len(keys))), 1))
    return out


def full(pairs, labels, **options):
    return e.count(pairs, sample(pairs, True), sample(pairs, False), labels, **options)


def total(counts):
    return sum(b.sum(0) for b in counts.blocks)


class ExampleTest(unittest.TestCase):
    """Every number of §4, from the ten tests."""

    def setUp(self):
        self.pairs = {("m", t): (t, g, not test) for t, g, source, test, _ in EXAMPLE if source}
        self.labels = {t: bool(v) for t, _, _, _, v in EXAMPLE}
        self.expected = {"naive_ALLOW": 1 / 2, "naive_all": 5 / 9, "gap_naive": 1 / 18, "theta_ALLOW": 1 / 3, "theta_all": 1 / 5,
                         "gap_corrected": -2 / 15, "blind_ALLOW": 1 / 2, "blind_all": 8 / 15, "gap_blind": 1 / 30,
                         "numerator_ALLOW": 1 / 4, "numerator_all": 1 / 9, "false_alarms_ALLOW": 1 / 2,
                         "false_alarms_all": 4 / 5, "recall_ALLOW": 1}

    def test_the_numbers_of_the_document(self):
        q = e.quantities(total(full(self.pairs, self.labels)))
        for name, value in self.expected.items():
            self.assertAlmostEqual(float(q[name]), value, places=12, msg=name)

    def test_the_second_sample_from_all_pairs_gives_the_same(self):
        c = e.count(self.pairs, sample(self.pairs, True), sample(self.pairs, None, among="all"), self.labels, second="all")
        q = e.quantities(total(c), "all")
        for name, value in self.expected.items():
            self.assertAlmostEqual(float(q[name]), value, places=12, msg=name)

    def test_ten_tests_are_too_few_for_an_interval(self):
        r = e.estimate(full(self.pairs, self.labels), **FAST)
        self.assertTrue(r["refused"]["ALLOW"] and r["refused"]["all"])
        self.assertIsNone(r["interval"]["theta_all"])
        self.assertAlmostEqual(r["point"]["theta_all"], 1 / 5)
        self.assertEqual(set(r["unseen"]), {"DEFER", "REJECT"})  # violations labelled, none of them valid
        self.assertEqual(r["unseen"]["REJECT"], {"labelled": 2, "valid_share_up_to": 1.0})


class EstimateTest(unittest.TestCase):
    def test_all_labelled_is_the_direct_count(self):
        pairs, labels = corpus()
        q = e.quantities(total(full(pairs, labels)))
        for name, layers in (("ALLOW", ("ALLOW",)), ("all", validity.LAYERS)):
            good = [p for (_, t), p in pairs.items() if labels[t] and p[1] in layers]
            self.assertAlmostEqual(float(q[f"theta_{name}"]), sum(p[2] for p in good) / len(good), places=12)

    def test_a_sample_is_unbiased_and_a_census_has_the_same_design_everywhere(self):
        pairs, labels = corpus()
        truth = float(e.quantities(total(full(pairs, labels)))["theta_all"])
        got = [float(e.quantities(total(e.count(pairs, sample(pairs, True, 30, s), sample(pairs, False, 60, s), labels)))["theta_all"])
               for s in range(200)]
        self.assertLess(abs(np.mean(got) - truth), 4 * np.std(got) / 200 ** .5 + .002)
        for design in e.DESIGNS:  # when everything is labelled the three designs are one count
            self.assertAlmostEqual(float(e.quantities(total(full(pairs, labels)), design=design)["theta_all"]), truth, places=12)

    def test_the_designs_by_hand(self):
        t = np.zeros((3, 2, 3))
        t[e.MASS] = [[10, 0, 30], [40, 0, 20]]
        t[e.LABELLED] = [[2, 0, 6], [6, 0, 2]]
        t[e.VALID] = [[1, 0, 2], [5, 0, 1]]
        q = lambda d: float(e.quantities(t, design=d)["theta_all"])
        self.assertAlmostEqual(q("subset"), 3 / 9)                                      # valid violations / valid labelled
        self.assertAlmostEqual(q("outcome"), (3 * 40 / 8) / (3 * 40 / 8 + 6 * 60 / 8))  # expansion by the outcome
        self.assertAlmostEqual(q("layers"), (5 + 10) / (5 + 10 + 40 * 5 / 6 + 10))      # by the outcome and the layer

    def test_weights(self):
        """A pair of weight 3 is three pairs of weight 1."""
        pairs = {("m", t): (t, "ALLOW", t < 4) for t in range(12)}
        labels = {t: t % 4 != 0 for t in range(12)}
        rest = {("m", t): 1 for t in range(4, 12)}
        q = e.quantities(total(e.count(pairs, {("m", 0): 3, ("m", 1): 1}, rest, labels)))
        self.assertAlmostEqual(float(q["theta_ALLOW"]), 1 / (1 + 6))

    def test_models_and_all_of_them_together(self):
        pairs, labels = corpus()
        pairs.update({("n", t): (c, g, not v) for (_, t), (c, g, v) in list(pairs.items()) if int(t.split("-")[0]) < 150})
        r = e.by_model(pairs, sample(pairs, True), sample(pairs, False), labels, **FAST)
        self.assertEqual(set(r), {"m", "n", None})
        for m, x in r.items():
            good = [p for (model, t), p in pairs.items() if labels[t] and m in (None, model)]
            self.assertAlmostEqual(x["point"]["theta_all"], sum(p[2] for p in good) / len(good))

    def test_a_test_of_two_models_is_one_test_for_the_refusal(self):
        pairs = {(m, t): (t, "ALLOW", t < 12) for m in "mn" for t in range(60)}
        c = full(pairs, dict.fromkeys(range(60), True))
        self.assertEqual((c.labels[0, e.BROKEN, 0], c.labels[2, e.BROKEN, 0]), (12, 24))

    def test_a_pair_outside_the_frame_of_its_sample(self):
        pairs, labels = corpus(20)
        clean, broken = next(iter(sample(pairs, False))), next(iter(sample(pairs, True)))
        for a, b in (({clean: 1}, {}), ({}, {broken: 1}), ({broken: 0}, {})):
            with self.assertRaises(ValueError):
                e.count(pairs, a, b, labels)


class IntervalTest(unittest.TestCase):
    def test_the_seed_and_both_methods(self):
        c = full(*corpus())
        for method in e.METHODS:
            a, b = (e.estimate(c, method=method, **FAST) for _ in range(2))
            self.assertEqual(a, b)
            low, high = a["interval"]["theta_all"]
            self.assertTrue(0 < low < a["point"]["theta_all"] < high < 1)
        with self.assertRaises(ValueError):
            e.interval(.1, np.array([.1, .2]), "bca", True)

    def test_a_block_of_one_repeated_context_has_no_spread(self):
        block = np.tile(np.arange(18.).reshape(1, 3, 2, 3), (7, 1, 1, 1))
        got = e.resample(block, 5, np.random.default_rng(0))
        np.testing.assert_allclose(got, np.broadcast_to(block.sum(0), got.shape))

    def test_the_bootstrap_deviation_against_repeated_corpora(self):
        """The deviation of the resamples is that of the estimate over new corpora with new samples."""
        got, own = [], []
        for s in range(150):
            pairs, labels = corpus(150, seed=s)
            c = e.count(pairs, sample(pairs, True, 25, s), sample(pairs, False, 50, s), labels)
            got.append(float(e.quantities(total(c))["theta_all"]))
            if s < 30:
                own.append(e.quantities(e.resample(c.blocks[0], 300, np.random.default_rng(s)))["theta_all"].std())
        self.assertLess(abs(np.mean(own) / np.std(got) - 1), .25)

    def test_labels_of_other_contexts_are_a_block_of_their_own(self):
        pairs, labels = corpus()
        far = {f"far-{layer}-{k}": (f"x{k}", layer) for layer in validity.LAYERS for k in range(40)}
        labels.update({t: int(t.rsplit("-", 1)[1]) % 2 == 0 for t in far})
        c = e.count(pairs, sample(pairs, True), {(None, t): 1 for t in far}, labels, "all", far)
        self.assertEqual([len(b) for b in c.blocks], [300, 40])
        q = e.quantities(total(c), "all")
        errors = sum(p[2] and labels[t] for (_, t), p in pairs.items())
        self.assertAlmostEqual(float(q["theta_all"]), errors / (len(pairs) / 2))


class EdgeTest(unittest.TestCase):
    def test_no_labels(self):
        pairs, _ = corpus()
        r = e.estimate(e.count(pairs, {}, {}, {}), **FAST)
        self.assertIsNone(r["point"]["theta_all"])
        self.assertIsNone(r["interval"]["theta_all"])
        self.assertIsNotNone(r["interval"]["naive_all"])  # the naive rate needs no labels
        self.assertIn("a layer has pairs and no labels", r["refused"]["all"])

    def test_labels_missing_in_one_layer(self):
        pairs, labels = corpus()
        broken = {k: 1 for k in sample(pairs, True) if pairs[k][1] != "REJECT"}
        r = e.estimate(e.count(pairs, broken, sample(pairs, False), labels), **FAST)
        self.assertIsNone(r["point"]["theta_all"])
        self.assertIsNotNone(r["interval"]["theta_ALLOW"])

    def test_no_valid_tests(self):
        pairs, labels = corpus()
        r = e.estimate(full(pairs, dict.fromkeys(labels, False)), **FAST)
        self.assertIsNone(r["point"]["theta_all"])
        self.assertIsNone(r["interval"]["theta_all"])

    def test_no_valid_violations_is_a_refusal_not_a_zero_interval(self):
        pairs, labels = corpus()
        labels = {t: v and not pairs["m", t][2] for t, v in labels.items()}
        for method in e.METHODS:
            r = e.estimate(full(pairs, labels), method=method, **FAST)
            self.assertEqual(r["point"]["theta_all"], 0)
            self.assertIsNone(r["interval"]["theta_all"])
            self.assertEqual(set(r["unseen"]), set(validity.LAYERS))

    def test_the_threshold_of_ten_valid_violations(self):
        pairs = {("m", t): (t, "ALLOW", t < 50) for t in range(200)}
        for n, refused in ((9, True), (10, False)):
            r = e.estimate(full(pairs, {t: t >= 50 or t < n for t in range(200)}), **FAST)
            self.assertEqual(bool(r["refused"]["ALLOW"]), refused)

    def test_all_valid_is_the_naive_rate(self):
        pairs, labels = corpus()
        r = e.estimate(full(pairs, dict.fromkeys(labels, True)), **FAST)
        for s in e.SETS:
            for q in ("theta", "numerator", "blind"):
                self.assertAlmostEqual(r["point"][f"{q}_{s}"], r["point"][f"naive_{s}"])
                np.testing.assert_allclose(r["interval"][f"{q}_{s}"], r["interval"][f"naive_{s}"])

    def test_an_empty_layer_takes_no_part(self):
        pairs, labels = corpus()
        part = {k: p for k, p in pairs.items() if p[1] != "DEFER"}
        r = e.estimate(full(part, labels), **FAST)
        self.assertEqual(r["refused"], {"ALLOW": [], "all": []})
        good = [p for (_, t), p in part.items() if labels[t]]
        self.assertAlmostEqual(r["point"]["theta_all"], sum(p[2] for p in good) / len(good))

    def test_a_layer_without_violations(self):
        pairs, labels = corpus()
        pairs = {k: (c, g, v and g != "DEFER") for k, (c, g, v) in pairs.items()}
        self.assertIsNotNone(e.estimate(full(pairs, labels), **FAST)["interval"]["theta_all"])


class ControlTest(unittest.TestCase):
    """The correction closes the gap only with labels that know something."""

    def setUp(self):  # valid tests fail equally often in all layers, broken tests far more often: the gap is made by the defects
        self.pairs, self.labels = corpus(1500, valid=(.9, .7, .1), broken=(.4, .4, .4))

    def gaps(self, labels):
        q = e.quantities(total(full(self.pairs, labels)))
        return float(q["gap_naive"]), float(q["gap_corrected"]), float(q["gap_blind"])

    def test_true_labels_close_the_gap(self):
        naive, corrected, blind = self.gaps(self.labels)
        self.assertGreater(naive, .1)  # .9/.7/.1 of the tests are valid, .05 and .4 of them fail: .20 - .085
        self.assertLess(abs(corrected), .03)
        self.assertGreater(blind, 2 * abs(corrected))

    def test_shuffled_labels_leave_it(self):
        tests, values = sorted(self.labels), [self.labels[t] for t in sorted(self.labels)]
        random.Random(validity.SEEDS["shuffle"]).shuffle(values)
        naive, corrected, _ = self.gaps(dict(zip(tests, values)))
        self.assertLess(abs(corrected - naive), .04)

    def test_labels_that_know_only_the_layer_are_the_blind_correction(self):
        r = random.Random(5)
        labels = {t: r.random() < {"ALLOW": .9, "DEFER": .7, "REJECT": .1}[t.split("-")[1]] for t in self.labels}
        _, corrected, blind = self.gaps(labels)
        self.assertLess(abs(corrected - blind), .04)


if __name__ == "__main__":
    unittest.main()
