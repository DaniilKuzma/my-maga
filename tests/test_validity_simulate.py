"""validity/simulate.py (research/validity.md §9): the populations have the shares asked for, a corpus is drawn and labelled by
§3, the scenarios are those of the document."""
import unittest
from unittest import mock

import numpy as np

import validity
from validity import estimate as e, simulate as s


def small(_):
    """120 contexts × 3 layers × 4 tests × 3 models; a third of the pairs of the first model are violations."""
    rng = np.random.default_rng(0)
    rows = [(c, 12 * c + 4 * g + k, g, int(rng.random() < (.3, .1, .1)[m]), m)
            for c in range(120) for g in range(3) for k in range(4) for m in range(3)]
    return np.array(rows), 120, 1440, ("mbert_squad1", "b", "c")


@mock.patch.object(s, "load", small)
class PopulationTest(unittest.TestCase):
    def make(self, **options):
        return s.Population(np.random.default_rng(1), size="E", n=(20, 20, 30), **options)

    def test_the_shares_of_the_plan(self):
        p = self.make()
        many = np.mean([p.totals(p.draw_labels(np.random.default_rng(i))[0]) for i in range(200)], axis=0)
        np.testing.assert_allclose(many[e.VALID, e.BROKEN] / many[e.MASS, e.BROKEN], s.PLAN[0], atol=.02)
        np.testing.assert_allclose(many[e.VALID].sum(0) / many[e.MASS].sum(0), s.PLAN[1], atol=.02)

    def test_the_share_of_broken_tests_and_the_odds(self):
        for broken in (.1, .5, .9):
            for odds in (.25, 1, 4):
                p = self.make(broken=broken, odds=odds)
                self.assertAlmostEqual((p.q * p.N).sum() / p.N.sum(), 1 - broken, places=9)
                np.testing.assert_allclose(p.a / (1 - p.a) / (p.clean / (1 - p.clean)), odds, rtol=1e-6)

    def test_a_test_has_one_label(self):
        for options in ({}, {"rho": .5}, {"labeller": ((.1, .1), (.3, .1))}, {"copies": 5}):
            p = self.make(**options)
            labels, _ = p.draw_labels(np.random.default_rng(3))
            seen = {}
            for t, y in zip(p.test, labels):
                self.assertEqual(seen.setdefault(t, y), y)

    def test_a_correlated_context_keeps_the_shares(self):
        p = self.make(rho=.5)
        u = s.rho_uniform(np.random.default_rng(0), .5, np.repeat(np.arange(4000), 5), 4000)
        self.assertAlmostEqual(u.mean(), .5, delta=.02)
        self.assertAlmostEqual((u < .1).mean(), .1, delta=.01)
        self.assertGreater(np.corrcoef(u.reshape(-1, 5).T)[0, 1], .4)
        self.assertEqual(len(p.draw_labels(np.random.default_rng(0))[0]), len(p.test))

    def test_a_labelled_corpus(self):
        """The pairs drawn belong to their context and cell, are distinct, and as many as asked for (or all)."""
        p, rng = self.make(), np.random.default_rng(2)
        pick, mass = p.draw(rng, 90)
        for cells, n in (([0], 20), ([2], 10 ** 6), ([0, 1, 2], 50), (list(range(6)), 200)):
            copy, pair = p.label(rng, pick, mass, cells, n)
            self.assertEqual(len(pair), min(n, mass[:, cells].sum()))
            self.assertEqual(len(set(zip(copy, pair))), len(pair))
            self.assertTrue(np.isin(p.cell[pair], cells).all())
            np.testing.assert_array_equal(p.context[pair], pick[copy])
        table = p.tables(rng, pick, mass, lambda i: np.ones(len(i), bool))
        np.testing.assert_array_equal(table.sum(0)[e.LABELLED], [[20, 20, 30], [20, 20, 30]])
        np.testing.assert_array_equal(table[:, e.MASS].reshape(-1, 6), mass)
        self.assertTrue((table[:, e.LABELLED] <= table[:, e.MASS]).all())

    def test_the_draw_is_uniform_over_the_pairs(self):
        p, rng = self.make(), np.random.default_rng(4)
        pick = np.arange(p.contexts)
        hits = np.bincount(np.concatenate([p.label(rng, pick, p.mass, [3, 4], 100)[1] for _ in range(3000)]), minlength=len(p.test))
        cell = np.isin(p.cell, [3, 4])
        self.assertEqual(hits[~cell].sum(), 0)
        self.assertAlmostEqual(hits[cell].std() / (hits[cell].mean() ** .5), 1, delta=.15)

    def test_the_estimate_is_centred_on_the_truth(self):
        p = self.make()
        labels, _ = p.draw_labels(np.random.default_rng(5))
        truth = float(e.quantities(p.totals(labels))["theta_all"])
        rng, got = np.random.default_rng(6), []
        for _ in range(500):
            table = p.tables(rng, *p.draw(rng, p.contexts), labels.__getitem__)
            got.append(float(e.quantities(table.sum(0))["theta_all"]))
        self.assertLess(abs(np.mean(got) - truth), 4 * np.std(got) / 500 ** .5 + .003)

    def test_possible_shares_only(self):
        p = self.make()
        a, q, clean, _ = s.posterior_shares(p, np.random.default_rng(0))
        np.testing.assert_allclose(clean * (p.N - p.any) + a * p.any, q * p.N)
        self.assertTrue(((clean >= 0) & (clean <= 1)).all())


class ScenarioTest(unittest.TestCase):
    def test_the_list_of_the_document(self):
        names = list(s.scenarios())
        self.assertEqual([n[:2] for n in names], [f"{i:02d}" for i in range(1, 28)] + ["G1", "G2", "G3", "G4"])
        self.assertEqual([round(x) for x in s.TARGET], [6877, 5290, 17632])
        self.assertEqual({2 * sum(v) for v in s.BUDGETS.values()}, set(s.BUDGETS))

    def test_the_repetitions_have_their_own_seeds(self):
        first = {s.generator(p, i, r).integers(2 ** 60) for p in s.PURPOSE for i in (1, 2) for r in (0, 1, s.POPULATION)}
        self.assertEqual(len(first), 24)
        self.assertEqual(s.generator("choice", 1, 0).integers(2 ** 60), s.generator("choice", 1, 0).integers(2 ** 60))


if __name__ == "__main__":
    unittest.main()
