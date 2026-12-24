"""research/validity.md: the seeds of the document are those of the package; the example of §4 by the formulas and by a direct
count."""
from fractions import Fraction as F
import unittest

import validity

# test, layer, source correct, test correct, valid (research/validity.md §4)
EXAMPLE = [(1, "ALLOW", 1, 1, 1), (2, "ALLOW", 1, 0, 1), (3, "ALLOW", 1, 1, 1), (4, "ALLOW", 1, 0, 0),
           (5, "DEFER", 1, 1, 1), (6, "DEFER", 1, 0, 0), (7, "REJECT", 1, 0, 0), (8, "REJECT", 1, 0, 0),
           (9, "REJECT", 1, 1, 1), (10, "REJECT", 0, 1, 1)]


class DocumentTest(unittest.TestCase):
    def test_the_seeds_and_the_layers(self):
        text = validity.DOCUMENT.read_text(encoding="utf-8")
        for seed in validity.SEEDS.values():
            self.assertIn(str(seed), text)
        self.assertIn("g ∈ {%s}" % ", ".join(validity.LAYERS), text)


class ExampleTest(unittest.TestCase):
    def setUp(self):
        self.n, self.v, self.a, self.b = {}, {}, {}, {}
        for g in validity.LAYERS:
            base = [r for r in EXAMPLE if r[1] == g and r[2]]
            broken = [r for r in base if not r[3]]
            self.n[g], self.v[g] = len(base), len(broken)
            self.a[g], self.b[g] = F(sum(r[4] for r in broken), len(broken)), F(sum(r[4] for r in base), len(base))

    def theta(self, layers, a, b):
        return sum(self.v[g] * a[g] for g in layers) / sum(self.n[g] * b[g] for g in layers)

    def test_the_table_of_the_layers(self):
        self.assertEqual([(self.n[g], self.v[g], self.a[g], self.b[g]) for g in validity.LAYERS],
                         [(4, 2, F(1, 2), F(3, 4)), (2, 1, 0, F(1, 2)), (3, 2, 0, F(1, 3))])

    def test_the_corrected_rate_two_ways(self):
        for layers, expected in ((("ALLOW",), F(1, 3)), (validity.LAYERS, F(1, 5))):
            valid = [r for r in EXAMPLE if r[1] in layers and r[2] and r[4]]
            self.assertEqual(F(sum(not r[3] for r in valid), len(valid)), expected)
            self.assertEqual(self.theta(layers, self.a, self.b), expected)

    def test_the_other_numbers(self):
        n, v, a = self.n, self.v, self.a
        self.assertEqual((F(v["ALLOW"], n["ALLOW"]), F(sum(v.values()), sum(n.values()))), (F(1, 2), F(5, 9)))
        self.assertEqual((self.theta(("ALLOW",), self.b, self.b), self.theta(validity.LAYERS, self.b, self.b)),
                         (F(1, 2), F(8, 15)))  # blind to the outcome
        errors = {g: v[g] * a[g] for g in validity.LAYERS}
        self.assertEqual((errors["ALLOW"] / n["ALLOW"], sum(errors.values()) / sum(n.values())), (F(1, 4), F(1, 9)))
        self.assertEqual((1 - errors["ALLOW"] / v["ALLOW"], 1 - sum(errors.values()) / sum(v.values())), (F(1, 2), F(4, 5)))
        self.assertEqual(errors["ALLOW"] / sum(errors.values()), 1)
        self.assertEqual(F(sum(r[2] - r[3] for r in EXAMPLE), len(EXAMPLE)), F(2, 5))


if __name__ == "__main__":
    unittest.main()
