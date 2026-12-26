"""What a selection keeps and the layers of the labels (validity/selection.py) on hand-made tests."""
import unittest

import numpy as np

from scripts import validity_signals as signals
from validity import selection as s


def tests(n=60):
    """Every second test is valid, every third has one violation, the weight of a test is 1 or 3."""
    return [{"test": str(k), "context": k // 2, "w": 1 + 2 * (k % 5 == 0), "pairs": 2, "good": k % 2 == 0, "failed": int(k % 3 == 0), "broken": [1.] * (k % 3 == 0)} for k in range(n)]


class SelectionTest(unittest.TestCase):
    def test_the_shares(self):
        rows = tests(120)
        mask = [r["good"] or k % 4 == 1 for k, r in enumerate(rows)]
        got = s.selections(rows, {"ALLOW": [True] * 120, "some": mask}, resamples=200)
        w = sum(r["w"] for r in rows)
        self.assertAlmostEqual(got["some"]["coverage"][0], sum(r["w"] for r, y in zip(rows, mask) if y) / w)
        self.assertEqual((got["some"]["test_recall"][0], got["ALLOW"]["coverage"][0]), (1, 1))
        self.assertAlmostEqual(got["ALLOW"]["error_precision"][0], .5)
        self.assertAlmostEqual(got["some"]["error_precision"][0], 20 / 30)
        self.assertAlmostEqual(got["some"]["difference"]["error_precision"][0], 20 / 30 - .5)
        self.assertEqual(got["some"]["labelled_violations"], 30)

    def test_little_data(self):
        rows = tests(120)
        got = s.selections(rows, {"ALLOW": [True] * 120, "few": [k < 10 for k in range(120)]}, resamples=50)["few"]
        self.assertIsNone(got["test_precision"])
        self.assertIsNotNone(got["test_recall"])  # the denominator is all the valid tests
        self.assertIsNone(s.defects(rows, [k < 10 for k in range(120)])["share"])

    def test_allocation(self):
        self.assertEqual(s.allocation([100, 100], [1, 3], 40).tolist(), [10, 30])
        self.assertEqual(s.allocation([10, 1000], [30, 1], 100).tolist(), [10, 90])
        self.assertEqual(s.allocation([100, 100], [0, 1], 40).tolist(), [2, 38])

    def test_a_useful_signal_makes_the_interval_narrower_and_a_random_one_does_not(self):
        rng = np.random.default_rng(3)
        rows = [{"test": str(k), "context": k, "w": 4., "pairs": 1, "good": (k % 2 == 0) == (rng.random() < .95), "failed": int(rng.random() < .3), "broken": []} for k in range(4000)]
        got = s.layers(rows, {"useful": [int(r["test"]) % 2 for r in rows], "control": [s.thirds(r["test"]) for r in rows]}, (800,), resamples=20)[800]
        self.assertGreater(got["useful"]["labels_only"][0], 1.2)
        self.assertAlmostEqual(got["control"]["labels_only"][0], 1, delta=.03)
        self.assertGreater(got["useful"]["labels_only"][0], got["useful"]["full"][0])

    def test_the_only_reason(self):
        row = lambda codes, reparse: {"codes": codes, "reparse": reparse}
        self.assertEqual([signals.sole(row(*x)) for x in ((["morphology"], True), (["morphology"], False), (["parser_disagreement"], False), (["a", "b"], True), ([], True))],
                         ["morphology", None, "parser_disagreement", None, None])

    def test_the_document_and_the_second_way(self):
        import json
        from scripts import validity_selection as v
        text = v.ROOT.joinpath("research/validity.md").read_text(encoding="utf-8")
        got = v.tables()
        self.assertEqual(len(got), 6)
        self.assertEqual([line for x in got for line in x if line not in text], [])
        again = json.loads((v.OUT / "recount.json").read_text(encoding="utf-8"))["largest_disagreement"]
        self.assertTrue(all(x < 1e-9 for k, x in again.items() if k.endswith("value")))


if __name__ == "__main__":
    unittest.main()
