"""The table and the comparisons of Задача 5 (validity/models.py) on hand-made pairs."""
import unittest

import numpy as np

from validity import estimate as e, models as v


def corpus(labels=None, weight=None):
    """40 contexts; model a breaks 12 tests of ALLOW and 20 of REJECT, b — half of them; every pair has a correct source."""
    pairs = {}
    for n in range(40):
        for g in ("ALLOW", "REJECT"):
            for k in range(3):
                broken = k == 0 and (n < 12 if g == "ALLOW" else n < 20)
                pairs["a", f"{g}{n}-{k}"] = f"c{n}", g, broken
                pairs["b", f"{g}{n}-{k}"] = f"c{n}", g, broken and n % 2 == 0
    tests = {t for _, t in pairs}
    labels = labels or {t: True for t in tests}
    return pairs, v.Corpus(pairs, weight or {t: 1 for t in tests}, labels, ["a", "b"], resamples=400)


class ModelsTest(unittest.TestCase):
    def test_every_test_valid_gives_the_usual_share(self):
        _, x = corpus()
        row = x.row("a")
        self.assertEqual((row["all"]["pairs"], row["all"]["violations"], row["all"]["labelled_tests"]), (240, 32, 240))
        for q in ("naive", "theta"):
            self.assertAlmostEqual(row["all"][q][0], 32 / 240)
            self.assertAlmostEqual(row["ALLOW"][q][0], 12 / 120)
        self.assertEqual(row["all"]["false_alarms"][0], 0)
        self.assertAlmostEqual(x.row(None)["all"]["theta"][0], 48 / 480)

    def test_the_rate_on_valid_tests_with_weights(self):
        pairs, _ = corpus()
        labels = {t: not (t.startswith("REJECT") and t.endswith("-0")) for _, t in pairs}  # every broken test of REJECT is not valid
        chosen = {t: 1 if t.endswith("-0") else 2 for _, t in pairs if t.endswith("-0") or t.endswith("-1")}
        _, x = corpus(labels, chosen)
        row = x.row("a")["all"]
        # ALLOW: 12 of 120 pairs; REJECT: no valid violation, among the 100 others 80 of 100 by the weights (20 of -0 with weight 1, 40 of -1 with 2)
        self.assertAlmostEqual(row["theta"][0], 12 / (120 + 100 * 80 / 100))
        self.assertAlmostEqual(row["false_alarms"][0], 20 / 32)
        self.assertEqual((row["labelled_violations"], row["valid_violations"]), (32, 12))

    def test_little_data(self):
        row = corpus()[1].row("b")
        self.assertIsNone(row["ALLOW"]["theta"])  # 6 valid violations
        self.assertIsNotNone(row["ALLOW"]["false_alarms"])  # all the violations are labelled
        self.assertIsNotNone(row["ALLOW"]["naive"])
        self.assertIsNone(row["gaps"]["gap_corrected"])

    def test_differences_and_the_family(self):
        _, x = corpus()
        rows = {m: x.row(m) for m in ("a", "b")}
        d = x.difference("a", "b", "all", rows)
        self.assertAlmostEqual(d["difference"], 16 / 240)
        self.assertTrue(d["interval"][0] > 0 and d["p"] < .01)
        self.assertIsNone(x.difference("a", "b", "ALLOW", rows))
        got = v.family([("E", "a", "b", d), ("E", "a", "c", None)])
        self.assertEqual([(y["shown"], y["p_holm"]) for y in got], [(True, 2 * d["p"]), (False, 1.)])

    def test_answers(self):
        rows = [("a", f"c{n}", "ALLOW", n < 10, (n < 8) - (n >= 38), 1) for n in range(40)]
        got = v.answers(rows, {"a": ["a"]}, resamples=200)["a"]
        self.assertAlmostEqual(got["all"]["changed"][0], .25)
        self.assertAlmostEqual(got["ALLOW"]["net_loss"][0], 6 / 40)

    def test_the_labels_of_a_test_of_ner_have_no_answer(self):
        key = {"corpora": {"NER": {"broken/ALLOW": {"size": 3, "tests": {"t": {"source": None, "step": "n1"}}}}}}
        fields = v.fields_of_tests(key, {"n1": {"id": "n1", "grammar": "MARKED", "meaning": "SAME", "note": ""}})["NER"]
        self.assertEqual(fields, {"t": {"grammar": "MARKED", "meaning": "SAME"}})
        self.assertEqual([v.valid(fields, r)["t"] for r in ("main", "second", "check")], [True, False, True])
        self.assertEqual(v.weights(key["corpora"]["NER"]), {"t": 3})

    def test_shuffled_labels_keep_the_usual_gap(self):
        pairs, _ = corpus()
        rng = np.random.default_rng(1)
        x = corpus({t: bool(rng.random() < .5) for t in sorted({t for _, t in pairs})})[1]
        got = x.shuffled()
        self.assertAlmostEqual(got["gap_corrected"]["mean"], got["gap_naive"]["mean"], delta=.01)
        self.assertAlmostEqual(got["gap_naive"]["mean"], float(e.quantities(x.of(None)[0])["gap_naive"]))

    def test_the_document_has_the_numbers_of_the_result(self):
        from scripts import validity_models_result as r
        text = r.ROOT.joinpath("research/validity.md").read_text(encoding="utf-8")
        got = r.tables()
        self.assertEqual([len(x) for x in got], [34, 34, 18])
        self.assertEqual([line for x in got for line in x if line not in text], [])

    def test_the_second_way_gives_the_same(self):
        import json
        from scripts import validity_models_result as r
        done, again = (json.loads((r.OUT / name).read_text(encoding="utf-8")) for name in ("result.json", "recount.json"))
        self.assertEqual((again["same_verdicts"], sum(x["shown"] for x in done["differences"]["main"])), (16, 11))
        self.assertTrue(all(x < 1e-9 for k, x in again["largest_disagreement"].items() if k.endswith("value")))

    def test_the_import_leaves_the_paths_of_the_first_packet(self):
        from scripts import validity_models_result as r, validity_packet as c, validity_tydi_result as tydi
        self.assertEqual(len(r.labels_of_a1()), 13655 + 566)
        self.assertIn("corpora", r.read_key())
        self.assertEqual((c.REVIEW, tydi.KEY), (c.TYDI / "review", c.TYDI / "review/key.json"))


if __name__ == "__main__":
    unittest.main()
