import unittest

from scripts import validity_judge as j


class JudgeTest(unittest.TestCase):
    def test_parse_takes_every_number_once(self):
        self.assertEqual(j.parse("rucola", "1 101\n4 01", 5), {1: 1, 2: 0, 3: 1, 4: 0, 5: 1})
        self.assertEqual(j.parse("rublimp", "1 AB\n3 B", 3), {1: "A", 2: "B", 3: "B"})
        for text in ("1 10", "1 1011", "1 101\n3 1", "1 1x1"):
            with self.assertRaises(SystemExit):
                j.parse("rucola", text, 3)

    def test_rucola_scores(self):
        truth = {str(n): {"acceptable": int(n < 6), "error_type": "Syntax" if n < 8 else "Semantics"} for n in range(10)}
        answers = {str(n): int(n < 7) for n in range(10)}  # one Syntax sentence taken for acceptable
        got = j.rucola_scores(truth, answers)
        self.assertEqual((got["n"], got["accuracy"]), (10, 0.9))
        self.assertAlmostEqual(got["mcc"], (6 * 3) / (7 * 6 * 4 * 3) ** 0.5, places=4)
        self.assertEqual(got["by_type"], {"Semantics": {"n": 2, "right": 2}, "Syntax": {"n": 2, "right": 1},
                                          "acceptable": {"n": 6, "right": 6}})
        self.assertTrue(got["mcc_interval"][0] <= got["mcc"] <= got["mcc_interval"][1])

    def test_rublimp_scores(self):
        got = j.rublimp_scores({"x:1": "A", "x:2": "B", "y:1": "A"}, {"x:1": "A", "x:2": "A", "y:1": "A"})
        self.assertEqual((got["right"], got["n"], got["wrong_by_paradigm"]), (2, 3, {"x": 1}))


if __name__ == "__main__":
    unittest.main()
