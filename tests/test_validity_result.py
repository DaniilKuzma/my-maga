"""validity/result.py and scripts/validity_tydi_result.py (research/validity.md §12.9) on invented labels with a known answer; the
recorded result is checked when it is there."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

import validity
from scripts import validity_packet as c, validity_recount as recount, validity_tydi_result as r
from validity import estimate as e, packet as p, result

GOOD = {"source": "OK", "grammar": "OK", "meaning": "SAME", "answer": "CORRECT"}


def invented(broken_share=(.9, .7, .1), rest_share=(.8, .7, .15), seed=1):
    """(pairs, key, fields): 400 articles, 4 tests in each, two models; valid tests of all layers are failed alike."""
    rng, pairs, valid = np.random.default_rng(seed), {}, {}
    for a in range(400):
        for n in range(4):
            layer, t = int(rng.choice(3, p=(.25, .2, .55))), f"t{a}-{n}"
            valid[t] = rng.random() < rest_share[layer]
            for m in ("a", "b"):
                pairs[m, t] = f"article {a}", validity.LAYERS[layer], bool(rng.random() < (.08 if valid[t] else .30))
    samples = {}
    for k, name in enumerate(("violations", "random")):
        cells = [[list(q) for q, (_, l, v) in pairs.items() if l == g and v == (k == 0)] for g in validity.LAYERS]
        samples[name] = [cell[i] for cell in cells for i in rng.permutation(len(cell))[:300]]
    tests = {t: {"source": "q" + t, "step": "s" + t} for x in samples.values() for _, t in x}
    fields = {t: {**GOOD, "grammar": "OK" if valid[t] else "BROKEN"} for t in tests}
    return pairs, {"samples": samples, "tests": tests}, fields


class ReadingTest(unittest.TestCase):
    def test_the_readings(self):
        cases = {"fine": {}, "marked": {"grammar": "MARKED"}, "broken": {"grammar": "BROKEN"}, "unsure": {"meaning": "UNSURE"}, "wrong": {"answer": "WRONG"},
                 "source": {"source": "QUESTIONABLE"}, "defect": {"source": "DEFECT"}, "changed": {"meaning": "CHANGED"}}
        fields = {k: {**GOOD, **x} for k, x in cases.items()}
        got = {name: {k for k, good in result.valid(fields, name).items() if good} for name in result.READINGS}
        self.assertEqual(got, {"main": {"fine", "marked"}, "second": {"fine"}, "check": {"fine", "marked", "unsure", "source"}, "nir2": {"fine", "marked", "source"}})

    def test_the_readings_agree_with_the_rubric(self):
        from itertools import product
        from scripts import relabel
        every = {i: dict(zip(result.FIELDS, x)) for i, x in enumerate(product(*(relabel.FIELD_VALUES[f] for f in result.FIELDS)))}
        read = {name: result.valid(every, name) for name in result.READINGS}
        for i, x in every.items():
            strict, soft = relabel.verdict(x.values()), relabel.verdict("OK" if y == "MARKED" else y for y in x.values())
            self.assertEqual((read["second"][i], read["main"][i], read["check"][i]), (strict == "good", soft == "good", soft != "bad"))

    def test_the_precision_takes_other_shares(self):
        from validity import simulate as s
        run = lambda *shares: s.precision((2, 0, 2, 0, "real", 2000, *shares))[2]
        self.assertTrue((run() == run(s.PLAN)).all())
        self.assertFalse((run() == run(((.5, .5, .5), (.5, .5, .5)))).all())

    def test_the_table_of_outcomes(self):
        def outcome(naive, h1, h1b):
            low = {"gap_naive": naive, "h1_minus": h1, "h1_plus": 1, "h1b_minus": h1b, "h1b_plus": 1}
            return result.hypothesis({"interval": {k: None if x is None else (x, 2) for k, x in low.items()}})["outcome"]
        self.assertEqual([outcome(*x) for x in ((1, 1, 1), (1, 1, -1), (1, -1, 1), (0, 1, 1), (1, None, 1))],
                         ["confirmed", "labels of violations not shown", "not shown", "not testable", "refused"])


class ReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = invented()
        cls.report = result.report(*cls.data, resamples=2000)

    def test_the_shares_by_hand(self):
        pairs, key, fields = self.data
        for name, sample in (("a", "violations"), ("c", "random")):
            for i, g in enumerate(validity.LAYERS):
                own = [fields[t]["grammar"] == "OK" for m, t in key["samples"][sample] if pairs[m, t][1] == g]
                self.assertAlmostEqual(self.report["shares"][name][i], np.mean(own))
        a, cc, b = (np.array(self.report["shares"][k]) for k in "acb")
        v, n = (np.array(self.report[k]) for k in ("violations", "pairs"))
        self.assertTrue(np.allclose(b * n, a * v + cc * (n - v)))
        self.assertAlmostEqual(self.report["point"]["theta_all"], (a * v).sum() / (b * n).sum())

    def test_the_correction_finds_the_equal_rates_and_the_shuffle_does_not(self):
        point, got = self.report["point"], self.report["hypothesis"]
        self.assertGreater(point["gap_naive"], .05)
        self.assertLess(abs(point["gap_corrected"]), .03)
        self.assertEqual(got["h1"], min(self.report["interval"][k][0] for k in ("h1_minus", "h1_plus")) > 0)
        self.assertGreater(self.report["shuffled"]["gap_corrected"]["mean"], .6 * point["gap_naive"])
        self.assertAlmostEqual(self.report["shuffled"]["gap_naive"]["mean"], point["gap_naive"])

    def test_the_blind_correction_alone(self):
        pairs, key, fields = self.data
        got = result.blind_alone(result.counts(pairs, key, result.valid(fields, "main")), 2000)
        self.assertEqual(got["passed"], min(got["lower_bounds"]) > 0)
        self.assertLess(got["lower_bounds"][0], self.report["point"]["gap_naive"] / 2 - self.report["point"]["gap_blind"])

    def test_the_agreement(self):
        first = {"q1": {"source": "OK"}, "q2": {"source": "DEFECT"}, "s1": {**GOOD}, "s2": {**GOOD, "grammar": "MARKED"}}
        second = {"q1": {"source": "OK"}, "q2": {"source": "OK"}, "s1": {**GOOD}, "s2": {**GOOD}}
        got = result.agreement(first, second)
        self.assertEqual((got["q"]["valid_main"]["agreement"], got["s"]["valid_main"]["agreement"], got["s"]["valid_second"]["agreement"]), (.5, 1, .5))
        self.assertEqual(got["s"]["grammar"]["confusion"], {"MARKED / OK": 1, "OK / OK": 1})


class CommandTest(unittest.TestCase):
    """The whole path on an invented packet: open, main, the second way."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        tydi, review = self.root / "outputs/validity/tydi", self.root / "outputs/validity/tydi/review"
        pairs, key, fields = invented(seed=2)
        names = dict(zip("ab", r.MODELS))
        key["samples"] = {s: [[names[m], t] for m, t in x] for s, x in key["samples"].items()}
        key["repeats"] = {}
        rows = [{"id": u["source"], "source": "OK", "note": ""} for u in key["tests"].values()]
        steps = [{"id": u["step"], **{f: fields[t][f] for f in result.FIELDS[1:]}, "note": ""} for t, u in key["tests"].items()]
        sha = c.write(self.root / "key.json", key)
        for name, x in (("q001", rows), ("s001", steps)):
            c.write(review / f"a1/{name}.jsonl", x)
            c.write(review / f"batches/{name}.jsonl", [{"id": y["id"]} for y in x])
        c.write(review / "a1_log.jsonl", [{"batch": n, "model": p.MODEL} for n in ("q001", "s001")])
        c.write(review / "a1_changes.jsonl", [{}])
        c.write(review / "packet.json", {"batches_sha256": {"q001": "", "s001": ""}, "key_sha256": sha})
        c.write(tydi / "units.json", {a: a for a, _, _ in pairs.values()})
        for m in r.MODELS:
            c.write(tydi / f"runs/{m}/predictions.jsonl", [{"model": m, "test_id": t, "context_cluster": a, "status": g, "source_correct": True, "violation": v, "test_correct": not v}
                                                          for (x, t), (a, g, v) in pairs.items() if names[x] == m])
        self.review, self.tydi = review, tydi
        write = lambda name, x: c.write(tydi / name, x)
        for target, name, value in ((c, "REVIEW", review), (c, "TYDI", tydi), (c, "KEY", self.root / "key.json"), (r, "KEY", review / "key.json"), (r, "ROOT", self.root), (r, "write", write),
                                    (r.chance, "complete", lambda: None), (recount, "ROOT", self.root), (r, "MODELS", r.MODELS[:2])):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.dict(r.s.TYDI, {"runs": tydi / "runs", "units": tydi / "units.json"})
        patch.start()
        self.addCleanup(patch.stop)

    def test_the_path(self):
        with contextlib.redirect_stdout(io.StringIO()):
            r.open_key(None)
            r.main_result(None)
            recount.labels()
        got, second = (json.loads((self.tydi / x).read_text(encoding="utf-8")) for x in ("result.json", "recount_result.json"))
        for k, (x, low, high) in second["main"]["formula"].items():
            point, interval = got["readings"]["main"]["point"][k], got["readings"]["main"]["interval"][k]
            self.assertAlmostEqual(x, point, places=12, msg=k)
            self.assertLess(max(abs(low - interval[0]), abs(high - interval[1])), .15 * (interval[1] - interval[0]), k)
        with self.assertRaises(SystemExit):
            r.main_result(None)

    def test_a_key_of_another_packet_or_a_missing_batch_is_refused(self):
        c.write(self.root / "key.json", {"other": 1})
        with self.assertRaises(SystemExit):
            r.open_key(None)
        c.write(self.review / "a1/s001.jsonl", [])
        with self.assertRaises(SystemExit):
            r.labels_of_a1()


@unittest.skipUnless((c.TYDI / "result.json").exists(), "no result yet")
class RecordTest(unittest.TestCase):
    def test_the_recorded_result(self):
        read = lambda name: json.loads((c.TYDI / name).read_text(encoding="utf-8"))
        done, second, key = read("result.json"), read("recount_result.json"), r.read_key()
        fields = result.fields_of_tests(key, r.labels_of_a1())
        point = e.estimate(result.counts(r.read_pairs(), key, result.valid(fields, "main")), resamples=50)["point"]
        for k, x in point.items():
            self.assertAlmostEqual(x, done["readings"]["main"]["point"][k], places=12, msg=k)
        for name in ("main", "second"):
            self.assertEqual((second[name]["h1"], second[name]["h1b"]), tuple(done["readings"][name]["hypothesis"][k] for k in ("h1", "h1b")))

    @unittest.skipUnless((c.TYDI / "agreement.json").exists(), "no labels of A3 yet")
    def test_the_recorded_agreement(self):
        read = lambda name: json.loads((c.TYDI / name).read_text(encoding="utf-8"))
        done, second, a1 = read("agreement.json"), read("recount_agreement.json"), r.labels_of_a1()
        a3 = {x["id"]: x for x in c.read(c.REVIEW / "yandex/units.jsonl")}
        self.assertEqual(set(a3), {u["id"] for u in c.read(c.REVIEW / "units.jsonl")})
        self.assertEqual(result.agreement({i: a1[i] for i in a3}, a3), done["a1_a3"])
        self.assertTrue(all(x["formula"] == x["project"] for x in second["agreement"].values()))
        for name, x in second["with_the_labels_of_a3"].items():
            self.assertEqual((x["h1"], x["h1b"]), tuple(done["with_the_labels_of_a3"][name]["hypothesis"][k] for k in ("h1", "h1b")))


if __name__ == "__main__":
    unittest.main()
