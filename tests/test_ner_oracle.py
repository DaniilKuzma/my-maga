"""Oracle and runs of the NER experiment (PLAN_NER.md, Задача 4; nir_ner/oracle.py, nir_ner/runner.py)."""
import tempfile
import unittest

from nir_ner import definitions as d, oracle, runner

SOURCE = "Вчера Путин встретился с Мутко в Москве."
TEST = "Путин вчера встретился с Мутко в Москве."


def rows():
    window = {"id": "w", "document": "doc", "context": SOURCE, "sentences": [[0, len(SOURCE)]],
              "entities": [{"type": "Person", "start": 6, "text": "Путин"}, {"type": "Person", "start": 25, "text": "Мутко"},
                           {"type": "Location", "start": 33, "text": "Москве"}, {"type": "Project", "start": 0,
                                                                                 "text": "Вчера"}]}
    test = {"test_id": "t", "window": "w", "document": "doc", "status": "ALLOW", "layers": ["ALLOW", "B"],
            "primary": {"family": "argument_group_move", "position": "sentence_start", "sentence_index": 0},
            "context": TEST, "sentences": [[0, len(TEST)]],
            "entities": [{"type": "Person", "start": 0, "text": "Путин"}, {"type": "Person", "start": 25, "text": "Мутко"},
                         {"type": "Location", "start": 33, "text": "Москве"}, {"type": "Project", "start": 6,
                                                                               "text": "вчера"}]}
    return window, test


class PairTest(unittest.TestCase):
    def test_events_transitions_and_matches(self):
        window, test = rows()
        on_source = [("PER", 6, 11), ("PER", 25, 30), ("LOC", 30, 39)]       # «Москве» found loosely (« в Москве»)
        on_test = [("PER", 25, 30), ("PER", 30, 31), ("LOC", 33, 39)]         # the name at the start is lost
        record = oracle.pair(window, test, on_source, on_test, "m")
        self.assertEqual([(e["type"], e["transition"], e["soft"], e["strict"]) for e in record["entities"]],
                         [("PER", "internal->initial", d.VIOLATION, d.VIOLATION),
                          ("PER", "internal", d.FOUND_BOTH, d.FOUND_BOTH),
                          ("LOC", "internal", d.FOUND_BOTH, d.REVERSE)])
        self.assertEqual(record["soft"], {"found_source": 3, "violations": 1, "reverse": 0, "violated": True})
        self.assertEqual(record["strict"], {"found_source": 2, "violations": 1, "reverse": 1, "violated": True})
        self.assertEqual((record["family"], record["layers"], record["model"]), ("argument_group_move", ["ALLOW", "B"], "m"))
        self.assertNotIn("context", record)  # no text in a record

    def test_reverse_transition(self):
        window, test = rows()
        # the window is the test and back: the name missed at the start is found inside
        record = oracle.pair(dict(test, id="w"), dict(window, test_id="u", window="w", status="ALLOW", layers=["B"],
                                                       primary=test["primary"]), [("PER", 25, 30)],
                             [("PER", 6, 11), ("PER", 25, 30)], "m")
        self.assertEqual(record["entities"][0]["transition"], "initial->internal")
        self.assertEqual(record["entities"][0]["soft"], d.REVERSE)
        self.assertFalse(record["soft"]["violated"])

    def test_tally(self):
        window, test = rows()
        records = [oracle.pair(window, test, [("PER", 6, 11), ("LOC", 33, 39)], [("LOC", 33, 39)], "m"),
                   oracle.pair(window, dict(test, test_id="t2", layers=["B"], status="REJECT"),
                               [("PER", 6, 11)], [("PER", 0, 5)], "m")]
        counts = oracle.tally(records)
        self.assertEqual((counts["ALLOW"]["tests"], counts["B"]["tests"], counts["DEFER"]["tests"]), (1, 2, 0))
        per = counts["B"]["entities"]["PER"]
        self.assertEqual(per["internal->initial"]["soft"], {"found_source": 2, "violations": 1, "reverse": 0})
        self.assertEqual(per["internal"]["mentions"], 2)
        self.assertEqual(counts["ALLOW"]["soft"]["tests_violated"], 1)
        self.assertEqual(counts["B"]["soft"]["tests_with_found_source"], 2)


class Stub:
    """A deterministic model: every capitalized word is a PER; it can stop after a number of calls."""

    def __init__(self, stop_after=None):
        self.calls, self.stop_after = 0, stop_after

    def predict(self, text):
        self.calls += 1
        if self.stop_after is not None and self.calls > self.stop_after:
            raise KeyboardInterrupt("stopped")
        result, start = [], None
        for i, ch in enumerate(text + " "):
            if ch.isalpha() and start is None:
                start = i
            elif not ch.isalpha() and start is not None:
                if text[start].isupper():
                    result.append(("PER", start, i))
                start = None
        return result


class RunTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cache = directory.name
        window, test = rows()
        others = [dict(test, test_id=f"t{i}", context=TEST + " " * i) for i in range(1, 6)]
        self.windows, self.tests = [window], [test, *others]
        self.identity = {"model": "stub", "version": "1"}

    def test_cache_and_resume_give_the_same_bytes(self):
        whole, stats = runner.run("stub", self.identity, self.windows, self.tests, lambda: Stub(),
                                  cache_dir=self.cache + "/a")
        self.assertEqual((stats["calls"], stats["hits"]), (7, 0))
        again, stats = runner.run("stub", self.identity, self.windows, self.tests, lambda: self.fail("no model call"),
                                  cache_dir=self.cache + "/a")
        self.assertEqual((stats["calls"], stats["hits"]), (0, 7))
        self.assertEqual(runner.jsonl(again), runner.jsonl(whole))
        # a run stopped after 3 texts and continued: the same records
        stopping = Stub(stop_after=3)
        cache = runner.Cache("stub", self.identity, self.cache + "/b", chunk=2)
        with self.assertRaises(KeyboardInterrupt):
            try:
                cache.predict([w["context"] for w in self.windows] + [t["context"] for t in self.tests], lambda: stopping)
            finally:
                cache.flush()
        resumed, stats = runner.run("stub", self.identity, self.windows, self.tests, lambda: Stub(),
                                    cache_dir=self.cache + "/b")
        self.assertEqual((stats["calls"], stats["hits"]), (4, 3))
        self.assertEqual(runner.jsonl(resumed), runner.jsonl(whole))

    def test_the_key_holds_the_identity_and_the_text(self):
        one = runner.Cache("stub", self.identity, self.cache)
        other = runner.Cache("stub", {**self.identity, "version": "2"}, self.cache)
        self.assertNotEqual(one.key(SOURCE), other.key(SOURCE))
        self.assertNotEqual(one.key(SOURCE), one.key(TEST))
        self.assertNotEqual(one.directory, other.directory)


MODELS = ("natasha", "rubert_collection3", "wikineural_mbert", "xlmr_large_wikiann")


class DevOutputsTest(unittest.TestCase):
    """The counts of dev (in git) are the tally of the records of the runs (outside git)."""

    def test_counts_are_the_tally_of_the_records(self):
        for part in ("dev", "eval"):
            with self.subTest(part=part):
                self.check_part(part)

    def check_part(self, part):
        import json
        from tests import needs
        needs.require(f"outputs/ner/{part}/suites/suite.jsonl",
                      *[f"outputs/ner/{part}/runs/{m}/records.jsonl" for m in MODELS])
        base = needs.ROOT / f"outputs/ner/{part}"
        summary = json.loads((base / "runs.json").read_text(encoding="utf8"))
        suite = json.loads((base / "suites/suite.json").read_text(encoding="utf8"))
        self.assertEqual(runner.digest((base / "suites/suite.jsonl").read_bytes()), suite["suite"]["sha256"])
        counts = json.loads((base / "counts.json").read_text(encoding="utf8"))
        self.assertEqual(sorted(counts["models"]), list(MODELS))
        for model in MODELS:
            with self.subTest(model=model):
                run = json.loads((base / f"runs/{model}/run.json").read_text(encoding="utf8"))
                path = needs.ROOT / run["records"]["path"]
                self.assertEqual(runner.digest(path.read_bytes()), run["records"]["sha256"])
                self.assertEqual(run["inputs"]["suite"]["sha256"], suite["suite"]["sha256"])
                records = runner.load_records(path)
                self.assertEqual(len(records), suite["suite"]["tests"])
                self.assertEqual(oracle.tally(records), counts["models"][model]["layers"])
                for layer in ("ALLOW", "DEFER", "B"):
                    self.assertEqual(counts["models"][model]["layers"][layer]["tests"], suite["layers"][layer]["tests"])
                    self.assertEqual(summary["models"][model]["layers"][layer]["soft"]["violations"],
                                     counts["models"][model]["layers"][layer]["soft"]["violations"])
                self.assertEqual(summary["models"][model]["records_sha256"], run["records"]["sha256"])

    def test_forecast_rule(self):
        import json
        from scripts import ner_eval
        from tests import needs
        counts = json.loads((needs.ROOT / "outputs/ner/dev/counts.json").read_text(encoding="utf8"))
        self.assertEqual(ner_eval.forecast(counts), counts["forecast_eval"])
        fake = {"models": {"m": {"layers": {"ALLOW": {"entities": {"PER": {
            "internal->initial": {"soft": {"found_source": 20, "violations": 2}},
            "internal": {"soft": {"found_source": 400, "violations": 2}}}}}}}}}
        cell = ner_eval.forecast(fake)["models"]["m"]
        self.assertEqual(cell["internal->initial"]["eval_found_source"], round(20 * ner_eval.forecast(fake)["scale"], 1))
        self.assertFalse(cell["low_data"])  # 31 mentions found, 6.3 violations together


if __name__ == "__main__":
    unittest.main()
