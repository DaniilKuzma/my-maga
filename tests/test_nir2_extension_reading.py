"""Analysis and review of the NIR-2 extension (PLAN_NIR2.md, block 6, Задача 23; research/nir2_extension_protocol.md
§8-9): the small-events rule, the majority rule with it, the cap of the review, the admission of the records and the
mechanical verdicts."""
import json
import unittest
from unittest import mock

from nir2 import extension
from nir2 import extension_reading as er


def group(violations, source_correct, low, high):
    return {"violations": violations, "source_correct": source_correct,
            "violation_rate": {"value": violations / source_correct, "ci95": [low, high]}}


class SmallEventsTest(unittest.TestCase):
    def test_wilson(self):
        self.assertEqual(er.wilson(0, 100), [0.0, 0.037])
        low, high = er.wilson(50, 100)
        self.assertAlmostEqual(low + high, 1.0, places=3)
        self.assertIsNone(er.wilson(0, 0))

    def test_enough_events_use_the_bootstrap_interval(self):
        self.assertEqual(er.events(group(9, 200, .02, .07), group(6, 200, .01, .05), {"ci95": [0.001, 0.03]}), "above_0")
        self.assertEqual(er.events(group(9, 200, .02, .07), group(6, 200, .01, .05), {"ci95": [-0.01, 0.03]}),
                         "not_shown")

    def test_one_small_group(self):
        small = group(0, 100, 0.0, 0.0)          # Wilson upper 0.037
        entry = {"ci95": [0.01, 0.09]}
        self.assertEqual(er.events(group(12, 120, .05, .16), small, entry), "above_0")
        self.assertEqual(entry["small_events"]["wilson_upper_of_small"], 0.037)
        self.assertEqual(er.events(group(12, 300, .02, .07), small, {"ci95": [0.01, 0.07]}), "few_events")
        # the difference is read towards the larger group only: small - big may be below_0, never above_0
        self.assertEqual(er.events(small, group(12, 120, .05, .16), {"ci95": [-0.16, -0.05]}), "below_0")
        self.assertEqual(er.events(group(4, 100, .01, .08), group(30, 100, .2, .4), {"ci95": [-0.38, -0.12]}),
                         "below_0")

    def test_two_small_groups_and_low_data(self):
        self.assertEqual(er.events(group(2, 100, 0, .05), group(4, 100, .01, .08), {"ci95": [-0.06, 0.02]}),
                         "few_events")
        self.assertEqual(er.events(group(9, 15, .3, .9), group(1, 100, 0, .03), {"ci95": [.3, .8], "low_data": True}),
                         "insufficient_data")
        self.assertEqual(er.events(group(9, 200, 0, .1), group(9, 200, 0, .1), None), "no_data")

    def test_majority_counts_few_events_as_not_shown(self):
        records = []
        for model, small_g in (("m1", False), ("m2", False), ("m3", True), ("m4", True)):
            for i in range(400):
                context = f"c{i % 80}"
                family = "f" if i % 2 == 0 else "g"
                violation = (family == "f" and i % 8 == 0) or (family == "g" and not small_g and i % 40 == 1)
                records.append({"model": model, "family": family, "context_cluster": context, "source_correct": True,
                                "violation": violation, "consistent": not violation, "divergence":
                                    "wrong_span" if violation else "both_correct", "test_em": 1.0, "test_f1": 1.0,
                                "source_em": 1.0, "source_f1": 1.0, "degradation": 0.0})
        per_model = {m: [r for r in records if r["model"] == m] for m in ("m1", "m2", "m3", "m4")}
        corpus = er.metrics.Corpus({r["context_cluster"] for r in records}, count=300)
        result = er.compare(corpus, per_model, "family")
        pair = result["pairs"]["f - g"]
        for model in ("m3", "m4"):   # g has 0 violations: Wilson bound decides
            self.assertIn(pair["models"][model]["verdict"], ("above_0", "few_events"))
            self.assertIn("small_events", pair["models"][model]["difference"])
        self.assertEqual(len(pair["above_0"]) >= 3, pair["reading"] == "f more critical than g")


class CapTest(unittest.TestCase):
    def test_largest_cap_within_the_limit_and_the_descriptive_groups(self):
        def violations(prefix, n, model):
            return [{"test_id": f"{prefix}{i}", "model": model, "context_cluster": "c", "divergence": "wrong_span"}
                    for i in range(n)]
        groups = {("E", "S2", "B", "m1"): {"violations": violations("a", 6, "m1"), "source_correct": 50,
                                           "descriptive": False},
                  ("E", "S2", "B", "m2"): {"violations": violations("b", 6, "m2"), "source_correct": 50,
                                           "descriptive": False},
                  ("eval", "S2", "ALLOW", "d"): {"violations": violations("d", 3, "d"), "source_correct": 50,
                                                 "descriptive": True}}
        tests = {t["test_id"]: {"test_key": t["test_id"]} for g in groups.values() for t in g["violations"]}
        with mock.patch.object(er, "CAP_TOP", 5), mock.patch.object(er, "LIMIT", 6):
            cap, new, include, total = er.cap_rule(groups, tests, prior={})
        self.assertEqual((cap, new[5], new[4], new[3]), (3, 10, 8, 6))
        self.assertFalse(include)          # 6 + 3 descriptive > 6
        with mock.patch.object(er, "CAP_TOP", 5), mock.patch.object(er, "LIMIT", 6):
            cap, _, include, _ = er.cap_rule(groups, tests, prior={"d0": 1, "d1": 1, "d2": 1})
        self.assertTrue(include)           # the descriptive tests carry prior labels


class MappingTest(unittest.TestCase):
    def test_verdict_words(self):
        self.assertEqual(er.one_sided("few_events"), er.FEW)
        self.assertEqual(er.one_sided("above_0"), er.CONFIRMED)
        self.assertEqual(er.one_sided("not_shown"), er.NOT_CONFIRMED)
        self.assertEqual(er.two_sided("few_events"), er.INSUFFICIENT)
        self.assertEqual(er.two_sided("below_0"), er.CONFIRMED)
        self.assertEqual(er.defer_rule("not_shown"), er.INSUFFICIENT)
        # an interval below 0 is «опровергнуто» (protocol §8; REVIEW.md, finding 10; PLAN_REVIEW_FIXES.md, Задача 18)
        self.assertEqual(er.REFUTED, "опровергнуто")
        self.assertEqual((er.one_sided("below_0"), er.defer_rule("below_0")), (er.REFUTED, er.REFUTED))
        self.assertEqual(er.defer_rule("above_0"), er.CONFIRMED)
        self.assertEqual(er.summary_of([er.CONFIRMED] * 3 + [er.FEW]), er.CONFIRMED)


@unittest.skipUnless((extension.OUTPUT / "runs.json").exists(), "extension runs not done")
class RecordsTest(unittest.TestCase):
    def test_admission_of_the_records(self):
        rows, dropped = er.records(er.E, "mbert_tydiqa")
        excluded = er.tydiqa_excluded()
        self.assertEqual(dropped, 16)
        self.assertFalse({r["context_cluster"] for r in rows} & excluded)
        control, _ = er.records(er.E_A, er.CONTROL)
        pair, _ = er.records(er.E_A, er.PAIR)
        self.assertEqual({r["test_id"] for r in control}, {r["test_id"] for r in pair})
        part_of = er.parts()
        self.assertTrue(all(part_of[r["context_cluster"]] == "A" for r in pair))
        main, _ = er.records(er.MAIN, er.PAIR)
        ctrl, _ = er.records(er.MAIN, er.CONTROL)
        self.assertEqual({r["test_id"] for r in main}, {r["test_id"] for r in ctrl})

    def test_review_groups_follow_the_protocol(self):
        runs = er.review_runs()
        self.assertEqual(sorted((l, m) for l, m, _, d in runs if not d),
                         sorted([(er.E, m) for m in er.FOUR] + [(c, er.CONTROL) for c in (er.MAIN, er.E_A, er.TRANSFER)]))
        self.assertEqual(sorted(l for l, m, _, d in runs if d), [er.MAIN, er.TRANSFER])


@unittest.skipUnless((extension.OUTPUT / "reading.json").exists(), "extension analysis not done")
class ReadingTest(unittest.TestCase):
    def test_reading_is_registered(self):
        from scripts import nir2_protocol as protocol
        from scripts.audit_sberquad import digest
        manifest = json.loads(protocol.EXT_MANIFEST.read_text(encoding="utf8"))
        entries = {e["key"]: e["sha256"] for e in manifest["addenda"] if e.get("kind") == "analysis"}
        for path in (extension.OUTPUT / "reading.json", extension.ROOT / "outputs/nir2/hard_tests_extension.json"):
            self.assertEqual(entries[path.relative_to(extension.ROOT).as_posix()], digest(path.read_bytes()))
        document = json.loads((extension.OUTPUT / "reading.json").read_text(encoding="utf8"))
        self.assertEqual(document["small_events_threshold"], 5)
        self.assertEqual(sorted(document[er.E]["models"]), sorted(er.FOUR))
        self.assertEqual(set(document["B2_prime"]["corpora"]), {er.MAIN, er.E_A, er.TRANSFER})


@unittest.skipUnless((extension.ROOT / "outputs/nir2/hard_tests_sound.json").exists(), "handoff not done")
class HandoffTest(unittest.TestCase):
    def test_sound_hard_tests_follow_the_labels(self):
        from nir2 import triage
        from scripts import nir2_protocol as protocol
        from scripts.audit_sberquad import digest
        path = extension.ROOT / "outputs/nir2/hard_tests_sound.json"
        document = json.loads(path.read_text(encoding="utf8"))
        labels = {}
        for directory in ("outputs/nir2/eval/review", "outputs/nir2/extension/review"):
            labels[directory] = triage.read_reviews(extension.ROOT / directory)[2]
        for corpus, data in document["corpora"].items():
            self.assertEqual(data["sound"], len(data["list"]))
            for entry in data["list"]:
                self.assertEqual(labels[entry["label_from"]][entry["test_id"]]["label"], "model_error")
        conclusions = json.loads((extension.OUTPUT / "conclusions.json").read_text(encoding="utf8"))
        e = conclusions["questions"]["B6"]
        self.assertEqual({t["test_id"] for t in document["corpora"][er.E]["list"]},
                         set(e["S2"]["reviewed"]["model_error_tests"]) | set(e["B"]["reviewed"]["model_error_tests"]))
        self.assertEqual(document["total"], sum(d["sound"] for d in document["corpora"].values()))
        manifest = json.loads(protocol.EXT_MANIFEST.read_text(encoding="utf8"))
        registered = {x["key"]: x["sha256"] for x in manifest["addenda"] if x.get("kind") == "handoff"}
        for name in ("outputs/nir2/hard_tests_sound.json", "outputs/nir2/extension/window_coverage_E.json"):
            self.assertEqual(registered[name], digest((extension.ROOT / name).read_bytes()))


if __name__ == "__main__":
    unittest.main()
