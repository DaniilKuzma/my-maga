"""Reading rules of the NER experiment (PLAN_NER.md, задачи 5 и 7; nir_ner/reading.py; research/ner_protocol.md)."""
import unittest

from nir_ner import definitions as d, reading as r


def entity(transition, soft, kind="PER", strict=None):
    return {"type": kind, "transition": transition, "soft": soft, "strict": strict or soft}


def record(status, entities, window="w"):
    layers = {"ALLOW": ["ALLOW", "B"], "DEFER": ["DEFER", "B"], "REJECT": ["B"]}[status]
    return {"status": status, "layers": layers, "window": window, "entities": entities}


class SideTest(unittest.TestCase):
    def test_for_and_against(self):
        self.assertEqual(r.side(entity("internal->initial", d.VIOLATION)), r.FOR)
        self.assertEqual(r.side(entity("initial->internal", d.REVERSE)), r.FOR)
        self.assertEqual(r.side(entity("internal->initial", d.REVERSE)), r.AGAINST)
        self.assertEqual(r.side(entity("initial->internal", d.VIOLATION)), r.AGAINST)
        for event in (d.FOUND_BOTH, d.MISSED_BOTH):
            self.assertIsNone(r.side(entity("internal->initial", event)))
        self.assertIsNone(r.side(entity("internal", d.VIOLATION)))  # no change of position: not a pair


class SignTestTest(unittest.TestCase):
    def test_exact_two_sided(self):
        self.assertEqual(r.sign_test(6, 0), 2 / 64)
        self.assertEqual(r.sign_test(0, 6), 2 / 64)
        self.assertAlmostEqual(r.sign_test(7, 2), 2 * (1 + 9 + 36) / 512)
        self.assertEqual(r.sign_test(3, 3), 1.0)
        self.assertEqual(r.sign_test(0, 0), 1.0)
        self.assertLess(r.sign_test(6, 0), r.ALPHA)       # 6 pairs can show the effect
        self.assertGreater(r.sign_test(5, 0), r.ALPHA)    # 5 cannot: hence LOW_PAIRS = 6


class PairedTest(unittest.TestCase):
    def test_reading_by_layer(self):
        records = [record("ALLOW", [entity("internal->initial", d.VIOLATION)] * 3 + [entity("internal", d.VIOLATION)]),
                   record("DEFER", [entity("initial->internal", d.REVERSE)] * 3, window="v"),
                   record("REJECT", [entity("initial->internal", d.VIOLATION)] * 5),
                   record("ALLOW", [entity("internal->initial", d.FOUND_BOTH, kind="ORG", strict=d.VIOLATION)])]
        main = r.paired(records)
        self.assertEqual((main[r.FOR], main[r.AGAINST], main["discordant"]), (6, 0, 6))
        self.assertEqual(main["reading"], r.SHOWN)
        self.assertEqual(main["by_direction"]["internal->initial"], {r.FOR: 3, r.AGAINST: 0, "concordant": 0})
        self.assertEqual(main["distinct_mentions"], {r.FOR: 6, r.AGAINST: 0})
        allow = r.paired(records, "ALLOW")
        self.assertEqual((allow["discordant"], allow["reading"]), (3, r.LOW_DATA))
        b = r.paired(records, "B")
        self.assertEqual((b[r.FOR], b[r.AGAINST], b["reading"]), (6, 5, r.NOT_SHOWN))
        self.assertEqual(r.paired(records, kind="ORG")["discordant"], 0)
        with self.assertRaises(ValueError):
            r.in_layer(records[0], "S2")

    def test_more_against_is_not_shown(self):
        records = [record("ALLOW", [entity("initial->internal", d.VIOLATION)] * 8)]
        result = r.paired(records)
        self.assertLess(result["p"], r.ALPHA)
        self.assertEqual(result["reading"], r.NOT_SHOWN)

    def test_distinct_mentions_across_tests(self):
        records = [record("ALLOW", [entity("internal->initial", d.VIOLATION)]) for _ in range(4)]
        self.assertEqual(r.paired(records)["distinct_mentions"][r.FOR], 1)  # one mention of one window in 4 tests


class VerdictTest(unittest.TestCase):
    def test_majority_of_the_admitted_models(self):
        self.assertEqual((r.majority(4), r.majority(3)), (3, 2))
        S, N, L = r.SHOWN, r.NOT_SHOWN, r.LOW_DATA
        self.assertEqual(r.verdict({"a": S, "b": S, "c": S, "d": N}), r.CONFIRMED)
        self.assertEqual(r.verdict({"a": S, "b": S, "c": L, "d": N}), r.INSUFFICIENT)
        self.assertEqual(r.verdict({"a": S, "b": L, "c": L, "d": L}), r.INSUFFICIENT)
        self.assertEqual(r.verdict({"a": S, "b": S, "c": N, "d": N}), r.NOT_CONFIRMED)
        self.assertEqual(r.verdict({"a": S, "b": S, "c": N}), r.CONFIRMED)


def mention(transition, soft, kind="PER"):
    return entity(transition, soft, kind)


def documents_records(groups):
    """Records of one test per document: groups = [(document, status, entities)]."""
    result = []
    for document, status, entities in groups:
        rec = record(status, entities, window=document)
        rec.update(document=document, family="time_group_move",
                   soft={"found_source": sum(e["soft"] in (d.VIOLATION, d.FOUND_BOTH) for e in entities),
                         "violated": any(e["soft"] == d.VIOLATION for e in entities)})
        result.append(rec)
    return result


class DescriptiveTest(unittest.TestCase):
    def setUp(self):
        self.boot = r.Bootstrap([f"doc{i}" for i in range(30)], count=200)

    def test_former_form_and_its_low_data(self):
        groups = [(f"doc{i}", "ALLOW", [mention("internal->initial", d.VIOLATION if i < 6 else d.FOUND_BOTH),
                                        mention("internal", d.FOUND_BOTH)]) for i in range(30)]
        result = r.former_form(documents_records(groups), self.boot)
        self.assertEqual((result["internal->initial"]["count"], result["internal->initial"]["of"]), (6, 30))
        self.assertEqual(result["internal"]["count"], 0)
        self.assertEqual(result["delta"]["value"], 0.2)
        self.assertGreater(result["delta"]["ci95"][0], 0)
        self.assertFalse(result["low_data"])
        few = r.former_form(documents_records(groups[:19]), self.boot)  # 19 mentions moved to the start
        self.assertTrue(few["low_data"])
        quiet = [(f"doc{i}", "ALLOW", [mention("internal->initial", d.VIOLATION if i < 4 else d.FOUND_BOTH)])
                 for i in range(25)]
        self.assertTrue(r.former_form(documents_records(quiet), self.boot)["low_data"])  # 4 violations in all

    def test_reverse_share_and_h3(self):
        groups = [("doc0", "ALLOW", [mention("initial->internal", d.REVERSE), mention("internal", d.VIOLATION)]),
                  ("doc1", "DEFER", [mention("initial->internal", d.FOUND_BOTH), mention("internal", d.FOUND_BOTH,
                                                                                          kind="LOC")]),
                  ("doc2", "REJECT", [mention("internal", d.VIOLATION, kind="ORG")])]
        records = documents_records(groups)
        self.assertEqual(r.reverse_share(records), {"reverse": 1, "of": 2, "share": 0.5})
        result = r.h3(records, self.boot)
        self.assertEqual((result["ALLOW+DEFER"]["tests"]["count"], result["ALLOW+DEFER"]["tests"]["of"]), (1, 2))
        self.assertEqual(result["B"]["mentions"]["count"], 2)
        self.assertEqual(result["B"]["mentions_by_type"]["ORG"]["count"], 1)
        self.assertTrue(result["ALLOW"]["tests"]["low_data"])
        self.assertEqual(result["DEFER"]["mentions_by_type"]["LOC"]["of"], 1)


class EvalReadingTest(unittest.TestCase):
    """The reading of eval (in git) is repeated from the records and the cache byte for byte (outside git)."""

    def test_repeat_gives_the_same_bytes(self):
        from scripts import ner_eval
        from tests import needs
        models = ("natasha", "wikineural_mbert", "xlmr_large_wikiann", "rubert_collection3")
        needs.require(*[f"outputs/ner/eval/runs/{m}/records.jsonl" for m in models], "outputs/ner/cache/natasha")
        import json
        import subprocess
        document = ner_eval.analysis("eval", write=False)
        recorded = json.loads((needs.ROOT / "outputs/ner/eval/reading.json").read_text(encoding="utf8"))
        # the reading was made under the protocol of commit d84595c (Задача 5); the section «Цепочки» added later
        # (Задача 10) changes the hash of the file, not the rules of Н1–Н3
        at_reading = subprocess.run(["git", "-C", str(needs.ROOT), "show", "d84595c:research/ner_protocol.md"],
                                    capture_output=True).stdout
        self.assertEqual(recorded["protocol_sha256"], ner_eval.digest(at_reading))
        recorded.pop("protocol_sha256")
        document.pop("protocol_sha256")
        self.assertEqual(json.dumps(document, ensure_ascii=False, indent=1), json.dumps(recorded, ensure_ascii=False,
                                                                                        indent=1))
        self.assertEqual(document["h1"]["verdict"], r.verdict(document["h1"]["readings"]))


if __name__ == "__main__":
    unittest.main()
