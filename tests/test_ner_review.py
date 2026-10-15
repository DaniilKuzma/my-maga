"""Review of the NER experiment (PLAN_NER.md, Задача 8; nir_ner/review.py; research/ner_protocol.md §4)."""
import unittest

from nir_ner import definitions as d, reading, review
from scripts.audit_sberquad import digest


def rec(test_id, status, model, events, document="doc0"):
    """A record with PER mentions [(transition, soft event)]."""
    layers = {"ALLOW": ["ALLOW", "B"], "DEFER": ["DEFER", "B"], "REJECT": ["B"]}[status]
    entities = [{"type": "PER", "transition": t, "soft": e, "strict": e} for t, e in events]
    return {"test_id": test_id, "status": status, "layers": layers, "document": document, "window": f"w-{test_id}",
            "family": "time_group_move", "model": model, "entities": entities,
            "soft": {"violated": any(e == d.VIOLATION for _, e in events),
                     "found_source": sum(e in (d.VIOLATION, d.FOUND_BOTH) for _, e in events)}}


FOR = ("internal->initial", d.VIOLATION)
AGAINST = ("internal->initial", d.REVERSE)
VIOLATION = ("internal", d.VIOLATION)
KEPT = ("internal", d.FOUND_BOTH)


class StrataTest(unittest.TestCase):
    def test_first_fitting_stratum(self):
        records = {"m": [rec("a", "ALLOW", "m", [FOR]), rec("b", "DEFER", "m", [FOR]), rec("c", "REJECT", "m", [FOR]),
                         rec("d", "ALLOW", "m", [VIOLATION]), rec("e", "DEFER", "m", [VIOLATION]),
                         rec("f", "REJECT", "m", [VIOLATION]), rec("g", "ALLOW", "m", [KEPT]),
                         rec("h", "ALLOW", "m", [AGAINST])],
                   "n": [rec("d", "ALLOW", "n", [FOR])]}
        flags = review.test_flags(records)
        self.assertEqual({t: review.stratum(f) for t, f in flags.items()},
                         {"a": "R1", "b": "R1", "c": "R2", "d": "R1", "e": "R4", "f": "R5", "g": None, "h": None})
        self.assertEqual(flags["d"]["for"], ["n"])
        self.assertEqual(flags["d"]["violated"], ["m", "n"])  # a pair «for» at internal->initial is a violation

    def test_selection_by_hash_with_caps(self):
        flags = {f"t{i}": {"test_id": f"t{i}", "status": "ALLOW", "for": [], "violated": ["m"]} for i in range(30)}
        strata, taken = review.select(flags, {"R1": 40, "R2": 40, "R3": 10, "R4": 25, "R5": 20})
        self.assertEqual(strata["R3"], {"size": 30, "cap": 10, "taken": 10, "inclusion_probability": 0.333333})
        self.assertEqual(taken, sorted(flags, key=lambda t: (review.order(t), t))[:10])
        self.assertIsNone(strata["R1"]["inclusion_probability"])
        self.assertEqual(review.select(dict(reversed(list(flags.items()))), {"R1": 1, "R2": 1, "R3": 10, "R4": 1,
                                                                              "R5": 1})[1], taken)


class PacketTest(unittest.TestCase):
    def test_items_mixed_and_fields_hidden(self):
        windows, tests, records = [], [], {"m": []}
        for i, status in enumerate(["ALLOW", "REJECT", "DEFER", "ALLOW"]):
            window = {"id": f"w{i}", "context": f"Окно {i}. Второе.", "sentences": [[0, 7], [8, 15]]}
            test = {"test_id": f"t{i}", "window": f"w{i}", "context": f"Тест {i}. Второе.", "sentences": [[0, 7], [8, 15]],
                    "primary": {"sentence_index": 0}, "entities": [{"type": "Person", "start": 0, "text": "Тест"}]}
            windows.append(window)
            tests.append(test)
            records["m"].append(rec(f"t{i}", status, "m", [FOR if i % 2 else VIOLATION]))
        items, key = review.build_packet(windows, tests, records)
        ids = [key["items"][i["item"]]["test_id"] for i in items]
        self.assertEqual(ids, sorted(ids, key=lambda t: (digest(t), t)))       # mixed across strata by hash
        self.assertEqual([i["item"] for i in items], ["N001", "N002", "N003", "N004"])
        for item in items:
            self.assertEqual(set(item), {"item", "window_text", "test_text", "changed_sentence", "mentions"})
            self.assertEqual(item["changed_sentence"]["after"][:4], "Тест")
        self.assertEqual({v["stratum"] for v in key["items"].values()}, {"R1", "R2", "R3", "R4"})


class IngestTest(unittest.TestCase):
    def test_labels_are_checked(self):
        items = ["N001", "N002"]
        good = {"reviewer": "assistant", "independent": False, "packet_sha256": "p",
                "reviews": {"N001": {"label": "sound", "note": "ok"}, "N002": {"label": "defective", "note": "comma"}}}
        self.assertEqual(review.read_reviews(good, "p", items), {"N001": "sound", "N002": "defective"})
        for broken in (dict(good, independent=True), dict(good, packet_sha256="q"),
                       dict(good, reviews={"N001": good["reviews"]["N001"]}),
                       dict(good, reviews={**good["reviews"], "N002": {"label": "model_error", "note": "x"}}),
                       dict(good, reviews={**good["reviews"], "N002": {"label": "sound", "note": ""}})):
            with self.assertRaises(review.ReviewError):
                review.read_reviews(broken, "p", items)

    def test_weights_and_shares(self):
        # ALLOW: 4 violated tests, all reviewed (p = 1); REJECT: 10 violated tests, 2 reviewed (p = 0.2)
        records = {"m": [rec(f"a{i}", "ALLOW", "m", [VIOLATION], document=f"doc{i}") for i in range(4)] +
                   [rec(f"r{i}", "REJECT", "m", [VIOLATION], document=f"doc{i}") for i in range(10)]}
        tests = [{"test_id": r["test_id"], "status": r["status"], "layers": r["layers"]} for r in records["m"]]
        key = {"strata": {"R1": {"inclusion_probability": None, "size": 0}, "R2": {"inclusion_probability": None, "size": 0},
                          "R3": {"inclusion_probability": 1.0, "size": 4}, "R4": {"inclusion_probability": None, "size": 0},
                          "R5": {"inclusion_probability": 0.2, "size": 10}},
               "items": {f"N{i}": {"test_id": t, "stratum": s, "for": []} for i, (t, s) in enumerate(
                   [("a0", "R3"), ("a1", "R3"), ("a2", "R3"), ("a3", "R3"), ("r0", "R5"), ("r1", "R5")])}}
        labels = {"N0": "defective", "N1": "sound", "N2": "sound", "N3": "ambiguous", "N4": "defective", "N5": "sound"}
        boot = reading.Bootstrap([f"doc{i}" for i in range(10)], count=200)
        result = review.ingest(key, labels, records, tests, boot)
        allow = result["by_tests"]["ALLOW"]
        self.assertEqual((allow["violated_tests"], allow["reviewed"]), (4, 4))
        self.assertEqual((allow["false_alarm"]["value"], allow["false_alarm_upper"]["value"]), (0.25, 0.5))
        b = result["by_tests"]["B"]
        # weights: 4 tests of weight 1, 2 tests of weight 5 -> (1 + 5) / (4 + 10)
        self.assertEqual(b["false_alarm"]["value"], round(6 / 14, 4))
        self.assertEqual(result["per_100_tests"]["B"], {"tests": 14, "lower": round(100 * 6 / 14, 2),
                                                         "upper": round(100 * 7 / 14, 2)})
        self.assertEqual(result["differences"]["B - ALLOW"]["false"]["value"], round(6 / 14 - 0.25, 4))
        self.assertIn(result["h2"], ("shown", "not_shown"))
        self.assertEqual(result["labels"], {"ambiguous": 1, "defective": 2, "sound": 3})


class EvalReviewTest(unittest.TestCase):
    """The summary of the review of eval (in git) is repeated from the labels, the key and the records (outside git)."""

    def test_repeat_gives_the_same_bytes(self):
        import json
        from scripts import ner_eval
        from tests import needs
        models = ("natasha", "wikineural_mbert", "xlmr_large_wikiann", "rubert_collection3")
        needs.require(*[f"outputs/ner/eval/runs/{m}/records.jsonl" for m in models])
        summary = ner_eval.ingest_review(write=False)
        self.assertEqual(json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
                         (needs.ROOT / "outputs/ner/eval/review/summary.json").read_text(encoding="utf8"))
        self.assertIs(summary["independent"], False)
        self.assertLessEqual(sum(summary["labels"].values()), 150)
        packet = json.loads((needs.ROOT / "outputs/ner/eval/review/packet.json").read_text(encoding="utf8"))
        self.assertLessEqual(packet["strata"]["R2"]["taken"], 40)


if __name__ == "__main__":
    unittest.main()
