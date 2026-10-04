"""Numbers of the conclusions (PLAN_NIR3.md, Задача 21; scripts/nir3_eval.py conclusions).

How a search ends at a budget, its run with the largest budget read as the prefix; the confirmed chains and their
Horvitz–Thompson totals from labels on a synthetic key.
"""
import json
from pathlib import Path
import tempfile
import unittest

from scripts import nir3_eval as ev
from tests.test_nir3_review import item


def record(queries, stopped_by, complete, violations=()):
    return {"queries": queries, "stopped_by": stopped_by, "space": {"complete": complete},
            "violations": [{"query_index": q} for q in violations]}


class StopTest(unittest.TestCase):
    def test_ends_by_budget(self):
        found = record(40, "space", True, violations=(5, 30))
        self.assertEqual([ev.stop_at(found, b) for b in (4, 8, 32)], ["budget", "violation", "violation"])
        clean = record(40, "space", True)  # the whole space of 40 states queried without a violation
        self.assertEqual([ev.stop_at(clean, b) for b in (8, 16, 32, 64)], ["budget"] * 3 + ["space"])
        self.assertEqual(ev.stop_at(record(64, "budget", False), 64), "budget")
        self.assertEqual(ev.stop_at(record(64, "strategy", False), 64), "strategy")  # stopped with the last query
        self.assertEqual(ev.stop_at(record(16, "space", True), 16), "space")  # space and budget end together
        tries = record(10, "tries", False)  # S1 out of tries
        self.assertEqual([ev.stop_at(tries, b) for b in (8, 16)], ["budget", "strategy"])


class ConfirmedTest(unittest.TestCase):
    def test_horvitz_thompson(self):
        items = []
        for n in range(40):
            items.append({**item("c", f"s{n}", 1), "selected": True, "review_item": f"N{n:04d}", "prior": None})
            items.append({**item("c", f"t{n}", 2, fully=n % 3 == 0), "selected": n < 30,
                          "review_item": f"M{n:04d}" if n < 30 else None, "prior": None})
        key = {"groups": {"c|1|no_defer": {"inclusion_probability": 1.0},
                          "c|2|no_defer": {"inclusion_probability": 0.75}}, "items": items}
        packet = [{"item": i["review_item"], "steps": [{}] * i["length"]} for i in items if i["review_item"]]
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            text = "".join(json.dumps(p) + "\n" for p in packet)
            (d / "packet.jsonl").write_text(text, encoding="utf8")
            key["packet_sha256"] = ev.digest(text)
            (d / "key.json").write_text(json.dumps(key, default=sorted), encoding="utf8")
            sound = lambda name: name.startswith("N") or int(name[1:]) % 2 == 1
            labels = [{"item": p["item"], "label": "sound" if sound(p["item"]) else "defective_move",
                       "move": None if sound(p["item"]) else 1, "note": "", "independent": False,
                       "packet_sha256": key["packet_sha256"]} for p in packet]
            (d / "labels.jsonl").write_text("".join(json.dumps(l) + "\n" for l in labels), encoding="utf8")
            numbers = ev.confirmed_numbers(d)
            sound, label = ev.review_weights(d)
        self.assertEqual((sound[("c", "s3")], sound[("c", "t1")], sound[("c", "t2")]), (1.0, 1.0, 0.0))  # labelled
        self.assertEqual(sound[("c", "t35")], 0.5)  # not selected: the share of sound among the labelled of its group
        self.assertEqual(len(label), 70)
        self.assertEqual(numbers["all"]["labelled"], 70)
        self.assertEqual(numbers["all"]["sound"], 55)
        self.assertEqual(numbers["all"]["estimated_states"], 80.0)  # every group back to its size
        self.assertEqual(numbers["all"]["estimated_sound"], 60.0)  # 40 + 15 / 0.75
        self.assertAlmostEqual(numbers["all"]["false_alarm_share_lower"], 0.25)
        self.assertEqual(numbers["by_length"]["2"]["estimated_sound"], 20.0)
        # interaction chains with every proper subchain tested: n in 0, 3, ..., 27 (10), the odd ones sound (5)
        self.assertEqual((numbers["interaction_fully_checked"]["labelled"],
                          numbers["interaction_fully_checked"]["sound"]), (10, 5))


class RecaseRegressionTest(unittest.TestCase):
    def test_casing_items_and_the_rest(self):
        from unittest import mock
        items = [{**item("c", f"s{n}", 2, defer=n == 1), "selected": True, "review_item": f"N{n:04d}", "prior": None}
                 for n in range(4)]
        items[0]["generator_statuses"] = ["ALLOW", "DEFER"]
        key = {"groups": {"c|2|no_defer": {"inclusion_probability": 1.0}, "c|2|defer": {"inclusion_probability": 1.0}},
               "items": items}
        packet = [{"item": i["review_item"], "steps": [{}, {}]} for i in items]
        notes = {"N0000": (2, "прописная буква в середине предложения"), "N0001": (1, "разрыв группы; далее «рибо» "
                 "со строчной"), "N0002": (1, "разрыв группы"), "N0003": (None, "")}
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            text = "".join(json.dumps(p) + "\n" for p in packet)
            (d / "packet.jsonl").write_text(text, encoding="utf8")
            key["packet_sha256"] = ev.digest(text)
            (d / "key.json").write_text(json.dumps(key, default=sorted), encoding="utf8")
            labels = [{"item": n, "label": "defective_move" if m else "sound", "move": m, "note": note,
                       "independent": False, "packet_sha256": key["packet_sha256"]} for n, (m, note) in notes.items()]
            (d / "labels.jsonl").write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in labels),
                                            encoding="utf8")
            with mock.patch.object(ev, "require_freeze"), mock.patch.object(ev.protocol, "add_addenda"), \
                    mock.patch.object(ev, "CASING_WITH_OTHER", {"N0001": 2}):
                counts = ev.handoff(d / "regression.json", d)
            document = json.loads((d / "regression.json").read_text(encoding="utf8"))
        self.assertEqual((counts["casing"], counts["casing_only"], counts["unchanged"]), (2, 1, 2))
        first, second = document["casing"]
        self.assertEqual((first["casing"]["kind"], first["casing"]["step"], first["casing"]["generator_status"]),
                         ("capital_inside", 2, "DEFER"))
        self.assertEqual((second["casing"]["kind"], second["casing"]["step"], second["other_defect"]),
                         ("lower_name", 2, True))
        self.assertTrue(all(e["expected"] == "unchanged" for e in document["unchanged"]))


if __name__ == "__main__":
    unittest.main()
