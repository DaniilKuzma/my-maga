"""Review of the minimal chains (PLAN_NIR3.md, Задача 20; scripts/nir3_eval.py packet / review, protocol §8–9).

The cap and the selection with the prior labels; the view of a minimal chain (dev questions, fake model); the reading
of Ц3 and Ц4 from labels on a synthetic key (nothing is written to the manifest).
"""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts import nir3_eval as ev
from tests import needs

HAS_NATASHA = importlib.util.find_spec("natasha") is not None


def item(corpus, state, length, defer=False, cluster="c0", found=("m1|R1|P-base",), klass=None, fully=True):
    return {"corpus": corpus, "state_id": state, "input_index": 0, "context_cluster": cluster, "length": length,
            "class": klass or ("single_step" if length == 1 else "interaction"), "fully_checked": fully,
            "families": ["f"] * length, "generator_statuses": ["DEFER" if defer else "ALLOW"] * length,
            "defer_step": defer, "group": f"{corpus}|{min(length, 3)}{'+' if length >= 3 else ''}|"
                                          f"{'defer' if defer else 'no_defer'}", "found": set(found)}


class SelectionTest(unittest.TestCase):
    def test_cap(self):
        items = {}
        for n in range(30):
            items[("c", f"a{n}")] = item("c", f"a{n}", 1)
            items[("c", f"b{n}")] = item("c", f"b{n}", 2)
        prior = {f"a{n}": ("sound", None, "x") for n in range(30)}  # every state of length 1 has a prior label
        with mock.patch.object(ev, "NEW_LIMIT", 10):
            cap, groups, chosen, new = ev.selection(items, prior)
        self.assertEqual((cap, new), (10, 10))  # the prior labels do not count against the limit
        self.assertEqual(len(chosen["c|1|no_defer"]), 10)
        order = sorted(groups["c|2|no_defer"], key=lambda k: ev.digest(ev.REVIEW_SEED + "\n" + k[1]))
        self.assertEqual(chosen["c|2|no_defer"], order[:10])
        with mock.patch.object(ev, "NEW_LIMIT", 1000):
            self.assertEqual(ev.selection(items, prior)[0], 100)  # never above the cap per group of the protocol


class ReviewTest(unittest.TestCase):
    def test_reading_from_labels(self):
        items = []
        for n in range(40):
            items.append({**item("c", f"s{n}", 1, cluster=f"x{n % 20}", found=("m1|R1|P-base", "m2|R1|P-wide")),
                          "found": ["m1|R1|P-base", "m2|R1|P-wide"], "selected": True, "review_item": f"N{n:04d}",
                          "prior": None})
            items.append({**item("c", f"t{n}", 2, cluster=f"x{n % 20}", found=("m1|R2|P-wide",)),
                          "found": ["m1|R2|P-wide"], "selected": n < 30, "review_item": f"M{n:04d}" if n < 30 else None,
                          "prior": None})
        key = {"groups": {"c|1|no_defer": {"inclusion_probability": 1.0}, "c|2|no_defer": {"inclusion_probability": 0.75}},
               "items": items}
        packet = [{"item": i["review_item"], "steps": [{}] * i["length"]} for i in items if i["review_item"]]
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            text = "".join(json.dumps(p) + "\n" for p in packet)
            (d / "packet.jsonl").write_text(text, encoding="utf8")
            key["packet_sha256"] = ev.digest(text)
            (d / "key.json").write_text(json.dumps(key), encoding="utf8")
            labels = [{"item": p["item"], "label": "sound" if p["item"].startswith("N") or int(p["item"][1:]) % 2
                       else "defective_move", "move": None if p["item"].startswith("N") or int(p["item"][1:]) % 2 else 2,
                       "note": "", "independent": False, "packet_sha256": key["packet_sha256"]} for p in packet]
            (d / "labels.jsonl").write_text("".join(json.dumps(l) + "\n" for l in labels), encoding="utf8")
            with mock.patch.object(ev, "require_freeze"), mock.patch.object(ev.protocol, "add_addenda") as add:
                result = ev.review(d, d / "confirmed.json")
            self.assertEqual(add.call_count, 1)
            self.assertEqual(result["c3"]["length >= 2 - length 1"], "above_0")  # half of the long chains defective
            self.assertEqual(result["counts"]["labels"], {"sound": 55, "defective_move": 15})
            self.assertEqual(result["c4"]["verdict"], "confirmed")
            confirmed = json.loads((d / "confirmed.json").read_text(encoding="utf8"))["chains"]
            self.assertEqual(len(confirmed), 55)
            summary = json.loads((d / "summary.json").read_text(encoding="utf8"))
            self.assertAlmostEqual(summary["false_alarms_per_100_questions"]["all"]["lower"],
                                   round(100 * 15 / 0.75 / summary["questions"], 3))
            bad = labels[:-1]  # an item without a label stops the reading
            (d / "labels.jsonl").write_text("".join(json.dumps(l) + "\n" for l in bad), encoding="utf8")
            with mock.patch.object(ev, "require_freeze"), self.assertRaises(SystemExit):
                ev.review(d, d / "confirmed.json")


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class PacketTest(unittest.TestCase):
    @needs.udpipe
    def test_view_of_a_minimal_chain(self):
        from collections import Counter
        from tests.test_nir3_search import FakeReader, fake_oracle
        ev.init_worker()
        parse, second = ev.WORKER["parse"], ev.WORKER["second"]
        rows = ev.rows_of("sberquad_val_dev")[:40]
        seen = Counter()
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(ev, "STORED", Path(directory)):
            (Path(directory) / "sberquad_val_dev").mkdir()
            model = fake_oracle(directory, FakeReader({row["context"] for row in rows}))
            for i, row in enumerate(rows):
                first = ev.question(("sberquad_val_dev", i, row))
                ev.build_question(("sberquad_val_dev", i, row, first["combos"]))
                lines, _ = ev.question_runs(ev.load_spaces("sberquad_val_dev", i), model, False, False, Counter())
                records = [json.loads(l) for l in lines]
                if not any(r["violations"] for r in records):
                    continue
                out, _ = ev.minimize_question("sberquad_val_dev", "fake", i, records, model, parse, second, False)
                for m in (json.loads(l) for l in out):
                    if m["type"] != "min" or seen[m["minimal"]["length"]] >= 3:
                        continue
                    minimal = m["minimal"]
                    entry = {"corpus": "sberquad_val_dev", "input_index": i, "state_id": minimal["state_id"],
                             "origin": ("fake", m["combo"], m["violation_state_id"], tuple(minimal["indices"]))}
                    view = ev.packet_item(entry, "N0001", parse, second)
                    self.assertEqual(len(view["steps"]), minimal["length"])
                    self.assertTrue(all(s["before"] != s["after"] for s in view["steps"]))
                    self.assertEqual(view["question"], row["question"])
                    self.assertTrue(all(g in view["answer_sentence_after"] for g in view["gold_after"]))
                    self.assertTrue(set(view) == {"item", "question", "gold_before", "gold_after",
                                                  "answer_sentence_before", "answer_sentence_after", "steps"})
                    seen[minimal["length"]] += 1
        self.assertGreater(seen[1], 0)
        self.assertGreater(seen[2], 0)


if __name__ == "__main__":
    unittest.main()
