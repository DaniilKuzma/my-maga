"""validity/packet.py and scripts/validity_packet.py (research/validity.md §3, §12): the sample, the blind packet, the repeats, the
labels as they are written. The recorded packet is checked when it is there."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import validity
from scripts import validity_packet as c
from validity import packet as p

SEEN = {"q": {"type", "question", "sentence", "answer", "id"}, "s": {"type", "before", "after", "question", "answer_before", "answer_after", "id"}}


def test_row(n):
    before, after = f"В {1900 + n} году Иван построил дом.", f"Иван построил дом в {1900 + n} году."
    at = lambda x: x.index(str(1900 + n))
    return {"test_id": f"t{n}", "question": f"Когда Иван построил дом {n}?", "input_index": n, "new_context": after, "source": {"context": before},
            "mapped_answers": [{"source_start": at(before), "source_text": str(1900 + n), "start": at(after), "text": str(1900 + n)}]}


class PacketTest(unittest.TestCase):
    def setUp(self):
        self.suite = {f"t{n}": test_row(n) for n in range(900)}
        self.rows = [{"model": m, "test_id": f"t{n}", "status": validity.LAYERS[n % 3], "source_correct": (n + k) % 7 > 0,
                      "violation": (n + k) % 7 > 0 and (n + k) % 5 == 0} for k, m in enumerate(("a", "b")) for n in range(900)]
        self.patch = mock.patch.dict(p.LABELS, {"ALLOW": 30, "DEFER": 30, "REJECT": 60})
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_the_sample(self):
        got, row = p.select(self.rows), {(r["model"], r["test_id"]): r for r in self.rows}
        for sample, pairs in got.items():
            self.assertEqual(len(set(pairs)), 120)
            self.assertEqual([row[x]["status"] for x in pairs], ["ALLOW"] * 30 + ["DEFER"] * 30 + ["REJECT"] * 60)
            self.assertTrue(all(row[x]["source_correct"] and row[x]["violation"] == (sample == "violations") for x in pairs))
        self.assertEqual(got, p.select(self.rows[::-1]))
        chosen = [x for x in got["random"] if row[x]["status"] == "ALLOW"]
        rest = {k for k, r in row.items() if r["status"] == "ALLOW" and r["source_correct"] and not r["violation"]} - set(chosen)
        order = lambda x: p.digest(validity.SEEDS["random"] + "\n" + x[0] + "\n" + x[1])
        self.assertLess(max(map(order, chosen)), min(map(order, rest)))

    def test_the_packet_is_blind_and_the_repeats_are_apart(self):
        units, packet, key = p.build(self.rows, self.suite)
        place = {u["id"]: (name, u) for name, rows in packet.items() for u in rows}
        self.assertEqual(sum(map(len, packet.values())), len(units) + len(key["repeats"]))
        self.assertTrue(all(set(u) == SEEN[name[0]] and u["id"][0] == name[0] for name, u in place.values()))
        self.assertGreater(len(key["repeats"]), 2)
        for again, first in key["repeats"].items():
            self.assertNotEqual(place[again][0], place[first][0])
            self.assertEqual({**place[again][1], "id": 0}, {**place[first][1], "id": 0})
        used = {t[k] for t in key["tests"].values() for k in ("source", "step")}
        self.assertEqual(used, {u["id"] for u in units})

    def test_the_lines_of_the_labels(self):
        rows = [{"id": "s1"}, {"id": "s2"}]
        self.assertEqual(p.parse("s", rows, "2 MARKED SAME CORRECT М1 глагол в конце\n1 OK SAME CORRECT")[2],
                         {"id": "s2", "grammar": "MARKED", "meaning": "SAME", "answer": "CORRECT", "note": "М1 глагол в конце"})
        for wrong in ("3 OK SAME CORRECT", "1 OK SAME", "1 SAME OK CORRECT", "1 OK SAME CORRECT\n1 OK SAME CORRECT"):
            with self.assertRaises(ValueError):
                p.parse("s", rows, wrong)


class CommandTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        patch = mock.patch.object(c, "REVIEW", self.root)
        patch.start()
        self.addCleanup(patch.stop)
        c.write(self.root / "batches/q001.jsonl", [p.units_of(test_row(n))[0] for n in range(3)])
        self.good, self.other = self.root / "good.jsonl", self.root / "other.jsonl"
        self.good.write_text('{"model":"%s"}\n' % p.MODEL, encoding="utf-8")
        self.other.write_text('{"model":"%s"}\n{"model":"claude-other"}\n' % p.MODEL, encoding="utf-8")

    def call(self, command, text="", transcript=None):
        with mock.patch("sys.stdin", io.StringIO(text)), contextlib.redirect_stdout(io.StringIO()) as out:
            command(SimpleNamespace(batch=["q001"], transcript=transcript or self.good))
        return out.getvalue()

    def test_save_and_fix(self):
        for text, transcript in (("1 OK\n2 OK", self.good), ("1 OK\n2 OK\n3 OK", self.other)):
            with self.assertRaises(SystemExit):
                self.call(c.save, text, transcript)
        self.assertFalse((self.root / "a1/q001.jsonl").exists())
        self.call(c.save, "1 OK\n2 DEFECT не тот год\n3 OK")
        with self.assertRaises(SystemExit):
            self.call(c.save, "1 OK\n2 OK\n3 OK")
        shown = self.call(c.reread)
        self.assertLess(shown.index("Когда Иван построил дом 1?"), shown.index("положительные"))
        self.call(c.fix, "2 QUESTIONABLE")
        self.assertEqual([r["source"] for r in c.read(self.root / "a1/q001.jsonl")], ["OK", "QUESTIONABLE", "OK"])
        self.assertEqual(c.read(self.root / "a1_changes.jsonl")[0]["old"]["source"], "DEFECT")
        self.assertEqual(c.read(self.root / "a1_log.jsonl")[0]["model"], p.MODEL)


@unittest.skipUnless((c.REVIEW / "packet.json").exists(), "no packet")
class RecordTest(unittest.TestCase):
    def test_the_recorded_packet(self):
        import hashlib
        document = json.loads((c.REVIEW / "packet.json").read_text(encoding="utf-8"))
        sha = lambda path: hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        self.assertEqual(sha(c.REVIEW / "units.jsonl"), document["units_sha256"])
        self.assertEqual({x.stem: sha(x) for x in (c.REVIEW / "batches").glob("*.jsonl")}, document["batches_sha256"])
        self.assertEqual((document["labels"], document["annotator"]), (p.LABELS, p.MODEL))
        rows = [(x.stem[0], r) for x in (c.REVIEW / "batches").glob("*.jsonl") for r in c.read(x)]
        self.assertTrue(all(set(r) == SEEN[kind] for kind, r in rows))
        self.assertEqual(len({r["id"] for _, r in rows}), sum(document["units"].values()) + document["repeats"])


if __name__ == "__main__":
    unittest.main()
