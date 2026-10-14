"""The key of a packet pins every file of labels (THIRD_REVIEW.md, finding 8; PLAN_NIR4_FINISH.md, Задача 4, item 7).

key_opened.json keeps the SHA-256 of labels.jsonl and of every labels.<name>.jsonl of the other reviewers (they go to
the agreement of the reviewers, nir4/reading.py): an edit of any of them, or a new one, after the key is a problem of
the labels. A key opened before (the four runs of the protocol of semester 4) keeps its meaning: labels.jsonl only.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from nir4 import pipeline, review
from scripts.audit_sberquad import digest


def packet(directory, items=("a", "b")):
    text = "".join(json.dumps({"item": i, "steps": [{"n": 1}]}) + "\n" for i in items)
    (directory / "packet.jsonl").write_text(text, encoding="utf-8", newline="\n")
    return digest(text.encode("utf-8"))


def labels(directory, name, sha, reviewer, label="sound"):
    rows = [{"item": i, "label": label, "move": None, "note": "", "reviewer": reviewer, "independent": False,
             "packet_sha256": sha} for i in ("a", "b")]
    (directory / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")


class KeyTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.dir = Path(self.temp.name)
        self.sha = packet(self.dir)
        labels(self.dir, "labels.jsonl", self.sha, "assistant")
        labels(self.dir, "labels.bob.jsonl", self.sha, "bob")

    def tearDown(self):
        self.temp.cleanup()

    def test_every_file_of_labels_is_pinned(self):
        marker = review.open_key(self.dir)
        self.assertEqual(sorted(marker["label_files_sha256"]), ["labels.bob.jsonl", "labels.jsonl"])
        self.assertEqual(review.labels_problems(self.dir), [])
        labels(self.dir, "labels.bob.jsonl", self.sha, "bob", label="defective_source")
        problems = review.labels_problems(self.dir)
        self.assertEqual(len(problems), 1)
        self.assertIn("labels.bob.jsonl изменены после открытия ключа", problems[0])

    def test_a_new_file_after_the_key(self):
        review.open_key(self.dir)
        labels(self.dir, "labels.carol.jsonl", self.sha, "carol")
        self.assertIn("labels.carol.jsonl появился после открытия ключа", " ".join(review.labels_problems(self.dir)))
        (self.dir / "labels.bob.jsonl").unlink()
        self.assertIn("labels.bob.jsonl", " ".join(review.labels_problems(self.dir)))

    def test_a_key_opened_before(self):
        """A marker without label_files_sha256 (written before Задача 4): labels.jsonl only, as before."""
        marker = review.open_key(self.dir)
        old = {k: v for k, v in marker.items() if k != "label_files_sha256"}
        pipeline.write_atomic(self.dir / "key_opened.json", pipeline.dump(old))
        labels(self.dir, "labels.bob.jsonl", self.sha, "bob", label="defective_source")
        self.assertEqual(review.labels_problems(self.dir), [])
        labels(self.dir, "labels.jsonl", self.sha, "assistant", label="defective_source")
        self.assertIn("labels.jsonl изменены после открытия ключа", review.labels_problems(self.dir)[0])

    def test_the_runs_of_the_protocol(self):
        """The keys of the four runs of the protocol of semester 4 read as before: their labels match their keys."""
        markers = sorted(pipeline.ROOT.glob("outputs/nir4/eval/runs/*/packet/key_opened.json"))
        self.assertEqual(len(markers), 4)
        for marker in markers:
            self.assertEqual(review.labels_problems(marker.parent), [], marker)


if __name__ == "__main__":
    unittest.main()
