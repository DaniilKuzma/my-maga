"""The order of the writes of search and minimize (THIRD_REVIEW.md, finding 6; PLAN_NIR4_FINISH.md, Задача 4, item 5).

The line that closes a question (searches.jsonl, minimizations.jsonl) is the checkpoint: the lines of the states and
spaces of the question must be on the disk before it. A process killed between the two writes is modelled here: the
data files keep in the process what was not flushed (lost at the kill), the checkpoint file writes at once (a write of
more than 8 KiB goes to the system at once), and the kill comes right after the checkpoint of the second question. The
run continued after it gives the outputs of a run without a stop.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from nir4 import pipeline, settings
from tests import needs

ROOT = pipeline.ROOT
HAS_ENGINES = importlib.util.find_spec("natasha") is not None and importlib.util.find_spec("ufal") is not None
DEMO = json.loads((ROOT / "nir4/data/demo_settings.json").read_text(encoding="utf-8"))
DATA = {"states.jsonl", "spaces.jsonl", "minimal_states.jsonl"}
CHECKPOINTS = {"searches.jsonl": "search", "minimizations.jsonl": "minimize"}
ORIGINAL_OPEN = Path.open


class Killed(Exception):
    pass


class Volatile:
    """A data file of the stage: what is not flushed stays in the process and is lost when it is killed."""

    def __init__(self, stream):
        self.stream, self.pending = stream, []

    def write(self, text):
        self.pending.append(text)
        return len(text)

    def flush(self):
        self.stream.write("".join(self.pending))
        self.stream.flush()
        self.pending = []

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if kind is None:
            self.flush()
        self.stream.close()  # killed: the pending lines never reach the disk
        return False


class Checkpoint(Volatile):
    """The checkpoint file: every write reaches the disk at once; the kill comes after the `at`-th one."""

    def __init__(self, stream, at, written):
        super().__init__(stream)
        self.at, self.written = at, written

    def write(self, text):
        self.stream.write(text)
        self.stream.flush()
        self.written.append(text)
        if len(self.written) == self.at:
            raise Killed()
        return len(text)


def killing_open(stage, at):
    written = []

    def opened(path, mode="r", *args, **kwargs):
        stream = ORIGINAL_OPEN(path, mode, *args, **kwargs)
        if mode != "a":
            return stream
        if path.name in DATA:
            return Volatile(stream)
        if CHECKPOINTS.get(path.name) == stage:
            return Checkpoint(stream, at, written)
        return stream
    return opened


@unittest.skipUnless(HAS_ENGINES, "natasha or ufal.udpipe not installed")
@needs.udpipe  # the profile P-strict of the demonstration parses with UDPipe
class OrderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.settings = settings.normalize({**DEMO, "name": "order"})
        cls.whole = pipeline.run_stages(cls.settings, "minimize", root=Path(cls.temp.name) / "whole")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def killed_and_continued(self, stage):
        root = Path(self.temp.name) / f"killed-{stage}"
        with mock.patch.object(Path, "open", killing_open(stage, at=2)):
            with self.assertRaises(Killed):
                pipeline.run_stages(self.settings, "minimize", root=root)
        return pipeline.run_stages(self.settings, "minimize", root=root)

    def test_killed_in_search(self):
        done = self.killed_and_continued("search")
        for stage in ("search", "minimize"):
            self.assertEqual(done[stage]["outputs"], self.whole[stage]["outputs"], stage)

    def test_killed_in_minimize(self):
        done = self.killed_and_continued("minimize")
        self.assertEqual(done["minimize"]["outputs"], self.whole["minimize"]["outputs"])


if __name__ == "__main__":
    unittest.main()
