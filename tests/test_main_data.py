"""Main-experiment inputs (PLAN.md, З17): registered, reproducible, disjoint from the development data.

Comparisons use hashes and counts only, so a failure never prints texts that are read first in З21-З22.
"""
import json
import unittest

from nir1.inputs import iter_sources
from scripts import main_experiment as experiment
from scripts.audit_sberquad import digest

ROOT = experiment.ROOT


class MainDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = json.loads(experiment.MANIFEST.read_text(encoding="utf8"))
        cls.data = cls.document["frozen"]["data"]
        cls.entries = {a["path"]: a for a in cls.document["addenda"] if a.get("kind") == "data"}
        cls.splits, cls.xquad = experiment.load_sources(cls.data)  # cached pinned files, hashes checked

    def test_files_match_their_addenda(self):
        for spec in (self.data["sberquad"], self.data["xquad"]):
            entry = self.entries[spec["output"]]
            path = ROOT / spec["output"]
            self.assertEqual(digest(path.read_bytes()), entry["sha256"])
            self.assertEqual(sum(1 for _ in iter_sources(path, "jsonl")), entry["checks"]["questions"])
            self.assertGreater(entry["written_at_utc"], self.document["prepared_at_utc"])

    def test_sberquad_main_is_ranks_501_1500_with_all_questions(self):
        rows = experiment.sberquad_main(self.splits["train"], [501, 1500])
        self.assertEqual(digest(experiment.jsonl(rows)), self.entries["data/sberquad_main.jsonl"]["sha256"])
        groups, order = experiment.sberquad_order(self.splits["train"])
        chosen = {r["context"] for r in rows}
        self.assertEqual(chosen, set(order[500:1500]))
        self.assertEqual(len(rows), sum(len(groups[c]) for c in chosen))
        self.assertFalse(chosen & set(order[:500]))
        self.assertFalse(chosen & experiment.historical_contexts())

    def test_development_samples_come_from_the_same_order(self):
        # The historical samples are the first contexts of the same order: the main data continue it.
        _, order = experiment.sberquad_order(self.splits["train"])
        self.assertTrue(experiment.historical_contexts() <= set(order[:500]))

    def test_xquad_is_whole_and_disjoint_from_sberquad(self):
        kept, overlap = experiment.xquad_kept(self.xquad, self.splits)
        self.assertEqual(digest(experiment.jsonl(kept)), self.entries["data/xquad_ru.jsonl"]["sha256"])
        self.assertEqual(overlap, {"paragraphs_exact": 0, "paragraphs_normalized_only": 0, "questions_excluded": 0})
        self.assertEqual((len(kept), len({r["context"] for r in kept})), (1190, 240))

    def test_overlap_check_catches_exact_and_normalized_copies(self):
        sber = {"train": [{"context": "Текст  абзаца.\nВторое предложение."}]}
        rows = [{"context": "Текст абзаца. Второе предложение.", "id": "a"},
                {"context": "Текст  абзаца.\nВторое предложение.", "id": "b"},
                {"context": "Другой абзац.", "id": "c"}]
        kept, overlap = experiment.xquad_kept(rows, sber)
        self.assertEqual([r["id"] for r in kept], ["c"])
        self.assertEqual(overlap, {"paragraphs_exact": 1, "paragraphs_normalized_only": 1, "questions_excluded": 2})


if __name__ == "__main__":
    unittest.main()
