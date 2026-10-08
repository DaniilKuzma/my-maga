"""NIR-2 data (PLAN_NIR2.md, Задача 2): integrity of data/sberquad_val*.jsonl and their manifest.

Texts are processed only programmatically; nothing is printed.
"""
import json
import unittest

from nir1.inputs import iter_sources
from nir2 import data
from scripts.audit_sberquad import digest
from tests import needs

ROOT = data.ROOT


def read(name):
    return [json.loads(line) for line in (ROOT / data.FILES[name]).read_text(encoding="utf8").splitlines()]


class SplitRuleTest(unittest.TestCase):
    def test_normalisation_and_split_are_deterministic(self):
        self.assertEqual(data.normalized("  Москва — \n столица "), "Москва — столица")
        self.assertEqual(data.part_of("Текст."), data.part_of("Текст."))
        self.assertEqual(data.part_of("Два  слова."), data.part_of("Два слова."))  # near-duplicates stay together

    def test_split_share_on_synthetic_contexts(self):
        parts = [data.part_of(f"Контекст номер {i}.") for i in range(5000)]
        self.assertAlmostEqual(parts.count("dev") / len(parts), data.DEV_SHARE, delta=0.02)

    def test_overlap_counts_exact_and_normalised(self):
        report, excluded = data.overlaps({"А б.", "В  г.", "Д е."}, {"ref": {"А б.", "В г."}})
        self.assertEqual(report["ref"], {"contexts_exact": 1, "contexts_normalized_only": 1})
        self.assertEqual(excluded, {"А б.", "В  г."})

    def test_pair_overlap(self):
        train = [{"id": 1, "context": "К.", "question": "Что?"}]
        rows = [{"id": 7, "context": "К.", "question": "Что?"}, {"id": 8, "context": "К.", "question": "Где?"},
                {"id": 9, "context": "К. ", "question": " Что?"}]
        report, seen = data.pair_overlap(rows, train)
        self.assertEqual(report, {"questions_exact": 1, "questions_normalized_only": 1})
        self.assertEqual(seen, {"7", "9"})


@unittest.skipUnless(data.MANIFEST.exists(), "NIR-2 data not built (python scripts/nir2_data.py build)")
class DataFilesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(data.MANIFEST.read_text(encoding="utf8"))
        cls.rows = {name: read(name) for name in data.FILES}

    def test_hashes_match_manifest(self):
        for name, facts in self.manifest["files"].items():
            self.assertEqual(digest((ROOT / facts["path"]).read_bytes()), facts["sha256"], name)
        for path, value in self.manifest["nir1_files"].items():
            self.assertEqual(digest((ROOT / path).read_bytes()), value, path)

    def test_dev_and_eval_partition_validation_by_context(self):
        ids = {name: [str(r["id"]) for r in rows] for name, rows in self.rows.items()}
        self.assertEqual(len(ids["all"]), len(set(ids["all"])))
        self.assertFalse(set(ids["dev"]) & set(ids["eval"]))
        self.assertEqual(set(ids["dev"]) | set(ids["eval"]), set(ids["all"]))
        for name in ("dev", "eval"):
            self.assertTrue(all(data.part_of(r["context"]) == name for r in self.rows[name]))
        self.assertFalse({r["context"] for r in self.rows["dev"]} & {r["context"] for r in self.rows["eval"]})
        share = len({r["context"] for r in self.rows["dev"]}) / len({r["context"] for r in self.rows["all"]})
        self.assertAlmostEqual(share, data.DEV_SHARE, delta=0.03)

    def test_no_context_shared_with_nir1_data_or_xquad(self):
        kept = {r["context"] for r in self.rows["all"]}
        near = {data.normalized(c) for c in kept}
        for path in data.NIR1_FILES:
            contexts = data.file_contexts(path)
            self.assertFalse(kept & contexts, path)
            self.assertFalse(near & {data.normalized(c) for c in contexts}, path)

    def test_accounting_is_consistent(self):
        a = self.manifest["accounting"]
        self.assertFalse(a["test_has_answers"])
        self.assertEqual(a["validation_source"]["questions"] - a["excluded"]["questions"]
                         - a["excluded"]["questions_of_train_pairs_in_other_contexts"],
                         self.manifest["files"]["all"]["checks"]["questions"])
        self.assertEqual(a["validation_source"]["contexts"] - a["excluded"]["contexts"]
                         - a["excluded"]["contexts_left_without_questions"],
                         self.manifest["files"]["all"]["checks"]["contexts"])

    def test_generator_reads_every_question(self):
        for name in data.FILES:
            self.assertEqual(sum(1 for _ in iter_sources(ROOT / data.FILES[name], "jsonl")), len(self.rows[name]))

    def test_rows_are_unchanged_validation_rows(self):
        for row in self.rows["all"][:50]:
            self.assertEqual(sorted(row), ["answers", "context", "id", "question", "title"])
            self.assertEqual(len(row["answers"]["text"]), len(row["answers"]["answer_start"]))


@unittest.skipUnless(data.MANIFEST.exists(), "NIR-2 data not built (python scripts/nir2_data.py build)")
@needs.need(*(s["path"].relative_to(needs.ROOT).as_posix() for s in data.sources().values()))
class RebuildTest(unittest.TestCase):
    def test_rebuild_from_pinned_sources_is_identical(self):
        self.assertEqual(data.verify(), [])


if __name__ == "__main__":
    unittest.main()
