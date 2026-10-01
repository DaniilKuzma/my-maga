"""Extension of NIR-2: corpus E, the control model data and the extension freeze (PLAN_NIR2.md, block 6, Задача 20)."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from nir2 import data, extension
from scripts import nir2_protocol as protocol
from scripts.audit_sberquad import canonical, digest


class RulesTest(unittest.TestCase):
    def test_split_follows_the_normalised_context(self):
        self.assertEqual(extension.part_of("Москва  — столица."), extension.part_of("Москва — столица."))
        parts = {extension.part_of(f"контекст номер {i}") for i in range(200)}
        self.assertEqual(parts, {"A", "B"})
        share = sum(extension.in_sanity(f"контекст номер {i}") for i in range(4000)) / 4000
        self.assertLess(abs(share - extension.SANITY_SHARE), 0.02)

    def test_overlap_counts_exact_and_normalised(self):
        self.assertEqual(extension.overlap({"а  б", "в", "г"}, {"а б", "в"}), {"exact": 1, "normalized_only": 1})

    def test_ctrl_rows_keep_only_allowed_contexts(self):
        order = ["r1", "r2", "e1", "e2", "e3", "v1"]
        groups = {c: [{"id": str(i), "context": c, "question": "q", "answers": {"text": ["x"], "answer_start": [0]}}]
                  for i, c in enumerate(order)}
        e_rows = [groups[c][0] for c in ("e1", "e2", "e3")]
        files = {data.FILES["dev"]: {"v1"}, data.FILES["eval"]: {"r2"}, "data/xquad_ru.jsonl": set()}
        with mock.patch.object(extension, "TRAIN_RANKS", 2), \
                mock.patch.object(data, "file_contexts", lambda path: files[path]):
            rows, accounting = extension.ctrl_rows(groups, order, e_rows)
        chosen = {r["context"] for name in rows for r in rows[name]}
        e_b = {c for c in ("e1", "e2", "e3") if extension.part_of(c) == "B"}
        self.assertEqual(chosen, ({"r1", "v1"} | e_b))
        self.assertEqual(accounting["removed_close_to_evaluation"], 1)   # r2 is an eval context


@unittest.skipUnless(extension.DATA_MANIFEST.exists(), "extension data not built (scripts/nir2_extension.py data)")
class DataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(extension.DATA_MANIFEST.read_text(encoding="utf8"))
        cls.e = extension.file_rows(extension.FILES["E"])
        cls.train = extension.file_rows(extension.FILES["ctrl_train"])
        cls.sanity = extension.file_rows(extension.FILES["ctrl_sanity"])

    def test_written_data_are_intact(self):
        self.assertEqual(extension.verify(), [])
        self.assertEqual(self.manifest["code_sha256"], digest(Path(extension.__file__).read_bytes()))

    def test_corpus_e(self):
        contexts = {r["context"] for r in self.e}
        self.assertEqual((len(contexts), len(self.e)), (3992, 21042))
        references = data.file_contexts(data.FILES["all"]) | data.file_contexts("data/xquad_ru.jsonl") | \
            set().union(*(data.file_contexts(p) for p in data.NIR1_FILES))
        self.assertEqual(extension.overlap(contexts, references), {"exact": 0, "normalized_only": 0})
        parts = {k: {c for c in contexts if extension.part_of(c) == k} for k in ("A", "B")}
        self.assertEqual(parts["A"] | parts["B"], contexts)
        self.assertEqual((len(parts["A"]), len(parts["B"])), (1978, 2014))

    def test_control_model_never_sees_the_evaluation_contexts(self):
        e_a = {r["context"] for r in self.e if extension.part_of(r["context"]) == "A"}
        e_b = {r["context"] for r in self.e if extension.part_of(r["context"]) == "B"}
        seen = {r["context"] for r in self.train}
        sanity = {r["context"] for r in self.sanity}
        for name, contexts in (("sberquad_val_eval", data.file_contexts(data.FILES["eval"])), ("E_A", e_a),
                               ("xquad_ru", data.file_contexts("data/xquad_ru.jsonl"))):
            self.assertEqual(extension.overlap(seen, contexts), {"exact": 0, "normalized_only": 0}, name)
            self.assertEqual(extension.overlap(sanity, contexts), {"exact": 0, "normalized_only": 0}, name)
        self.assertEqual(extension.overlap(seen, sanity), {"exact": 0, "normalized_only": 0})
        self.assertEqual(e_b - seen - sanity, set())
        self.assertTrue(all(extension.in_sanity(c) for c in sanity))
        self.assertFalse(any(extension.in_sanity(c) for c in seen))
        self.assertEqual((len(self.train), len(self.sanity)), (22355, 1266))

    def test_tydiqa_matches_are_listed(self):
        matched = self.manifest["tydiqa_on_E"]
        self.assertEqual(len(matched["excluded_contexts_sha256"]), sum(matched["matches"].values()))
        hashes = {digest(r["context"]) for r in self.e}
        self.assertLessEqual(set(matched["excluded_contexts_sha256"]), hashes)


@unittest.skipUnless(protocol.EXT_MANIFEST.exists(), "extension not frozen (scripts/nir2_protocol.py freeze --extension)")
class FreezeTest(unittest.TestCase):
    def setUp(self):
        self.document = json.loads(protocol.EXT_MANIFEST.read_text(encoding="utf8"))

    def test_sealed_and_intact(self):
        frozen = self.document["frozen"]
        self.assertEqual(digest(canonical(frozen)), self.document["frozen_sha256"])
        self.assertEqual(frozen["protocol_sha256"], digest(protocol.EXT_PROTOCOL.read_bytes()))
        self.assertEqual(protocol.verify(protocol.EXT_MANIFEST), [])
        self.assertEqual(frozen["settings"]["extension"]["training"], extension.TRAINING)
        for path in (extension.FILES["E"], extension.FILES["ctrl_train"], extension.FILES["ctrl_sanity"]):
            self.assertIn(path, frozen["data_sha256"])
        main = json.loads(protocol.MANIFEST.read_text(encoding="utf8"))
        self.assertEqual(frozen["nir2_manifest_frozen_sha256"], main["frozen_sha256"])

    def test_revisions_go_to_both_manifests(self):
        with tempfile.TemporaryDirectory() as name:
            copies = []
            for source in (protocol.MANIFEST, protocol.EXT_MANIFEST):
                target = Path(name) / source.name
                target.write_text(source.read_text(encoding="utf8"), encoding="utf8")
                copies.append(target)
            written = protocol.revise("nir2/extension.py", "test", "test", manifests=copies)
            self.assertEqual(written, [c.name for c in copies])
            for copy in copies:
                last = json.loads(copy.read_text(encoding="utf8"))["addenda"][-1]
                self.assertEqual((last["kind"], last["path"]), ("code_revision", "nir2/extension.py"))

    def test_a_changed_nir2_manifest_is_reported(self):
        changed = json.loads(json.dumps(self.document))
        changed["frozen"]["nir2_manifest_frozen_sha256"] = "0" * 64
        changed["frozen_sha256"] = digest(canonical(changed["frozen"]))
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "manifest.json"
            path.write_text(json.dumps(changed, ensure_ascii=False), encoding="utf8")
            self.assertIn("NIR-2 manifest changed", protocol.verify(path))


if __name__ == "__main__":
    unittest.main()
