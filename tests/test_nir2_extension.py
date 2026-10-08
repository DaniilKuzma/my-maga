"""Extension of NIR-2: corpus E, the control model data and the extension freeze (PLAN_NIR2.md, block 6, Задача 20)."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from nir2 import data, extension
from scripts import nir2_protocol as protocol
from scripts.audit_sberquad import canonical, digest
from tests import needs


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

    @needs.udpipe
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

    @needs.udpipe
    def test_a_changed_nir2_manifest_is_reported(self):
        changed = json.loads(json.dumps(self.document))
        changed["frozen"]["nir2_manifest_frozen_sha256"] = "0" * 64
        changed["frozen_sha256"] = digest(canonical(changed["frozen"]))
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "manifest.json"
            path.write_text(json.dumps(changed, ensure_ascii=False), encoding="utf8")
            self.assertIn("NIR-2 manifest changed", protocol.verify(path))


class AdmissionTest(unittest.TestCase):
    """Задача 22: who runs on corpus E (protocol §5)."""

    def test_runner_admits_the_protocol_models_on_E(self):
        from nir2 import runner
        from nir2 import models
        admitted = {m for m in [*models.MODELS, *models.DIAGNOSTIC, *models.TRAINED]
                    if runner.admitted(m, extension.CORPUS)}
        self.assertEqual(admitted, set(extension.SETTINGS["admission"][extension.CORPUS]) | {extension.TRAINING["name"]})
        self.assertFalse(runner.admitted("xlmr_large_sberquad", extension.CORPUS))
        self.assertFalse(runner.admitted("rubert_sberquad", extension.CORPUS))
        self.assertTrue(runner.admitted("mdeberta_ctrl", "sberquad_val_eval"))
        self.assertTrue(runner.admitted("mdeberta_ctrl", "xquad_ru"))
        self.assertFalse(runner.admitted("rubert_sberquad", "sberquad_val_eval"))

    def test_run_script_accepts_the_trained_model(self):
        import subprocess
        import sys
        result = subprocess.run([sys.executable, "scripts/nir2_run.py", "--help"], capture_output=True, text=True,
                                encoding="utf8", cwd=extension.ROOT)
        self.assertIn("mdeberta_ctrl", result.stdout)

    def test_the_control_model_is_stopped_on_E_B(self):
        from scripts import nir2_extension as script
        contexts = [f"контекст номер {i}" for i in range(40)]
        b = next(c for c in contexts if extension.part_of(c) == "B")
        a = next(c for c in contexts if extension.part_of(c) == "A")
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "input.jsonl"
            path.write_text(json.dumps({"context": a}) + "\n", encoding="utf8")
            script.control_inputs_only_A(path, "sources")
            path.write_text(json.dumps({"context": a}) + "\n" + json.dumps({"context": b}) + "\n", encoding="utf8")
            with self.assertRaises(SystemExit):
                script.control_inputs_only_A(path, "sources")
            path.write_text(json.dumps({"source": {"context": b}}) + "\n", encoding="utf8")
            with self.assertRaises(SystemExit):
                script.control_inputs_only_A(path, "suite")


def _script():
    from scripts import nir2_extension as script
    return script


@unittest.skipUnless((extension.OUTPUT / "suites/counts.json").exists(), "extension suites not built")
@needs.need(needs.EXTENSION_SUITE)
class SuitesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.script = _script()
        cls.counts = json.loads(cls.script.COUNTS.read_text(encoding="utf8"))

    def test_registered_and_checked(self):
        manifest = json.loads(protocol.EXT_MANIFEST.read_text(encoding="utf8"))
        entry = [e for e in manifest["addenda"] if e.get("kind") == "suites"]
        self.assertEqual(len(entry), 1)
        self.assertEqual(entry[0]["counts_sha256"], digest(self.script.COUNTS.read_bytes()))
        self.assertEqual(self.counts["checker"]["records"], self.counts["joined_export_log"])
        self.assertTrue(self.counts["checker"]["formal_checks_passed"])
        self.assertTrue(self.counts["generator"]["complete"])
        self.assertLessEqual(self.counts["layer_B"]["tests"], self.counts["layer_B"]["threshold"])
        self.assertEqual(digest((self.script.SUITE / "suite.jsonl").read_bytes()), self.counts["suite_sha256"])

    def test_E_A_is_the_part_A_of_E(self):
        with (self.script.SUITE / "suite.jsonl").open(encoding="utf8") as stream:
            part_a = {t["test_id"] for t in map(json.loads, stream) if extension.part_of(t["source"]["context"]) == "A"}
        with (self.script.SUBSET / "suite.jsonl").open(encoding="utf8") as stream:
            subset = [json.loads(line) for line in stream]
        self.assertEqual({t["test_id"] for t in subset}, part_a)
        self.assertTrue(all(t["corpus"] == extension.CORPUS for t in subset))
        sources = extension.file_rows((self.script.SUBSET / "sources.jsonl").relative_to(extension.ROOT))
        e = extension.file_rows(extension.FILES["E"])
        self.assertEqual(len(sources), sum(extension.part_of(r["context"]) == "A" for r in e))
        trained = {r["context"] for r in extension.file_rows(extension.FILES["ctrl_train"])}
        self.assertEqual(extension.overlap({r["context"] for r in sources}, trained), {"exact": 0, "normalized_only": 0})

    def test_plan_follows_the_protocol_and_the_addendum(self):
        manifest = json.loads(protocol.EXT_MANIFEST.read_text(encoding="utf8"))
        steps = self.script.plan(manifest)
        on_e = {model for _, corpus, model, *_ in steps if corpus == extension.CORPUS}
        self.assertEqual(on_e, set(extension.SETTINGS["admission"][extension.CORPUS]) | {"mdeberta_ctrl"})
        for label, corpus, model, name, kind, source, descriptive in steps:
            self.assertEqual(descriptive, model == "rubert_sberquad")
            if model == "mdeberta_ctrl" and corpus == extension.CORPUS:
                self.assertEqual(label, extension.CORPUS_A)
                self.assertEqual(Path(source).parent, self.script.SUBSET)
            if model == "rubert_sberquad":
                self.assertIn(corpus, ("sberquad_val_eval", "xquad_ru"))
        self.assertNotIn("xlmr_large_sberquad", {s[2] for s in steps})
        self.assertEqual(len(steps), 4 * 2 + 6 + 4)


@unittest.skipUnless((extension.OUTPUT / "runs.json").exists(), "extension runs not done")
@needs.need(needs.EXTENSION_SUITE)
class RunsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.script = _script()
        cls.document = json.loads(cls.script.RUNS.read_text(encoding="utf8"))
        cls.manifest = json.loads(protocol.EXT_MANIFEST.read_text(encoding="utf8"))

    def test_every_planned_run_is_complete_and_registered(self):
        if "gpu_budget" not in self.document:
            self.skipTest("runs in progress")
        entries = {e["key"]: e for e in self.manifest["addenda"] if e.get("kind") == "run"}
        steps = self.script.plan(self.manifest)
        self.assertEqual(set(self.document["runs"]), {f"{s[0]}/{s[2]}/{s[3]}" for s in steps})
        for key, run in self.document["runs"].items():
            path = extension.ROOT / run["path"] / "predictions.jsonl"
            self.assertEqual(digest(path.read_bytes()), run["predictions_sha256"], key)
            self.assertEqual(entries[key]["predictions_sha256"], run["predictions_sha256"], key)
            self.assertEqual(entries[key]["descriptive"], run["model"] == "rubert_sberquad")
        registered = [e for e in self.manifest["addenda"] if e.get("kind") == "runs"]
        self.assertEqual(registered[-1]["sha256"], digest(self.script.RUNS.read_bytes()))

    def test_the_control_model_saw_none_of_its_E_inputs(self):
        trained = {digest(r["context"]) for r in extension.file_rows(extension.FILES["ctrl_train"])}
        for name in ("sources", "S2"):
            path = extension.OUTPUT / f"runs/{extension.CORPUS_A}/mdeberta_ctrl/{name}/predictions.jsonl"
            if not path.exists():
                continue
            clusters = {json.loads(line)["context_cluster"] for line in path.read_text(encoding="utf8").splitlines()}
            self.assertFalse(clusters & trained, name)


if __name__ == "__main__":
    unittest.main()
