"""Protocol of the check of the complex (PLAN_NIR4.md, Задача 22; research/nir4_protocol.md, scripts/nir4_protocol.py):
the freeze and its verification, the settings files of the runs, the choice and the check of the new model, its place
in the registry, the numbers of NIR-3 at the settings of the protocol and the numbers the protocol text quotes."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from nir2 import models
from nir4 import registry, settings
from scripts import nir4_protocol as protocol
from scripts.audit_sberquad import canonical, digest
from tests import needs

ROOT = protocol.ROOT
MODEL = protocol.MODEL


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def weights():
    try:
        return not registry.new_files_changed(MODEL)
    except registry.RegistryError:
        return False


def decimal(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")


class ManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = load(protocol.MANIFEST)

    @needs.udpipe
    def test_frozen_and_intact(self):
        self.assertEqual(self.document["schema"], "nir4_manifest")
        self.assertEqual(digest(canonical(self.document["frozen"])), self.document["frozen_sha256"])
        self.assertEqual(protocol.verify(), [])

    def test_what_is_frozen(self):
        frozen = self.document["frozen"]
        for path in ("nir4/pipeline.py", "nir4/registry.py", "nir4/settings.py", "nir4/review.py", "nir4/jobs.py",
                     "nir4/detectors/coordination.py", "nir4/web/app.py", "nir4/web/static/htmx.min.js",
                     "nir4/web/static/review-keys.js", "scripts/nir4.py", "scripts/nir4_protocol.py",
                     "nir1/families.py", "nir2/runner.py", "nir3/search.py", "scripts/audit_sberquad.py"):
            self.assertIn(path, frozen["code_sha256"], path)
        self.assertTrue(any(p.startswith("nir4/web/templates/") for p in frozen["code_sha256"]))
        self.assertEqual(sorted(frozen["data_sha256"]), sorted(protocol.DATA))
        self.assertEqual(sorted(frozen["basis_sha256"]), sorted(protocol.BASIS))
        self.assertEqual(frozen["protocol_sha256"], digest(protocol.PROTOCOL.read_bytes()))
        self.assertEqual(frozen["model"]["hf_id"], registry.NEW[MODEL]["hf_id"])
        self.assertEqual(frozen["model"]["revision"], registry.NEW[MODEL]["revision"])
        self.assertEqual(frozen["environment"]["requirements_web_sha256"],
                         digest((ROOT / "requirements-web.txt").read_bytes()))
        self.assertEqual(sorted(frozen["manifests"]), sorted(protocol.EARLIER_MANIFESTS))
        self.assertEqual(frozen["settings"]["protocol"]["review"]["new_labels_limit"], 300)

    @needs.udpipe
    def test_changes_are_found_and_revisions_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.json"
            edited = copy.deepcopy(self.document)
            edited["frozen"]["data_sha256"]["data/xquad_ru.jsonl"] = "0" * 64
            path.write_text(json.dumps(edited, ensure_ascii=False), encoding="utf-8")
            self.assertEqual(protocol.verify(path), ["frozen part edited after freezing",
                                                     "data changed: data/xquad_ru.jsonl"])
            changed = copy.deepcopy(self.document)
            changed["frozen"]["code_sha256"]["nir4/jobs.py"] = "0" * 64
            del changed["frozen"]["code_sha256"]["nir4/reveals.py"]
            changed["frozen_sha256"] = digest(canonical(changed["frozen"]))
            path.write_text(json.dumps(changed, ensure_ascii=False), encoding="utf-8")
            self.assertEqual(protocol.verify(path), ["code changed: nir4/jobs.py", "code changed: nir4/reveals.py"])
            entry = protocol.revise("nir4/jobs.py", "тест", "документированная правка", manifest=path)
            self.assertEqual((entry["kind"], entry["frozen_sha256"]), ("code_revision", "0" * 64))
            protocol.revise("nir4/reveals.py", "тест", "новый файл после заморозки", manifest=path)
            self.assertEqual(protocol.verify(path), [])
            settled = load(path)
            settled["frozen"]["settings"]["protocol"]["review"]["new_labels_limit"] = 600
            settled["frozen_sha256"] = digest(canonical(settled["frozen"]))
            path.write_text(json.dumps(settled, ensure_ascii=False), encoding="utf-8")
            self.assertEqual(protocol.verify(path), ["settings changed"])

    def test_earlier_manifests_on_the_project(self):
        self.assertEqual(protocol.earlier_manifests_problems(self.document), [])

    def test_the_basis_is_not_rewritten_after_the_freeze(self):
        for step in (protocol.baseline, protocol.write_settings, protocol.forecast, protocol.choice):
            with self.assertRaisesRegex(SystemExit, "is frozen"):
                step()
        with self.assertRaisesRegex(SystemExit, "is frozen"):
            protocol.model_check(download=False)


class EarlierManifestsTest(unittest.TestCase):
    """PLAN_REVIEW_FIXES.md, Задача 1: after the freeze of semester 4 the manifests of NIR-2, of its extension and of
    NIR-3 may grow only by code revisions of shared code registered for semester 4 too; the manifests of NIR-1 not at
    all. On copies of the seven manifests in a temporary root."""
    NIR4 = "research/nir4_manifest.json"
    NIR3 = "research/nir3_manifest.json"
    NIR2 = "research/nir2_manifest.json"
    EXTENSION = "research/nir2_extension_manifest.json"
    NIR1 = "research/main_experiment_manifest.json"

    def setUp(self):
        from scripts import review_fixes
        self.review_fixes = review_fixes
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        for path in protocol.EARLIER_MANIFESTS + [self.NIR4]:
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / path).read_bytes())

    def tearDown(self):
        self.folder.cleanup()

    def problems(self):
        return protocol.earlier_manifests_problems(load(self.root / self.NIR4), root=self.root)

    def edit(self, manifest, change):
        path = self.root / manifest
        document = load(path)
        change(document)
        path.write_text(protocol.dump(document), encoding="utf-8", newline="\n")

    def append(self, manifest, entry):
        self.edit(manifest, lambda document: document["addenda"].append(entry))

    def revision(self, path, recorded=None, revised=None, manifest=None):
        frozen = load(self.root / (manifest or self.NIR3))["frozen"]["code_sha256"].get(path)
        return {"kind": "code_revision", "task": "тест", "recorded_at_utc": recorded or protocol.now(), "path": path,
                "frozen_sha256": frozen, "revised_sha256": revised or digest((ROOT / path).read_bytes()),
                "reason": "тест"}

    def test_a_tail_of_registered_revisions_is_accepted(self):
        self.assertEqual(self.problems(), [])
        written = self.review_fixes.revise("nir2/runner.py", "тест", "общий код", root=self.root)
        self.assertEqual(sorted(written["manifests"]), sorted([self.NIR4, self.NIR2, self.EXTENSION, self.NIR3]))
        written = self.review_fixes.revise("nir3/chain.py", "тест", "код НИР-3", root=self.root)
        self.assertEqual(sorted(written["manifests"]), sorted([self.NIR4, self.NIR3]))
        self.review_fixes.revise("nir3/chain.py", "тест", "вторая ревизия", root=self.root)
        self.assertEqual(self.problems(), [])
        self.assertEqual([e["path"] for e in load(self.root / self.NIR3)["addenda"][-3:]],
                         ["nir2/runner.py", "nir3/chain.py", "nir3/chain.py"])

    def test_another_kind_in_the_tail_is_refused(self):
        self.review_fixes.revise("nir3/chain.py", "тест", "код НИР-3", root=self.root)
        self.append(self.NIR3, {"kind": "run", "key": "x", "task": "тест", "recorded_at_utc": protocol.now()})
        self.assertEqual(self.problems(), [f"manifest changed: {self.NIR3}"])
        self.edit(self.NIR3, lambda d: d["addenda"].insert(-2, {"kind": "run", "key": "y", "task": "тест",
                                                                 "recorded_at_utc": protocol.now()}))
        self.edit(self.NIR3, lambda d: d["addenda"].pop(-1))
        self.assertEqual(self.problems(), [f"manifest changed: {self.NIR3}: more than code revisions after the "
                                           "freeze of semester 4"])

    def test_an_unregistered_revision_is_refused(self):
        self.append(self.NIR3, self.revision("nir3/chain.py", revised="3" * 64))  # a hash no entry registers
        self.assertEqual(self.problems(), [f"manifest changed: {self.NIR3}: revision of nir3/chain.py not registered "
                                           "for semester 4"])
        self.append(self.NIR4, self.revision("nir3/chain.py", revised="1" * 64))
        self.assertEqual(len(self.problems()), 1)

    def test_a_revision_from_another_hash_or_of_other_code_is_refused(self):
        self.append(self.NIR4, self.revision("nir3/chain.py", revised="1" * 64))
        entry = self.revision("nir3/chain.py", revised="1" * 64)
        entry["frozen_sha256"] = "2" * 64
        self.append(self.NIR3, entry)
        self.assertEqual(self.problems(), [f"manifest changed: {self.NIR3}: revision of nir3/chain.py not from its "
                                           "frozen hash"])
        self.edit(self.NIR3, lambda d: d["addenda"].pop(-1))
        self.append(self.NIR3, self.revision("tests/test_nir3_chain.py"))
        self.append(self.NIR4, self.revision("tests/test_nir3_chain.py"))
        self.assertEqual(self.problems(), [f"manifest changed: {self.NIR3}: revision of tests/test_nir3_chain.py, not "
                                           "code of semester 4"])

    def test_an_edited_entry_or_frozen_part_or_a_backdated_revision_is_refused(self):
        self.review_fixes.revise("nir2/runner.py", "тест", "общий код", root=self.root)
        self.edit(self.NIR2, lambda d: d["addenda"][0].update(reason=d["addenda"][0].get("reason", "") + "!"))
        self.edit(self.EXTENSION, lambda d: d["frozen"]["code_sha256"].update({"nir2/runner.py": "0" * 64}))
        before_the_freeze = self.revision("nir2/runner.py", recorded="2026-10-07T09:00:00+00:00")
        self.append(self.NIR3, before_the_freeze)
        tail = ": more than code revisions after the freeze of semester 4"
        self.assertEqual(self.problems(), [f"manifest changed: {self.NIR2}{tail}",
                                           f"manifest changed: {self.EXTENSION}{tail}",
                                           f"manifest changed: {self.NIR3}"])  # the backdated entry ends no tail

    def test_the_manifests_of_nir1_do_not_change(self):
        self.append(self.NIR4, self.revision("nir2/runner.py", manifest=self.NIR2))
        self.append(self.NIR1, {**self.revision("nir2/runner.py", manifest=self.NIR2), "frozen_sha256": None})
        path = self.root / "research/admissibility_manifest.json"
        path.write_bytes(path.read_bytes() + b"\n")
        self.assertEqual(self.problems(), ["manifest changed: research/admissibility_manifest.json",
                                           f"manifest changed: {self.NIR1}"])
        path.unlink()
        self.assertIn("manifest changed: research/admissibility_manifest.json", self.problems())


class DefinitionsTest(unittest.TestCase):
    """PLAN_REVIEW_FIXES.md, Задача 14 (REVIEW.md, finding 8): the definitions under the hash of the last entry
    «definitions»; a change is found by verify."""

    @needs.udpipe
    def test_definitions_under_their_hash(self):
        document = load(protocol.MANIFEST)
        entries = [e for e in document["addenda"] if e.get("kind") == protocol.DEFINITIONS_KIND]
        self.assertTrue(entries, "the definitions are recorded")
        self.assertEqual(sorted(entries[-1]["definitions_sha256"]), sorted(protocol.DEFINITIONS))
        self.assertEqual(protocol.definitions_problems(document), [])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.json"
            changed = copy.deepcopy(document)
            last = [e for e in changed["addenda"] if e.get("kind") == protocol.DEFINITIONS_KIND][-1]
            last["definitions_sha256"]["research/method.md"] = "0" * 64
            path.write_text(json.dumps(changed, ensure_ascii=False), encoding="utf-8")
            self.assertEqual(protocol.verify(path), ["definitions changed: research/method.md"])
            # a later entry with the current hashes accepts the files again
            changed["addenda"].append({**last, "key": "method_md-x", "definitions_sha256": {
                p: digest((ROOT / p).read_bytes()) for p in protocol.DEFINITIONS}})
            path.write_text(json.dumps(changed, ensure_ascii=False), encoding="utf-8")
            self.assertEqual(protocol.verify(path), [])
            without = {**document, "addenda": [e for e in document["addenda"]
                                               if e.get("kind") != protocol.DEFINITIONS_KIND]}
            self.assertEqual(protocol.definitions_problems(without), [])  # before the first record nothing is pinned

    def test_record_definitions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.json"
            path.write_bytes(protocol.MANIFEST.read_bytes())
            before = len([e for e in load(path)["addenda"] if e.get("kind") == protocol.DEFINITIONS_KIND])
            added = protocol.record_definitions("тест", "тест", manifest=path)
            self.assertEqual(added[0]["key"], f"method_md-{before + 1}" if before else "method_md")
            self.assertEqual(added[0]["definitions_sha256"],
                             {p: digest((ROOT / p).read_bytes()) for p in protocol.DEFINITIONS})


class SettingsTest(unittest.TestCase):
    def test_runs_and_twins(self):
        index = load(protocol.SETTINGS_DIR / "index.json")
        self.assertEqual(set(index), set(protocol.RUNS) | {protocol.twin(n) for n in protocol.RUNS})
        self.assertEqual(list(protocol.RUNS), ["eval-sberquad-pstrict", "eval-sberquad-pbase", "eval-xquad-pstrict",
                                               "eval-xquad-pbase"])
        for name, (corpus, profile) in protocol.RUNS.items():
            ui = settings.load(ROOT / index[name]["file"])
            cli = settings.load(ROOT / index[protocol.twin(name)]["file"])
            self.assertEqual(settings.settings_sha256(ui), index[name]["settings_sha256"])
            self.assertEqual(settings.settings_sha256(cli), settings.settings_sha256(ui))
            self.assertEqual((ui["model"], ui["corpus"], ui["profile"]), (MODEL, corpus, profile))
            self.assertEqual(ui["output"], f"outputs/nir4/eval/runs/{name}")
            self.assertEqual(cli["output"], f"outputs/nir4/eval/cli/{protocol.twin(name)}")
            expected = {"output", "review"} | ({"profile"} if profile != settings.DEFAULTS["profile"] else set())
            self.assertEqual(set(settings.deviations(ui)), expected)
            self.assertEqual(ui["review"], {**settings.DEFAULTS["review"], "new_labels_limit": protocol.PER_RUN})
            self.assertEqual((ui["kind"], ui["chain_mode"], ui["strategies"], ui["budgets"], ui["depth"]),
                             ("chains", "R1", ["S1"], [16], 4))
        self.assertEqual(protocol.PER_RUN * len(protocol.RUNS), protocol.LABELS_LIMIT)
        self.assertEqual(settings.DEFAULTS["profile"], "P-strict")

    def test_frozen_settings_files(self):
        frozen = load(protocol.MANIFEST)["frozen"]["settings"]["runs"]
        self.assertEqual(frozen, protocol.settings_files())


class ModelTest(unittest.TestCase):
    def test_choice(self):
        document = load(protocol.CHOICE)
        rows = document["candidates"]
        self.assertEqual(len(rows), len(protocol.CANDIDATES))
        for row in rows:
            self.assertTrue(set(row["failed"]) <= set(protocol.CONDITIONS), row["model"])
            self.assertEqual("no_license" in row["failed"], row["hub"]["license"] is None, row["model"])
            self.assertEqual("not_safetensors" in row["failed"], not row["hub"]["safetensors"], row["model"])
            self.assertEqual(row["admissible"], not row["failed"])
        admissible = [r for r in rows if r["admissible"]]
        chosen = max(admissible, key=lambda r: r["hub"]["downloads"])
        self.assertEqual(document["chosen"]["model"], chosen["model"])
        self.assertEqual((chosen["model"], chosen["hub"]["sha"]),
                         (registry.NEW[MODEL]["hf_id"], registry.NEW[MODEL]["revision"]))
        self.assertTrue(all(r["failed"] for r in rows if r["hub"]["downloads"] > chosen["hub"]["downloads"]))
        used = {r["model"] for r in rows if "used" in r["failed"]}
        self.assertTrue({spec["hf_id"] for spec in [*models.MODELS.values(), *models.DIAGNOSTIC.values()]} <= used)
        self.assertFalse(document["fallback"]["used"])

    def test_registry(self):
        self.assertEqual(registry.origin(MODEL), "nir4")
        self.assertNotIn(MODEL, models.MODELS)  # nir2/models.py is not changed and not extended
        self.assertTrue(registry.needs_gpu(MODEL))
        self.assertEqual([c for c in registry.CORPORA if registry.admitted(MODEL, c)[0]],
                         ["demo", "sberquad_val_dev", "sberquad_val_eval", "xquad_ru"])
        self.assertEqual(registry.excluded_contexts(MODEL, "sberquad_val_eval"), set())
        record, spec = registry.record(MODEL), registry.NEW[MODEL]
        self.assertEqual({k: record[k] for k in spec if k != "files"}, {k: v for k, v in spec.items() if k != "files"})
        self.assertEqual(sorted(record["files"]), sorted(spec["files"]))
        self.assertEqual((record["settings_sha256"], record["registry"]), (models.settings_sha256(), "nir4"))
        self.assertEqual(registry.record_path(MODEL), ROOT / "outputs/nir4/models" / MODEL / "model.json")
        self.assertEqual(registry.runner_identity(MODEL, "nir3")["revision"], spec["revision"])
        self.assertEqual(registry.oracle_identity(MODEL)["model"], MODEL)
        with self.assertRaisesRegex(settings.SettingsError, "sberquad_train_free"):
            settings.normalize({"schema": "nir4_settings", "name": "e-a", "model": MODEL,
                                "corpus": "sberquad_train_free"})
        with self.assertRaisesRegex(registry.RegistryError, "новая модель"):
            registry.download("mbert_squad1")

    def test_check(self):
        check = load(protocol.CHECK)
        self.assertEqual(check["record_sha256"], digest(registry.record_path(MODEL).read_bytes()))
        self.assertEqual(sorted(check["files_equal_hub"]), sorted(registry.NEW[MODEL]["files"]))
        self.assertTrue(all(v["equal"] for v in check["files_equal_hub"].values()))
        self.assertEqual((check["tokenizer"]["pairs"], check["tokenizer"]["pairs_differing"]), (773, 0))
        self.assertTrue(check["tokenizer"]["same_sentencepiece_file"])
        self.assertTrue(all(s["found"] and s["offsets_consistent"] and s["nir2_adapter_same_span"]
                            for s in check["synthetic"]))
        self.assertTrue(check["fits_beside_other_load"])
        self.assertEqual(check["dev"]["questions"], 773)

    @unittest.skipUnless(cuda() and weights(), "CUDA or the files of the new model not available")
    def test_reader_on_the_gpu(self):
        reader = registry.make_reader(MODEL, "nir3", "cuda")
        pairs = [(protocol.SYNTHETIC, q) for q, _ in protocol.SYNTHETIC_QUESTIONS]
        answers = reader.predict(pairs)
        for (_, part), answer in zip(protocol.SYNTHETIC_QUESTIONS, answers):
            self.assertIn(part, answer["text"])
            self.assertEqual(protocol.SYNTHETIC[answer["start"]:answer["end"]], answer["text"])
        golds = [[("1799", protocol.SYNTHETIC.index("1799"))], [("лицей", protocol.SYNTHETIC.index("лицей"))]]
        with_signal = reader.predict_with_signal(pairs, golds)
        self.assertEqual([a for a, _ in with_signal], answers)
        self.assertTrue(all(s is not None and "margin" in s for _, s in with_signal))
        old = models.Reader.predict(reader, pairs)
        self.assertEqual([(a["start"], a["end"]) for a in old], [(a["start"], a["end"]) for a in answers])


class BasisTest(unittest.TestCase):
    def test_baseline(self):
        baseline = load(protocol.BASELINE)
        for path, value in baseline["sources"].items():
            self.assertEqual(digest((ROOT / path).read_bytes()), value, path)
        summary = load(ROOT / "outputs/nir3/eval/review/summary.json")
        for profile in protocol.PROFILES:
            self.assertEqual(baseline["nir3_published"]["per_100_questions"][profile],
                             summary["false_alarms_per_100_questions"][profile])
        total = baseline["two_corpora"]["questions"]
        self.assertEqual(total, 4329)
        for profile, by_model in baseline["two_corpora"]["by_profile"].items():
            for model, facts in by_model.items():
                parts = [baseline["by_model"][c][profile][model] for c in protocol.CORPORA]
                self.assertEqual(facts["states"], sum(p["states"] for p in parts))
                lower = sum(p["weighted"]["lower"] for p in parts)
                self.assertAlmostEqual(facts["per_100_questions"]["lower"], round(100 * lower / total, 3), places=2)

    def test_numbers_of_the_protocol_text(self):
        text = protocol.PROTOCOL.read_text(encoding="utf-8")
        index = load(protocol.SETTINGS_DIR / "index.json")
        for name in protocol.RUNS:
            self.assertIn(f"`{name}`", text)
            self.assertIn(f"`{protocol.twin(name)}`", text)
            self.assertIn(index[name]["settings_sha256"][:12], text)
        self.assertIn(registry.NEW[MODEL]["revision"], text)
        self.assertIn(registry.NEW[MODEL]["hf_id"], text)
        choice = load(protocol.CHOICE)
        self.assertIn(f"Рассмотрено {len(choice['candidates'])} кандидата", text)
        self.assertIn(f"Не допущены {len(choice['candidates']) - len(choice['admissible'])}", text)
        check = load(protocol.CHECK)
        self.assertIn(f"пик видеопамяти — {check['dev']['peak_vram_mib']} МиБ", text)
        self.assertIn(f"F1 {decimal(check['dev']['f1'], 3)}", text)
        forecast = load(protocol.FORECAST)
        self.assertFalse(forecast["reduction_needed"])
        self.assertIn(f"**{decimal(forecast['total_hours'], 2)} ч**", text)
        two = load(protocol.BASELINE)["two_corpora"]["by_profile"]
        for profile in protocol.PROFILES:
            values = [m["per_100_questions"]["lower"] for m in two[profile].values()]
            self.assertIn(f"{profile} — {decimal(min(values), 3)}–{decimal(max(values), 3)}", text)
        self.assertIn("не больше **75** элементов", text)
        self.assertIn("**Предел новых меток — 300**", text)
        self.assertIn("6 ч", text)


class RunsTest(unittest.TestCase):
    """Задача 23: the twins and the registration of the runs."""

    @needs.udpipe
    def test_twins_on_the_demonstration_corpus(self):
        same_root, other_root = protocol.demo_twins()
        self.assertEqual(same_root, {"generate": [], "test": ["test/suite.json", "test/suite.jsonl"], "search": [],
                                     "minimize": [], "packet": []})
        self.assertEqual(other_root, {stage: [] for stage in protocol.COMPARED})

    def test_the_addenda_of_the_runs(self):
        addenda = load(protocol.MANIFEST)["addenda"]
        kinds = [e["kind"] for e in addenda]
        if "run" not in kinds:
            self.skipTest("no run of the protocol is registered yet")
        first_run = kinds.index("run")
        self.assertLess(kinds.index("forecast"), first_run)
        self.assertLess(kinds.index("protocol_deviation"), first_run)
        frozen = load(protocol.MANIFEST)["frozen"]["settings"]["runs"]
        for entry in (e for e in addenda if e["kind"] == "run"):
            self.assertEqual(entry["settings_sha256"], frozen[entry["key"]]["settings_sha256"])
            self.assertEqual((entry["verify"], entry["reveals"]), ("intact", 0))
            self.assertTrue(all(f["status"] == "complete" for f in entry["stages"].values()))
            self.assertTrue(any(j["kind"] == "pipeline" and j["state"] == "complete" for j in entry["jobs"]))
        if "equivalence" in kinds:
            document = load(protocol.EQUIVALENCE)
            self.assertEqual(sorted(document["pairs"]), sorted(protocol.RUNS))
            self.assertEqual(document["verdict"] == "confirmed", all(p["equal"] for p in document["pairs"].values()))


class ReadingRulesTest(unittest.TestCase):
    """Задача 24: the rules of §8 on synthetic observations (one model: an observation is a distinct state)."""

    @staticmethod
    def observations(profile, labels, corpus="sberquad_val_eval", offset=0, weight=1.0):
        return [{"run": profile, "corpus": corpus, "profile": profile, "state_id": f"{corpus}-{offset + i}",
                 "context": f"{corpus}-c{(offset + i) % 40}", "label": label, "weight": weight}
                for i, label in enumerate(labels)]

    def test_verdict_of_p1(self):
        sound, bad = "sound", "defective_move"
        base = self.observations("P-base", [bad] * 30 + [sound] * 30)
        strict = self.observations("P-strict", [sound] * 60, offset=100)
        result = protocol.compare(base, strict)
        self.assertEqual(result["observations"], [60, 60])
        self.assertEqual(result["false_alarm_states"], 30)
        self.assertEqual(result["lower"]["difference"]["value"], -0.5)
        self.assertEqual(protocol.verdict_p1(result), "confirmed")
        self.assertEqual(protocol.verdict_p1(protocol.compare(strict, base)), "refuted")
        same = protocol.compare(self.observations("P-base", [bad, sound] * 30),
                                self.observations("P-strict", [bad, sound] * 30, offset=200))
        self.assertEqual(protocol.verdict_p1(same), "not_confirmed")
        few = protocol.compare(self.observations("P-base", [bad] * 4 + [sound] * 40),
                               self.observations("P-strict", [sound] * 44, offset=300))
        self.assertEqual(protocol.verdict_p1(few), "insufficient_data_few_events")
        small = protocol.compare(self.observations("P-base", [bad] * 10 + [sound] * 9),
                                 self.observations("P-strict", [sound] * 40, offset=400))
        self.assertEqual(protocol.verdict_p1(small), "insufficient_data")

    def test_false_alarms_per_100_questions(self):
        observations = self.observations("P-base", ["defective_move", "source_defect", "ambiguous", "sound"],
                                         weight=2.0)
        self.assertEqual(protocol.per_100(observations, 400), {"lower": 1.0, "upper": 1.5, "states": 4})
        self.assertEqual(protocol.agreement_of([("sound", "sound"), ("sound", "defective_move")])["agreement"], 0.5)
        self.assertEqual(protocol.agreement_of([]), {"common": 0})


@unittest.skipUnless(protocol.READING.exists(), "the reading of Задача 24 is not written")
class ReadingTest(unittest.TestCase):
    """Задача 24: the registered reading is the reading of the labels in the packets (keys opened, labels of the
    assistant), and П1 and П3 recomputed from them give the same numbers."""

    @classmethod
    def setUpClass(cls):
        cls.reading = load(protocol.READING)
        cls.addenda = load(protocol.MANIFEST)["addenda"]

    def test_registered_reading(self):
        entries = [e for e in self.addenda if e["kind"] == "reading"]
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["reading_sha256"], digest(protocol.READING.read_bytes()))
        self.assertEqual(entries[0]["p1"], self.reading["p1"]["verdict"])
        self.assertEqual(self.reading["independent"], False)
        keys, stack = set(), [self.reading]
        while stack:
            value = stack.pop()
            if isinstance(value, dict):
                keys |= set(value)
                stack.extend(value.values())
            elif isinstance(value, list):
                stack.extend(value)
        self.assertFalse(keys & {"text", "context", "question", "answers", "sentence"})
        deviations = {e["key"] for e in self.addenda if e["kind"] == "protocol_deviation"}
        self.assertLessEqual(set(self.reading["deviations"]), deviations)
        self.assertIn("duplicates_labelled_with_reference", deviations)

    def test_labels_of_the_packets(self):
        for name in protocol.RUNS:
            directory = ROOT / protocol.run_output(name) / "packet"
            labels = (directory / "labels.jsonl").read_bytes()
            self.assertEqual(self.reading["labels_sha256"][name], digest(labels))
            opened = load(directory / "key_opened.json")
            rows = [json.loads(line) for line in labels.decode("utf8").splitlines() if line.strip()]
            items = (directory / "packet.jsonl").read_text(encoding="utf8").splitlines()
            self.assertEqual(len(rows), len([line for line in items if line.strip()]))
            self.assertEqual(opened["labels"], len(rows))
            self.assertEqual({(r["reviewer"], r["independent"]) for r in rows}, {("assistant", False)})
            self.assertEqual(sum(self.reading["labels_by_run"][name].values()), len(rows))
        self.assertTrue(all(not v["revealed_before_label"] for v in self.reading["reveals"].values()))

    def test_p1_and_p3_recomputed(self):
        observations = [o for name in protocol.RUNS for o in protocol.observations_of(name)]
        self.assertEqual(len(observations), self.reading["observations"])
        by_profile = {p: [o for o in observations if o["profile"] == p] for p in protocol.PROFILES}
        p1 = protocol.compare(by_profile["P-base"], by_profile["P-strict"])
        self.assertEqual(protocol.verdict_p1(p1), self.reading["p1"]["verdict"])
        self.assertEqual(p1["lower"], self.reading["p1"]["lower"])
        self.assertEqual(p1["observations"], self.reading["p1"]["observations"])
        questions = self.reading["p3"]["questions"]
        for profile in protocol.PROFILES:
            self.assertEqual(protocol.per_100(by_profile[profile], questions),
                             self.reading["p3"]["by_profile"][profile]["both"])


if __name__ == "__main__":
    unittest.main()
