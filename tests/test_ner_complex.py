"""NER in the complex: settings, registry, demonstration data (PLAN_NER.md, Задача 13; nir4/settings.py, nir4/registry.py,
nir_ner/demo.py)."""
import copy
import json
import unittest

from nir4 import registry, settings
from tests import needs

ROOT = registry.ROOT
BASE = {"schema": "nir4_settings", "name": "x", "task": "ner", "model": "natasha", "corpus": "demo_ner", "device": "cpu"}


def problems(value):
    try:
        settings.normalize(value)
    except settings.SettingsError as error:
        return error.problems
    return []


class SettingsTest(unittest.TestCase):
    def test_an_ner_run(self):
        n = settings.normalize(BASE)
        self.assertEqual((n["task"], n["kind"], n["reader"], n["prediction_cache"]),
                         ("ner", "single_step", "ner", "outputs/nir4/cache/ner"))
        self.assertIn("task", settings.deviations(n))
        self.assertEqual(settings.normalize(n), n)  # normalizing normalized settings gives them again
        transformer = settings.normalize({**BASE, "model": "xlmr_large_wikiann", "device": "cuda"})
        self.assertEqual(transformer["device"], "cuda")

    def test_chains_and_other_fields_are_refused(self):
        for field, value in (("kind", "chains"), ("chain_mode", "R2"), ("profile", "P-base"), ("strategies", ["S0"]),
                             ("budgets", [8]), ("depth", 2), ("depth_cap", 10), ("k_int", 3),
                             ("strategy_params", {"S1": {"tries": 8}}), ("review", {"cap_per_group": 5}),
                             ("generator", {"casing": "lexicon"}), ("reader", "nir3")):
            with self.subTest(field=field):
                found = problems({**BASE, field: value})
                self.assertTrue(any(f"`{field}`" in p for p in found), found)
        # the defaults given explicitly are accepted
        self.assertEqual(problems({**BASE, "kind": "single_step", "profile": "P-strict", "strategies": ["S1"]}), [])

    def test_the_tasks_do_not_mix(self):
        self.assertTrue(problems({**BASE, "model": "mbert_squad1"}))
        self.assertTrue(problems({**BASE, "corpus": "demo"}))
        qa = {"schema": "nir4_settings", "name": "x", "model": "stub", "corpus": "demo", "device": "cpu"}
        self.assertTrue(any("модель NER" in p for p in problems({**qa, "model": "natasha"})))
        self.assertTrue(any("корпус NER" in p for p in problems({**qa, "corpus": "ner_dev"})))
        self.assertTrue(problems({**BASE, "custom_model": {"hf_id": "a/b", "revision": "0" * 40, "abstains": False}}))
        self.assertTrue(problems({**BASE, "task": "pos"}))

    def test_devices_and_admission(self):
        self.assertTrue(any("`device`" in p for p in problems({**BASE, "device": "cuda"})))
        self.assertTrue(any("не допущена" in p for p in problems({**BASE, "model": "stub_ner", "corpus": "ner_eval"})))
        self.assertEqual(problems({**BASE, "model": "stub_ner", "corpus": "ner_dev"}), [])

    def test_qa_settings_are_unchanged(self):
        qa = {"schema": "nir4_settings", "name": "demo", "model": "stub", "corpus": "demo", "device": "cpu"}
        plain = settings.normalize(qa)
        self.assertNotIn("task", plain)
        explicit = settings.normalize({**qa, "task": "qa"})
        self.assertEqual(explicit, plain)
        self.assertEqual(settings.settings_sha256(explicit), settings.settings_sha256(plain))
        self.assertNotIn("task", settings.DEFAULTS)
        self.assertEqual(settings.FIELDS["reader"]["choices"], list(registry.READERS))
        self.assertNotIn(registry.NER_READER, registry.READERS)

    def test_saved_settings_keep_their_hashes(self):
        """Every settings file of the project before the task ner: the same settings_sha256 as the code of
        thesis-final gives (the stored runs carry it)."""
        import subprocess
        files = ["nir4/data/demo_settings.json", "nir4/data/recommended_settings.json",
                 "nir4/data/custom_demo_settings.json"]
        for name in files:
            with self.subTest(file=name):
                # the file as thesis-final had it: the stored runs carry its hash; recommended_settings.json changed
                # later (the guards verb_final and object_fronting, research/method.md §24.19), and the code of
                # thesis-final does not know them
                stored = subprocess.run(["git", "-C", str(ROOT), "show", f"thesis-final:{name}"],
                                        capture_output=True, text=True, encoding="utf-8")
                value = json.loads(stored.stdout if stored.returncode == 0 else (ROOT / name).read_text(encoding="utf8"))
                if "corpus_file" in value or "custom_model" in value:
                    continue  # they need prepared files of the user; SavedSettingsTest covers them
                old = subprocess.run(["git", "-C", str(ROOT), "show", "thesis-final:nir4/settings.py"],
                                     capture_output=True, text=True, encoding="utf-8").stdout
                namespace = {"__name__": "old_settings"}
                exec(compile(old, "old_settings", "exec"), namespace)
                self.assertEqual(settings.settings_sha256(settings.normalize(copy.deepcopy(value))),
                                 namespace["settings_sha256"](namespace["normalize"](copy.deepcopy(value))))

    def test_demo_settings(self):
        n = settings.load(ROOT / "nir4/data/demo_ner_settings.json")
        self.assertEqual((n["model"], n["corpus"], n["device"], n["task"]), ("natasha", "demo_ner", "cpu", "ner"))


class RegistryTest(unittest.TestCase):
    def test_ner_models_and_corpora_apart_from_qa(self):
        self.assertEqual(registry.ner_model_names(),
                         ["natasha", "wikineural_mbert", "xlmr_large_wikiann", "rubert_collection3", "stub_ner"])
        self.assertFalse(set(registry.ner_model_names()) & set(registry.model_names()))
        self.assertFalse(set(registry.NER_CORPORA) & set(registry.CORPORA))
        for name in registry.ner_model_names():
            for corpus in registry.CORPORA:
                self.assertFalse(registry.ner_admitted(name, corpus)[0])
        self.assertEqual([c for c in registry.NER_CORPORA if registry.ner_admitted("stub_ner", c)[0]],
                         ["demo_ner", "ner_dev"])
        self.assertTrue(all(registry.ner_admitted("natasha", c)[0] for c in registry.NER_CORPORA))
        self.assertEqual(registry.ner_devices("natasha"), ("cpu",))
        self.assertEqual(registry.ner_devices("rubert_collection3"), ("cuda", "cpu"))

    def test_corpora_are_pinned(self):
        manifest = json.loads((ROOT / "outputs/ner/data/manifest.json").read_text(encoding="utf8"))
        self.assertEqual(registry.NER_CORPORA["ner_dev"]["sha256"], manifest["files"]["dev"]["sha256"])
        self.assertEqual(registry.NER_CORPORA["ner_eval"]["sha256"], manifest["files"]["eval"]["sha256"])
        self.assertEqual(len(registry.ner_rows("demo_ner")), 3)
        self.assertEqual(len(registry.ner_rows("ner_dev")), 615)

    def test_stub_ner(self):
        stub = registry.ner_model("stub_ner")
        text = "Вчера Путин встретился с Виталием Мутко. Медведев молчит. «Газпром» тоже."
        found = [text[s:e] for _, s, e in stub.predict(text)]
        self.assertEqual(found, ["Виталием Мутко"])  # runs at the start of a sentence are lost on purpose
        self.assertEqual(stub.predict(text), stub.predict(text))
        self.assertEqual(registry.ner_identity("stub_ner")["files_sha256"], "none")
        self.assertIn("not a measurement", registry.NER_STUB_SETTINGS["purpose"])


class DemoTest(unittest.TestCase):
    def test_the_demonstration_windows_are_chosen_again(self):
        needs.require("outputs/ner/dev/runs/natasha/records.jsonl")
        from nir_ner import demo, runner
        records = runner.load_records(ROOT / "outputs/ner/dev/runs/natasha/records.jsonl")
        chosen = demo.select(records)
        rows = [json.loads(line) for line in (ROOT / demo.FILE).read_text(encoding="utf8").splitlines()]
        self.assertEqual(sorted(r["id"] for r in rows), sorted(chosen))
        self.assertTrue(set(chosen) <= set(demo.qualifying(records)))
        dev = {json.loads(line)["id"]: line for line in (ROOT / "outputs/ner/data/dev.jsonl").read_text(
            encoding="utf8").splitlines()}
        for line in (ROOT / demo.FILE).read_text(encoding="utf8").splitlines():
            self.assertEqual(line, dev[json.loads(line)["id"]])  # the windows of dev as they are


if __name__ == "__main__":
    unittest.main()
