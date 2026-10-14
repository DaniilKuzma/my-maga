"""A generative model in the complex (PLAN_NIR4_FINISH.md, Задача 2; nir4/llm_reader.py, nir4/registry.py, nir4/settings.py,
nir4/pipeline.py, nir4/web/runs.py).

Without the GPU: a fake generator in place of nir4/llm.py::Generator answers like the stub (the first reference of the
question, a refusal or a word outside the text on a quarter of the changed contexts). The reader llm keeps the key of the
cache of nir4/llm.py, writes new raw answers to the cache of the run, reads the shared cache and never writes it, and
makes the generator once, after the check of the card, only for a missing answer; the pipeline test → search (S0–S2) →
minimize → report goes through with it and again from the cache without the generator; S3 and S4, the CPU and another
reader are refused; the record of the test stage holds the type of research/llm_protocol.md §4 (outside_text); a
generative model of the user is downloaded at its commit with the SHA-256 of its files and marked «вне протокола»; the
form takes the LLM and a generative model of the user and gives back the same settings. Rule 7 of the plan (the saved
settings files keep their normalized settings) — tests/test_nir4_guards.py::SavedSettingsTest.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from nir4 import llm, llm_reader, pipeline, registry, settings
from scripts import nir4 as cli
from scripts.audit_sberquad import digest
from tests import needs

ROOT = registry.ROOT
DEMO = json.loads((ROOT / "nir4/data/demo_settings.json").read_text(encoding="utf-8"))
LLM_DEMO = {"schema": "nir4_settings", "name": "llm-demo", "model": registry.LLM, "corpus": "demo",
            "strategies": ["S0", "S1", "S2"], "budgets": [8, 16]}
SPEC = {"kind": "generative", "hf_id": "someone/chat-model", "revision": "0123456789abcdef0123456789abcdef01234567",
        "quantization": "nf4"}


class FakeGenerator:
    """nir4/llm.py::Generator without weights: the raw answer is the first reference of the question found in the
    context (with a final dot, which the postprocessing drops); on a quarter of the changed contexts (the rule of the
    stub) a refusal or a word that is not in the text."""
    made = 0
    rows = ()

    def __init__(self, facts, device="cuda"):
        FakeGenerator.made += 1
        self.sources = {r["context"] for r in self.rows}
        self.golds = {}
        for row in self.rows:
            self.golds.setdefault(row["question"], []).extend(row["answers"]["text"])
        self.calls = 0

    def generate(self, context, question):
        self.calls += 1
        found = next((t for t in self.golds.get(question, []) if t and t in context), None)
        if found is None or (registry.StubReader.wrong(context) and context not in self.sources):
            raw = "нет ответа" if int(digest(context)[0], 16) < 8 else "Зюзякино"
        else:
            raw = found + "."
        return {"raw": raw, "new_tokens": 3, "prompt_tokens": 100, "stopped": "eos"}

    def device_info(self):
        return {"device": "fake"}


class Refused:
    def __init__(self, *args, **kwargs):
        raise AssertionError("the model must not be loaded: every answer is in a cache")


class Sandbox(unittest.TestCase):
    """The shared cache of raw answers and the directories of generative models of the user in a temporary directory."""

    def setUp(self):
        (ROOT / ".cache").mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / ".cache")
        self.dir = Path(self.temp.name)
        FakeGenerator.made, FakeGenerator.rows = 0, registry.rows_of("demo")
        patches = [mock.patch.object(llm, "CACHE", self.dir / "shared"), mock.patch.object(llm, "WEIGHTS", self.dir / "w"),
                   mock.patch.object(registry, "CUSTOM_CACHE", self.dir / "models"),
                   mock.patch.object(pipeline, "require_gpu", self.require_gpu),
                   mock.patch.object(pipeline, "gpu_state", lambda environ=None: None)]
        self.checks = []
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(pipeline.release_reader)

    def tearDown(self):
        self.temp.cleanup()

    def require_gpu(self, s, minimum=0):
        self.checks.append(minimum)
        return {"checked": minimum}


class RegistryAndSettingsTest(unittest.TestCase):
    def test_the_llm_is_a_model_of_the_registry(self):
        facts = llm.record()
        self.assertEqual(facts["name"], registry.LLM)
        self.assertEqual(registry.LLM_RECORD, llm.RECORD)
        self.assertIn(registry.LLM, llm.CANDIDATES)
        self.assertIn(registry.LLM, registry.model_names())
        self.assertEqual((registry.origin(registry.LLM), registry.generative(registry.LLM)), ("llm", True))
        self.assertTrue(all(registry.admitted(registry.LLM, c)[0] for c in registry.CORPORA))
        self.assertEqual(registry.excluded_contexts(registry.LLM, "sberquad_val_eval"), set())
        self.assertEqual(registry.min_free_mib(registry.LLM), facts["min_free_mib_before_load"])
        self.assertFalse(registry.generative("mbert_squad1") or registry.generative(registry.STUB))

    def test_the_key_of_the_cache_is_that_of_nir4_llm(self):
        """research/llm_protocol.md §11: the settings of the raw answer, the same key as the check of the second review."""
        facts = llm.record()
        identity = registry.runner_identity(registry.LLM, "llm")
        self.assertEqual(identity["settings_sha256"], llm.settings_sha256(facts))
        self.assertEqual(registry.oracle_identity(registry.LLM)["settings_sha256"], llm.settings_sha256(facts))
        with tempfile.TemporaryDirectory() as temp:
            reader = registry.make_reader(registry.LLM, "llm", cache_dir=temp)
            self.assertEqual(reader.cache.key("к", "в"), llm.Cache(facts).key("к", "в"))
            self.assertEqual(reader.cache.directory, Path(temp) / llm_reader.RAW / llm.settings_sha256(facts)[:16])
        with self.assertRaises(registry.RegistryError):
            registry.runner_identity(registry.LLM, "nir3")
        with self.assertRaises(registry.RegistryError):
            registry.runner_identity("mbert_squad1", "llm")

    def test_settings(self):
        s = settings.normalize(LLM_DEMO)
        self.assertEqual((s["reader"], s["device"], s["prediction_cache"]), ("llm", "cuda", "outputs/nir4/cache/llm"))
        self.assertEqual(settings.normalize(s), s)
        cases = ((["S1", "S3"], "S3 недоступны для генеративной модели"), (["S4"], "S4 недоступны"))
        for strategies, message in cases:
            with self.assertRaisesRegex(settings.SettingsError, message):
                settings.normalize({**LLM_DEMO, "strategies": strategies})
        with self.assertRaisesRegex(settings.SettingsError, "только на GPU"):
            settings.normalize({**LLM_DEMO, "device": "cpu"})
        with self.assertRaisesRegex(settings.SettingsError, "читает только"):
            settings.normalize({**LLM_DEMO, "reader": "nir3"})
        with self.assertRaisesRegex(settings.SettingsError, "только для генеративной модели"):
            settings.normalize({**DEMO, "reader": "llm"})
        self.assertEqual(settings.DEFAULTS["reader"], "nir3")
        self.assertEqual(settings.normalize(DEMO)["reader"], "nir3")


class ReaderTest(Sandbox):
    def test_cache_first_and_one_generator(self):
        facts = llm.record()
        shared = llm.Cache(facts, self.dir / "shared")
        shared.add([{"key": shared.key("Текст про Москву.", "Где?"), "raw": "«Москву».", "new_tokens": 4,
                     "prompt_tokens": 50, "stopped": "eos"}])
        before = sorted(p.name for p in shared.directory.iterdir())
        checks = []
        FakeGenerator.rows = [{"context": "Иван живёт в Твери.", "question": "Где живёт Иван?",
                               "answers": {"text": ["в Твери"], "answer_start": [11]}}]
        with mock.patch.object(llm, "Generator", FakeGenerator):
            reader = llm_reader.Reader(facts, cache_dir=self.dir / "run", before_load=lambda: checks.append(1))
            answers = reader.predict([("Текст про Москву.", "Где?")])
            self.assertEqual((FakeGenerator.made, checks), (0, []))  # from the shared cache: no model
            self.assertEqual(answers, [{"text": "Москву", "start": 10, "end": 16, "score": None, "empty": False}])
            pairs = [("Иван живёт в Твери.", "Где живёт Иван?")] * 2
            answers = reader.predict(pairs)
            self.assertEqual((FakeGenerator.made, checks, reader.model_calls), (1, [1], 1))
            self.assertEqual(answers[0]["text"], "в Твери")
            again = llm_reader.Reader(facts, cache_dir=self.dir / "run", generator=Refused)
            self.assertEqual(again.predict(pairs[:1]), answers[:1])  # the cache of the run
            pair, signal = again.predict_with_signal(pairs[:1], [[("в Твери", 11)]])[0]
            self.assertEqual(signal, llm_reader.EMPTY_SIGNAL)
        self.assertEqual(sorted(p.name for p in shared.directory.iterdir()), before)  # the shared cache is not written

    def test_outside_text(self):
        base = {"divergence": "empty", "test_prediction": {"empty": False, "start": -1}}
        self.assertEqual({k: llm_reader.outside_text(base)[k] for k in ("divergence", "divergence_llm")},
                         {"divergence": "wrong_span", "divergence_llm": "outside_text"})
        empty = {**base, "test_prediction": {"empty": True, "start": -1}}
        self.assertEqual(llm_reader.outside_text(empty)["divergence_llm"], "empty")
        for kind in (None, "boundary_shift", "improved"):
            found = llm_reader.outside_text({**base, "divergence": kind})
            self.assertEqual((found["divergence"], found["divergence_llm"]), (kind, kind))


class PipelineTest(Sandbox):
    @needs.udpipe  # the profile P-strict of the demonstration parses with UDPipe (THIRD_REVIEW.md, finding 1)
    def test_test_search_minimize_with_the_reader_llm(self):
        s = settings.normalize(LLM_DEMO)
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(llm, "Generator", FakeGenerator):
            done = pipeline.run_stages(s, "report", root=temp)
            run = pipeline.Run(s, temp)
            self.assertEqual(FakeGenerator.made, 1)  # one model for the stages of the process
            self.assertTrue(all(done[k]["status"] == "complete" for k in pipeline.IMPLEMENTED))
            self.assertEqual(self.checks, [max(pipeline.MIN_FREE_VRAM_MIB, registry.min_free_mib(registry.LLM))])
            for stage in ("test", "search", "minimize"):
                self.assertIn("nir4/llm.py", done[stage]["code"])
                self.assertIn("nir4/llm_reader.py", done[stage]["code"])
            self.assertIn("outputs/nir4/review2/llm/model.json", done["test"]["inputs"])
            search_run = json.loads((run.dir / "search/search_run.json").read_text(encoding="utf-8"))
            self.assertEqual(sorted(search_run["strategies"]), ["S0", "S1", "S2"])
            records = [json.loads(l) for l in (run.dir / "test/run/predictions.jsonl").read_text(
                encoding="utf-8").splitlines()]
            raw = [json.loads(l) for l in (run.dir / "test/llm_run/predictions.jsonl").read_text(
                encoding="utf-8").splitlines()]
            self.assertEqual([llm_reader.outside_text(r) for r in raw], records)
            self.assertTrue(any(r["divergence_llm"] == "outside_text" for r in records))
            self.assertTrue(any(r["violation"] for r in records))
            self.assertEqual(done["test"]["counts"]["outside_text"],
                             sum(r["divergence_llm"] == "outside_text" for r in records))
            self.assertGreater(done["search"]["counts"]["violating_states"], 0)
            self.assertGreater(done["minimize"]["counts"]["minimizations"], 0)
            self.assertEqual(cli.verify(run), [])
            self.assertTrue(any((Path(temp) / s["prediction_cache"] / llm_reader.RAW).rglob("chunk-*.jsonl")))
            pipeline.release_reader()
            # the same settings in another directory: every answer from the caches, the model is not loaded
            again = settings.normalize({**LLM_DEMO, "name": "llm-demo-again"})
            with mock.patch.object(llm, "Generator", Refused):
                second = pipeline.run_stages(again, "report", root=temp)
            self.assertEqual(len(self.checks), 1)  # no check of the card: no model is loaded
            self.assertEqual((pipeline.Run(again, temp).dir / "test/run/predictions.jsonl").read_bytes(),
                             (run.dir / "test/run/predictions.jsonl").read_bytes())


class CustomGenerativeTest(Sandbox):
    FILES = {"config.json": json.dumps({"architectures": ["Qwen2ForCausalLM"], "eos_token_id": 2}),
             "generation_config.json": json.dumps({"eos_token_id": [7, 2]}),
             "tokenizer_config.json": json.dumps({"chat_template": "{{ messages }}"}), "tokenizer.json": "{}",
             "model.safetensors": "w" * 2048, "README.md": "card", "pytorch_model.bin": "not needed"}

    def hub(self, files=None):
        files = dict(self.FILES if files is None else files)
        fetched = []

        def fetch(hf_id, file, revision, folder):
            fetched.append(file)
            Path(folder, file).write_text(files[file], encoding="utf-8")
        return fetch, (lambda hf_id, revision: list(files)), fetched

    def test_download_record_and_settings(self):
        fetch, listing, fetched = self.hub()
        found = registry.prepare_model(SPEC, fetch=fetch, listing=listing)
        name = registry.custom_name(SPEC)
        self.assertEqual(name, "custom__someone__chat-model@0123456789ab__gen-nf4")
        self.assertEqual(sorted(fetched), sorted(f for f in self.FILES if f != "pytorch_model.bin"))
        self.assertEqual((found["name"], found["eos_token_id"], found["quantization"]), (name, [7, 2], "nf4"))
        self.assertEqual(found["chat_template_sha256"], digest("{{ messages }}"))
        self.assertEqual(found["settings_sha256"], llm.settings_sha256(found))
        self.assertEqual(llm.verify_files(found), [])
        self.assertEqual(registry.record(name), found)
        self.assertEqual(registry.prepare_model(SPEC, fetch=None, listing=None), found)  # the record, no download
        (llm.model_dir(found) / "model.safetensors").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(registry.RegistryError, "изменены"):
            registry.prepare_model(SPEC)
        s = settings.normalize({**LLM_DEMO, "model": "custom", "custom_model": SPEC})
        self.assertEqual((s["model"], s["reader"], s["custom_model"]), (name, "llm", SPEC))
        self.assertEqual(registry.out_of_protocol(s), registry.OUT_OF_PROTOCOL)
        self.assertTrue(registry.generative(name))

    def test_model_command(self):
        from contextlib import redirect_stdout
        import io
        fetch, listing, _ = self.hub()
        registry.prepare_model(SPEC, fetch=fetch, listing=listing)
        path = self.dir / "s.json"
        path.write_text(json.dumps({**LLM_DEMO, "model": "custom", "custom_model": SPEC}), encoding="utf-8")
        out = io.StringIO()
        with redirect_stdout(out):
            code = cli.main(["model", str(path)])
        self.assertEqual(code, 0)
        self.assertIn("генеративная, квантование nf4", out.getvalue())

    def test_refusals(self):
        for files, message in (({**self.FILES, "config.json": json.dumps({"architectures": ["BertForQuestionAnswering"]})},
                                "AutoModelForCausalLM"),
                               ({k: v for k, v in self.FILES.items() if k != "tokenizer_config.json"}, "шаблона чата"),
                               ({k: v for k, v in self.FILES.items() if k != "model.safetensors"}, "весов")):
            shutil.rmtree(self.dir / "w", ignore_errors=True)
            fetch, listing, _ = self.hub(files)
            with self.subTest(message=message), self.assertRaisesRegex(registry.RegistryError, message):
                registry.prepare_model(SPEC, fetch=fetch, listing=listing)
        problems = registry.custom_problems({**SPEC, "quantization": "int8"})
        self.assertTrue(any("quantization" in p for p in problems))
        self.assertTrue(registry.custom_problems({**SPEC, "kind": "seq2seq"}))
        self.assertTrue(registry.custom_problems({**SPEC, "abstains": True}))  # not a field of a generative model


class FormTest(Sandbox):
    def form(self, source):
        from starlette.datastructures import FormData
        from nir4.web import runs
        return runs.parse(FormData([(f["path"], v) for group in runs.layout(source).values() for item in group
                                    for f in item["fields"]
                                    for v in (f["value"] if f["widget"] == "checkboxes" else [f["value"]])]))

    def test_round_trip(self):
        normalized = settings.normalize(LLM_DEMO)
        for source in (LLM_DEMO, normalized):
            self.assertEqual(settings.normalize(self.form(source)), normalized)
        custom = settings.normalize({**LLM_DEMO, "model": "custom", "custom_model": {**SPEC, "quantization": None}})
        self.assertEqual(settings.normalize(self.form(custom)), custom)
        self.assertEqual(custom["custom_model"]["quantization"], None)
        plain = settings.normalize(DEMO)
        self.assertEqual(settings.normalize(self.form(DEMO)), plain)


if __name__ == "__main__":
    unittest.main()
