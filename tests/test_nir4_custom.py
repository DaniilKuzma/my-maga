"""A model and a corpus of the user (second review, finding 11; PLAN_SECOND_REVIEW.md, Задача 17): the settings fields
custom_model and corpus_file, the registry (download at a pinned commit with the SHA-256 of the files, a fast tokenizer
and AutoModelForQuestionAnswering only, the corpus brought to the rows of the project), the mark «вне протокола» in the
report and on the pages, the form and the command line. Without loading a model (a fake download and the stub reader),
except the smoke test with the real model from .cache: 3 questions of the demonstration on the CPU. Rule 10 (the saved
settings files keep their normalized settings and settings_sha256) — tests/test_nir4_guards.py::SavedSettingsTest."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from nir4 import pipeline, registry, settings
from scripts import nir4 as cli
from tests import needs

ROOT = registry.ROOT
HAS_NATASHA = importlib.util.find_spec("natasha") is not None
DEMO = json.loads((ROOT / "nir4/data/demo_settings.json").read_text(encoding="utf-8"))
SPEC = {"hf_id": "someone/qa-model", "revision": "0123456789abcdef0123456789abcdef01234567", "abstains": False}
SMOKE = ROOT / "nir4/data/custom_demo_settings.json"
SMOKE_RECORD = ".cache/nir4_models/custom/deepset__xlm-roberta-base-squad2@a5fab9908c8d/nir4_model.json"


def call(argv, root=ROOT):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = cli.main(argv, root=root)
    return code, out.getvalue(), err.getvalue()


def squad(rows):
    """The rows of the project as a SQuAD JSON (one article, a paragraph per context), plus a question without answer."""
    paragraphs = {}
    for row in rows:
        paragraphs.setdefault(row["context"], []).append(
            {"id": row["id"], "question": row["question"],
             "answers": [{"text": t, "answer_start": s} for t, s in zip(row["answers"]["text"],
                                                                         row["answers"]["answer_start"])]})
    data = [{"title": "t", "paragraphs": [{"context": c, "qas": q} for c, q in paragraphs.items()]}]
    data[0]["paragraphs"][0]["qas"].append({"id": "x", "question": "?", "answers": [], "is_impossible": True})
    return {"version": "2.0", "data": data}


class Sandbox(unittest.TestCase):
    """The caches of the models and corpora of the user in a temporary directory inside the project (.cache)."""

    def setUp(self):
        (ROOT / ".cache").mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / ".cache")
        self.dir = Path(self.temp.name)
        patches = [mock.patch.object(registry, "CUSTOM_CACHE", self.dir / "models"),
                   mock.patch.object(registry, "CUSTOM_CORPORA", self.dir / "corpora"),
                   mock.patch.object(registry.models, "CACHE", self.dir / "nir2_models"),
                   mock.patch.object(registry, "NEW_CACHE", self.dir / "nir4_models")]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def tearDown(self):
        self.temp.cleanup()

    def relative(self, path):
        return Path(path).relative_to(ROOT).as_posix()

    def corpus_file(self, name="corpus.jsonl", rows=None, as_squad=False):
        rows = rows if rows is not None else registry.rows_of("demo")
        path = self.dir / name
        if as_squad:
            path.write_text(json.dumps(squad(rows), ensure_ascii=False), encoding="utf-8")
        else:
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        return self.relative(path)


class FakeHub:
    """A repository of Hugging Face for prepare_model: its file list and the files it gives."""

    def __init__(self, files=None, architectures=("XLMRobertaForQuestionAnswering",)):
        self.files = files or {"config.json": json.dumps({"architectures": list(architectures)}),
                               "tokenizer.json": "{}", "model.safetensors": "weights", "README.md": "card",
                               "tf_model.h5": "not needed"}
        self.fetched = []

    def listing(self, hf_id, revision):
        return list(self.files)

    def fetch(self, hf_id, file, revision, folder):
        self.fetched.append(file)
        Path(folder, file).write_text(self.files[file], encoding="utf-8")


class FastTokenizer:
    is_fast = True

    @classmethod
    def from_pretrained(cls, directory):
        return cls()


class SettingsTest(Sandbox):
    def test_former_settings_have_no_new_fields(self):
        normalized = settings.normalize(DEMO)
        self.assertFalse(set(settings.OPTIONAL) & set(normalized))
        self.assertIsNone(registry.out_of_protocol(normalized))

    def test_custom_model(self):
        normalized = settings.normalize({**DEMO, "model": "custom", "custom_model": SPEC, "device": "cuda"})
        self.assertEqual(normalized["model"], "custom__someone__qa-model@0123456789ab")
        self.assertEqual(normalized["custom_model"], SPEC)
        self.assertEqual(settings.normalize(normalized), normalized)  # stored settings normalize to themselves
        self.assertNotEqual(settings.settings_sha256(normalized), settings.settings_sha256(settings.normalize(DEMO)))
        self.assertEqual(registry.out_of_protocol(normalized), registry.OUT_OF_PROTOCOL)
        evaluation = settings.normalize({**normalized, "corpus": "sberquad_val_eval"})
        self.assertIn("вне протокола", registry.admitted(evaluation["model"], "sberquad_val_eval")[1])
        self.assertEqual(settings.deviations(normalized)["custom_model"], SPEC)

    def test_custom_model_problems(self):
        cases = [({"model": "custom"}, "поле `model`"),
                 ({"custom_model": SPEC}, "со своей моделью нужно"),
                 ({"model": "custom", "custom_model": {**SPEC, "revision": "main"}}, "custom_model.revision"),
                 ({"model": "custom", "custom_model": {**SPEC, "revision": "0" * 39}}, "custom_model.revision"),
                 ({"model": "custom", "custom_model": {**SPEC, "hf_id": "no-owner"}}, "custom_model.hf_id"),
                 ({"model": "custom", "custom_model": {**SPEC, "abstains": "yes"}}, "custom_model.abstains"),
                 ({"model": "custom", "custom_model": {**SPEC, "extra": 1}}, "custom_model.extra"),
                 ({"model": "custom", "custom_model": []}, "поле `custom_model`"),
                 ({"model": "custom__other@0123456789ab", "custom_model": SPEC}, "со своей моделью нужно")]
        for change, message in cases:
            with self.subTest(change=change):
                with self.assertRaisesRegex(settings.SettingsError, message.replace("(", r"\(")):
                    settings.normalize({**DEMO, "device": "cuda", **change})

    def test_custom_corpus_jsonl_and_squad(self):
        rows = registry.rows_of("demo")
        jsonl = settings.normalize({**DEMO, "corpus": "custom", "corpus_file": self.corpus_file()})
        self.assertTrue(jsonl["corpus"].startswith("custom__"))
        self.assertEqual(settings.normalize(jsonl), jsonl)
        self.assertEqual(registry.rows_of(jsonl["corpus"]), rows)
        facts = registry.corpus_entry(jsonl["corpus"])
        self.assertEqual((facts["format"], facts["questions"], facts["evaluation"]), ("jsonl", 11, False))
        self.assertEqual(facts["answers_misaligned"], 1)  # one answer of the demonstration, as in SberQuAD
        from_squad = settings.normalize({**DEMO, "corpus": "custom",
                                         "corpus_file": self.corpus_file("corpus.json", as_squad=True)})
        fields = lambda rs: [(str(r["id"]), r["context"], r["question"], r["answers"]) for r in rs]  # noqa: E731
        self.assertEqual(fields(registry.rows_of(from_squad["corpus"])), fields(rows))
        self.assertEqual(registry.corpus_entry(from_squad["corpus"])["dropped_without_answer"], 1)
        self.assertTrue(registry.admitted("stub", jsonl["corpus"])[0])
        self.assertEqual(registry.out_of_protocol(jsonl), registry.OUT_OF_PROTOCOL)

    def test_custom_corpus_problems(self):
        bad = registry.rows_of("demo")[:2]
        bad[0] = {**bad[0], "answers": {"text": ["ответ"], "answer_start": ["0"]}}
        separated = registry.rows_of("demo")[:2]  # FOURTH_REVIEW.md, О2: a separator in an answer cuts a search record
        row, start = separated[1], separated[1]["answers"]["answer_start"][0]
        answer = row["answers"]["text"][0] + " "
        separated[1] = {**row, "context": row["context"][:start] + answer + row["context"][start + len(answer) - 1:],
                        "answers": {"text": [answer], "answer_start": [start]}}
        cases = [({"corpus": "custom"}, "поле `corpus`"),
                 ({"corpus": "custom", "corpus_file": self.corpus_file("separated.jsonl", separated)},
                  r"поле `kind`: \"chains\" со своим корпусом, где ответ вопроса .* содержит разделитель строк U\+2028"),
                 ({"corpus": "custom", "corpus_file": "../x.jsonl"}, "без «..»"),
                 ({"corpus": "custom", "corpus_file": "C:/x.jsonl"}, "без «..»"),
                 ({"corpus": "custom", "corpus_file": self.relative(self.dir / "absent.jsonl")}, "не читается"),
                 ({"corpus": "custom", "corpus_file": self.corpus_file("bad.jsonl", bad)}, "answer_start — целые"),
                 ({"corpus": "custom", "corpus_file": self.corpus_file("empty.jsonl", [])}, "нет ни одного вопроса")]
        for change, message in cases:
            with self.subTest(change=change):
                with self.assertRaisesRegex(settings.SettingsError, message):
                    settings.normalize({**DEMO, **change})
        single = settings.normalize({**DEMO, "kind": "single_step", "corpus": "custom",
                                     "corpus_file": self.corpus_file("separated.jsonl", separated)})
        self.assertEqual(registry.custom_corpus(single["corpus"])["line_separator"],
                         [separated[1]["id"], "U+2028"])  # single-step reads such a text whole (third review, 4)
        path = self.corpus_file("changing.jsonl")
        stored = settings.normalize({**DEMO, "corpus": "custom", "corpus_file": path})
        rows = registry.rows_of("demo")[:5]
        (ROOT / path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        with self.assertRaisesRegex(settings.SettingsError, "это другой корпус"):
            settings.normalize(stored)  # a run directory refuses its settings once the file has changed


class PrepareModelTest(Sandbox):
    def test_download_record_and_checks(self):
        hub = FakeHub()
        with mock.patch("transformers.AutoTokenizer", FastTokenizer):
            record = registry.prepare_model(SPEC, fetch=hub.fetch, listing=hub.listing)
        self.assertEqual(sorted(hub.fetched), ["README.md", "config.json", "model.safetensors", "tokenizer.json"])
        name = registry.custom_name(SPEC)
        self.assertEqual(record["name"], name)
        self.assertEqual(registry.record(name), record)
        self.assertEqual(set(record["files"]), set(hub.fetched))
        self.assertEqual(registry.excluded_contexts(name, "sberquad_val_eval"), set())
        identity = registry.runner_identity(name)
        self.assertEqual((identity["revision"], identity["hf_id"]), (SPEC["revision"], SPEC["hf_id"]))
        again = registry.prepare_model(SPEC, fetch=self.fail, listing=hub.listing)  # recorded: nothing fetched
        self.assertEqual(again, record)
        with self.assertRaisesRegex(registry.RegistryError, "другой ревизией или abstains"):
            registry.prepare_model({**SPEC, "abstains": True}, fetch=self.fail, listing=hub.listing)
        (registry.custom_dir(name) / "model.safetensors").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(registry.RegistryError, "изменены после загрузки"):
            registry.prepare_model(SPEC, fetch=self.fail, listing=hub.listing)

    def test_local_copy_from_the_cache(self):
        hub = FakeHub()
        local = self.dir / "nir4_models" / "someone__qa-model@0123456789ab"
        local.mkdir(parents=True)
        (local / "model.safetensors").write_text("weights", encoding="utf-8")
        with mock.patch("transformers.AutoTokenizer", FastTokenizer):
            record = registry.prepare_model(SPEC, fetch=hub.fetch, listing=hub.listing)
        self.assertEqual(record["copied_from_cache"], ["model.safetensors"])
        self.assertNotIn("model.safetensors", hub.fetched)

    def test_refusals(self):
        with mock.patch("transformers.AutoTokenizer", FastTokenizer):
            hub = FakeHub(architectures=("BertForMaskedLM",))
            with self.assertRaisesRegex(registry.RegistryError, "только AutoModelForQuestionAnswering"):
                registry.prepare_model(SPEC, fetch=hub.fetch, listing=hub.listing)
            hub = FakeHub(files={"config.json": "{}", "README.md": "card"})
            with self.assertRaisesRegex(registry.RegistryError, "нет config.json или весов"):
                registry.prepare_model({**SPEC, "revision": "1" * 40}, fetch=hub.fetch, listing=hub.listing)

        class SlowTokenizer(FastTokenizer):
            is_fast = False
        with mock.patch("transformers.AutoTokenizer", SlowTokenizer):
            hub = FakeHub()
            with self.assertRaisesRegex(registry.RegistryError, "быстрый токенизатор"):
                registry.prepare_model({**SPEC, "revision": "2" * 40}, fetch=hub.fetch, listing=hub.listing)
        with self.assertRaisesRegex(registry.RegistryError, "custom_model.revision"):
            registry.prepare_model({**SPEC, "revision": "main"})


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class PipelineTest(Sandbox):
    def test_a_run_out_of_the_protocol(self):
        """A model of the user (fake download, the stub answers for it) on a corpus of the user (the demonstration as
        SQuAD JSON): the run goes through, the record of the model is an input of test, the report is marked."""
        hub = FakeHub()
        with mock.patch("transformers.AutoTokenizer", FastTokenizer):
            registry.prepare_model(SPEC, fetch=hub.fetch, listing=hub.listing)
        raw = {**DEMO, "name": "custom-run", "model": "custom", "custom_model": SPEC, "kind": "single_step",
               "corpus": "custom", "corpus_file": self.corpus_file("corpus.json", as_squad=True)}
        s = settings.normalize(raw)
        rows = registry.rows_of(s["corpus"])
        with tempfile.TemporaryDirectory() as temp, \
                mock.patch.object(registry, "make_reader", lambda *a, **k: registry.StubReader(rows)):
            done = pipeline.run_stages(s, "report", root=temp)
            run = pipeline.Run(s, temp)
            self.assertEqual(done["test"]["counts"]["source_questions"], 11)
            record = registry.record_path(s["model"]).relative_to(ROOT).as_posix()
            self.assertIn(record, done["test"]["inputs"])
            self.assertIn(registry.corpus_entry(s["corpus"])["file"], done["generate"]["inputs"])
            report = json.loads((run.dir / "report.json").read_text(encoding="utf-8"))
            self.assertEqual((report["protocol"], report["protocol_note"]), (False, registry.OUT_OF_PROTOCOL))
            self.assertIn("**Вне протокола: знакомство модели с корпусом не проверено.**",
                          (run.dir / "report.md").read_text(encoding="utf-8"))
            self.assertEqual(cli.verify(run), [])
            code, out, _ = call(["status", str(run.dir / "settings.json"), "--root", temp], Path(temp))
            self.assertEqual(code, 0)
            self.assertIn(registry.OUT_OF_PROTOCOL, out)

    def test_the_demonstration_report_is_not_marked(self):
        with tempfile.TemporaryDirectory() as temp:
            s = settings.normalize({**DEMO, "kind": "single_step", "sample": {"limit": 2}})
            pipeline.run_stages(s, "report", root=temp)
            report = json.loads((Path(temp) / s["output"] / "report.json").read_text(encoding="utf-8"))
            self.assertNotIn("protocol", report)


class CommandLineTest(Sandbox):
    def test_model_command(self):
        path = self.dir / "s.json"
        path.write_text(json.dumps({**DEMO, "corpus": "custom", "corpus_file": self.corpus_file()}), encoding="utf-8")
        code, out, err = call(["model", str(path)])
        self.assertEqual(code, 0, err)
        self.assertIn("11 вопросов, 10 контекстов (jsonl", out)
        self.assertIn(registry.OUT_OF_PROTOCOL, out)
        code, out, _ = call(["model", str(ROOT / "nir4/data/demo_settings.json")])
        self.assertEqual((code, out.strip()), (0, "модель и корпус из реестра: загружать нечего"))


class FormTest(Sandbox):
    def test_form_round_trip_and_check(self):
        from fastapi.testclient import TestClient
        from starlette.datastructures import FormData
        from nir4 import jobs
        from nir4.web import create_app, runs
        raw = {**DEMO, "model": "custom", "custom_model": SPEC, "corpus": "custom", "corpus_file": self.corpus_file(),
               "device": "cuda"}
        normalized = settings.normalize(raw)
        for source in (raw, normalized):  # a file as written and the settings.json of a run
            pairs = [(f["path"], v) for group in runs.layout(source).values() for item in group
                     for f in item["fields"] for v in (f["value"] if f["widget"] == "checkboxes" else [f["value"]])]
            parsed = runs.parse(FormData(pairs))
            self.assertEqual(settings.normalize(parsed), normalized)
        plain = runs.parse(FormData([(f["path"], v) for group in runs.layout(DEMO).values() for item in group
                                     for f in item["fields"]
                                     for v in (f["value"] if f["widget"] == "checkboxes" else [f["value"]])]))
        self.assertFalse(set(settings.OPTIONAL) & set(plain))  # empty fields of the user stay out
        self.assertEqual(settings.normalize(plain), settings.normalize(DEMO))
        queue = jobs.Queue(root=self.dir / "web", gpu_probe=lambda: None, disk_probe=lambda p: 50.0)
        with TestClient(create_app(queue, run_scheduler=False), base_url="http://127.0.0.1") as client:
            data = json.dumps(raw).encode("utf-8")
            text = client.post("/runs/upload", headers={"HX-Request": "true"},
                               files={"settings_file": ("x.json", data, "application/json")}).text
            self.assertIn('value="someone/qa-model"', text)
            self.assertIn("Настройки прошли проверку", text)
            self.assertIn(registry.OUT_OF_PROTOCOL, text)


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class SmokeTest(unittest.TestCase):
    @needs.need(SMOKE_RECORD)
    def test_real_model_on_three_questions_on_the_cpu(self):
        """The model of nir4/data/custom_demo_settings.json (deepset/xlm-roberta-base-squad2 at the commit of the model
        of the protocol of semester 4, prepared by `scripts/nir4.py model`): its files are those of the record of
        xlmr_base_squad2; generate and test on 3 questions of the demonstration on the CPU."""
        s = settings.load(SMOKE)
        record = registry.record(s["model"])
        same = registry.record("xlmr_base_squad2")["files"]
        self.assertEqual({f: v["sha256"] for f, v in record["files"].items()},
                         {f: v["sha256"] for f, v in same.items()})
        with tempfile.TemporaryDirectory() as temp:
            done = pipeline.run_stages(s, "test", root=temp)
            self.assertEqual(done["test"]["counts"]["source_questions"], 3)
            self.assertEqual(done["test"]["device"]["device"], "cpu")
            sources = pipeline.records_of(Path(temp) / s["output"] / "test/sources/predictions.jsonl")
            self.assertEqual(len(sources), 3)
            self.assertTrue(all("source_prediction" in r for r in sources))


if __name__ == "__main__":
    unittest.main()
