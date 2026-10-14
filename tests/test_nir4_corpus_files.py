"""A corpus file of the user (THIRD_REVIEW.md, finding 4; PLAN_NIR4_FINISH.md, Задача 4, item 3).

Every broken input of the review is a problem of the schema — in settings.normalize, on POST /runs/upload and in
scripts/nir4.py run — never another exception; JSONL is split at \\n only, so U+2028, U+2029 and U+0085 inside the
strings of a JSONL or a SQuAD JSON go through the demonstration up to report; the page of a run without the copy of
its corpus answers with a message; status of a stored run reads the copy when the source file was moved; a file equal
to an evaluation corpus of the registry is refused with the hint to choose that corpus.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from nir4 import jobs, pipeline, registry, settings
from tests import needs
from tests.test_nir4_custom import DEMO, ROOT, Sandbox, call

ROW = registry.rows_of("demo")[0]
ANSWER = {"text": ROW["answers"]["text"][0], "answer_start": ROW["answers"]["answer_start"][0]}


def squad(paragraph=None, qas=None, answers=None):
    qa = {"id": "1", "question": ROW["question"], "answers": answers if answers is not None else [ANSWER]}
    p = paragraph if paragraph is not None else {"context": ROW["context"], "qas": qas if qas is not None else [qa]}
    return json.dumps({"data": [{"title": "t", "paragraphs": [p]}]}, ensure_ascii=False)


# the six broken inputs of the review (the JSONL row a list and a string apart)
BROKEN = {
    "answers_strings": (squad(answers=["x"]), "data[0].paragraphs[0].qas[0]"),
    "article_list": (json.dumps({"data": [[1]]}), "data[0]: нужна статья"),
    "paragraph_string": (squad(paragraph="abc"), "data[0].paragraphs[0]: нужен объект"),
    "qas_dict": (squad(qas={"a": 1}), "data[0].paragraphs[0]: нужен объект"),
    "jsonl_list": (json.dumps(["context", "question", "answers"]) + "\n", "строка 1: нужен объект"),
    "jsonl_string": (json.dumps("context question answers") + "\n", "строка 1: нужен объект"),
    "jsonl_without_id": (json.dumps({k: v for k, v in ROW.items() if k != "id"}, ensure_ascii=False) + "\n",
                         "строка 1: нужен объект с полями id"),
}
MARKS = " a b c\u0085d"  # after the text of the context: the answers keep their starts


class BrokenInputTest(Sandbox):
    def write(self, name, text):
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return self.relative(path)

    def test_a_problem_of_the_schema(self):
        for name, (text, expected) in BROKEN.items():
            with self.subTest(input=name):
                with self.assertRaises(settings.SettingsError) as raised:
                    settings.normalize({**DEMO, "corpus": "custom", "corpus_file": self.write(f"{name}.txt", text)})
                self.assertIn("поле `corpus_file`", str(raised.exception))
                self.assertIn(expected, str(raised.exception))

    def test_the_upload_and_the_command_line(self):
        from fastapi.testclient import TestClient
        from nir4.web import create_app
        with tempfile.TemporaryDirectory() as temp:
            client = TestClient(create_app(jobs.Queue(root=temp), run_scheduler=False), base_url="http://127.0.0.1")
            with client:
                for name, (text, expected) in BROKEN.items():
                    with self.subTest(input=name):
                        raw = {**DEMO, "corpus": "custom", "corpus_file": self.write(f"{name}.txt", text)}
                        response = client.post("/runs/upload", headers={"HX-Request": "true"}, files={
                            "settings_file": ("s.json", json.dumps(raw, ensure_ascii=False).encode("utf-8"))})
                        self.assertEqual(response.status_code, 200)
                        self.assertIn(expected, response.text)
                        path = Path(temp) / f"{name}.settings.json"
                        path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
                        code, out, err = call(["run", str(path), "--root", temp], Path(temp))
                        self.assertEqual(code, 1)
                        self.assertIn(expected, err)
                        self.assertNotIn("Traceback", err)


class LineSeparatorsTest(Sandbox):
    def corpus(self, as_squad):
        rows = [{**r, "context": r["context"] + MARKS} for r in registry.rows_of("demo")]
        return self.corpus_file("marked.json" if as_squad else "marked.jsonl", rows, as_squad=as_squad)

    def test_the_rows_are_read(self):
        for as_squad in (False, True):
            with self.subTest(squad=as_squad):
                s = settings.normalize({**DEMO, "corpus": "custom", "corpus_file": self.corpus(as_squad)})
                rows = registry.rows_of(s["corpus"])
                self.assertEqual(len(rows), 11)
                self.assertTrue(all(r["context"].endswith(MARKS) for r in rows))

    def test_a_jsonl_copy_is_the_file(self):
        """Rule 7 (PLAN_NIR4_FINISH.md): the copy of a corpus of the project rows is written as before — the rows,
        one JSON line each with LF, byte for byte."""
        rows = registry.rows_of("demo")
        s = settings.normalize({**DEMO, "corpus": "custom", "corpus_file": self.corpus_file(rows=rows)})
        written = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
        self.assertEqual(registry.corpus_path(s["corpus"]).read_bytes(), written)

    @needs.udpipe  # the profile P-strict of the demonstration parses with UDPipe
    def test_the_demonstration_up_to_report(self):
        for as_squad in (False, True):
            with self.subTest(squad=as_squad), tempfile.TemporaryDirectory() as temp:
                s = settings.normalize({**DEMO, "name": f"marked-{int(as_squad)}", "corpus": "custom",
                                        "corpus_file": self.corpus(as_squad)})
                done = pipeline.run_stages(s, "report", root=temp)
                self.assertTrue(all(done[k]["status"] in ("complete", "skipped") for k in pipeline.IMPLEMENTED))
                self.assertTrue((pipeline.Run(s, temp).dir / "report.md").exists())


class StoredRunTest(Sandbox):
    def test_without_the_copy_and_without_the_source(self):
        from fastapi.testclient import TestClient
        from nir4.web import create_app
        path = self.corpus_file()
        s = settings.normalize({**DEMO, "name": "stored", "kind": "single_step", "corpus": "custom",
                                "corpus_file": path})
        with tempfile.TemporaryDirectory() as temp:
            pipeline.run_stages(s, "test", root=temp)
            run = pipeline.Run(s, temp)
            stored = run.dir / "settings.json"
            # the source file moved, its copy kept: status reads the copy
            (ROOT / path).rename(ROOT / path.replace("corpus.jsonl", "moved.jsonl"))
            code, out, err = call(["status", str(stored), "--root", temp], Path(temp))
            self.assertEqual(code, 0, err)
            # the copy gone too: the page of the run answers with a message, not with 500
            for file in registry.CUSTOM_CORPORA.iterdir():
                file.unlink()
            client = TestClient(create_app(jobs.Queue(root=temp), run_scheduler=False), base_url="http://127.0.0.1")
            with client:
                response = client.get("/results/run", params={"run": f"runs/{s['name']}"})
            self.assertEqual(response.status_code, 200)
            self.assertIn("Корпус прогона сейчас не читается", response.text)


class EvaluationCorpusTest(Sandbox):
    def test_a_copy_of_an_evaluation_corpus_is_refused(self):
        source = ROOT / registry.CORPORA["xquad_ru"]["file"]
        copy = self.dir / "mine.jsonl"
        copy.write_bytes(source.read_bytes())
        with self.assertRaises(settings.SettingsError) as raised:
            settings.normalize({**DEMO, "corpus": "custom", "corpus_file": self.relative(copy)})
        self.assertIn("совпадает с оценочным корпусом реестра xquad_ru", str(raised.exception))
        self.assertIn("выберите корпус xquad_ru", str(raised.exception))
        self.assertFalse(registry.CUSTOM_CORPORA.exists() and any(registry.CUSTOM_CORPORA.iterdir()))

    def test_the_saved_settings_do_not_change(self):
        """Rule 7: the settings of the demonstration of a model of the user keep their settings_sha256."""
        from nir4.settings import settings_sha256
        value = json.loads((ROOT / "nir4/data/custom_demo_settings.json").read_text(encoding="utf-8"))
        with mock.patch.object(registry, "CUSTOM_CORPORA", self.dir / "corpora"):
            self.assertEqual(settings_sha256(settings.normalize(value)), CUSTOM_DEMO_SHA256)


CUSTOM_DEMO_SHA256 = "2ca87b0ff50c7f06e1d434650e338867864b2b49e7cf9e887839457d196d2f1e"  # by the code before Задача 4


if __name__ == "__main__":
    unittest.main()
