"""Registry, demonstration corpus and fake model of semester 4 (PLAN_NIR4.md, Задача 2; nir4/registry.py, nir4/demo.py).

The demonstration corpus is rebuilt byte for byte from the demonstrations of NIR-1 and shares no context with the
evaluation corpora; admission, excluded contexts and the cache identities of the models equal those of NIR-2 and
NIR-3; the stub answers as the fake model of tests/test_nir3_search.py and runs through nir3/oracle.py and
nir2/runner.py without the GPU.
"""
import json
from pathlib import Path
import tempfile
import unittest

from nir2 import models, runner
from nir3 import oracle
from nir4 import demo, registry
from scripts import nir3_protocol
from scripts.audit_sberquad import digest
from tests.test_nir3_search import FakeReader

EVALUATION = [c for c, facts in registry.CORPORA.items() if facts["evaluation"]]


class DemoCorpusTest(unittest.TestCase):
    def test_rebuilt_byte_for_byte_and_pinned(self):
        stored = registry.corpus_path("demo").read_bytes()
        self.assertEqual(demo.text().encode("utf-8"), stored)
        self.assertNotIn(b"\r\n", stored)
        self.assertEqual(registry.check_corpus("demo"), digest(stored))
        rows = registry.rows_of("demo")
        self.assertEqual((len(rows), len({r["context"] for r in rows})), (11, 10))
        self.assertEqual([r["id"] for r in rows][-2:], ["person", "year"])
        for row in rows:
            self.assertEqual(set(row), {"id", "title", "context", "question", "answers"})
            self.assertEqual(len(row["answers"]["text"]), len(row["answers"]["answer_start"]))

    def test_no_context_of_an_evaluation_corpus(self):
        contexts = {digest(r["context"]) for r in registry.rows_of("demo")}
        for corpus in EVALUATION:
            path = registry.corpus_path(corpus)
            if not path.exists():  # E_A is rebuilt by scripts/nir2_extension.py; not in a fresh clone
                continue
            with path.open(encoding="utf-8") as stream:
                seen = {digest(json.loads(line)["context"]) for line in stream if line.strip()}
            self.assertFalse(contexts & seen, corpus)

    def test_changed_corpus_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            changed = Path(temp) / "demo.jsonl"
            changed.write_bytes(registry.corpus_path("demo").read_bytes() + b"\n")
            original = registry.CORPORA["demo"]["file"]
            registry.CORPORA["demo"]["file"] = changed.as_posix()  # absolute: ROOT / absolute path is that path
            try:
                with self.assertRaisesRegex(registry.RegistryError, "изменён"):
                    registry.check_corpus("demo")
            finally:
                registry.CORPORA["demo"]["file"] = original

    def test_pins_of_the_nir3_corpora(self):
        frozen = json.loads(registry.NIR3_MANIFEST.read_text(encoding="utf8"))["frozen"]
        for corpus, facts in nir3_protocol.PROTOCOL_SETTINGS["corpora"].items():
            self.assertEqual(registry.CORPORA[corpus]["file"], facts["file"])
            self.assertEqual(registry.expected_sha256(corpus), frozen["data_sha256"][facts["file"]])
            self.assertEqual((registry.CORPORA[corpus]["questions"], registry.CORPORA[corpus]["contexts"]),
                             (facts["questions"], facts["contexts"]))
        self.assertEqual(registry.check_corpus("sberquad_val_dev"), frozen["data_sha256"]["data/sberquad_val_dev.jsonl"])


class ModelRegistryTest(unittest.TestCase):
    def test_names_and_origins(self):
        names = registry.model_names()
        self.assertEqual(names[:5], list(models.MODELS))
        self.assertEqual([registry.origin(n) for n in names[5:]],
                         ["nir2_trained", "nir3_copy", "nir3_copy", "nir4", "llm", "stub"])  # llm: PLAN_NIR4_FINISH.md
        with self.assertRaisesRegex(registry.RegistryError, "неизвестная модель"):
            registry.origin("gpt")
        self.assertFalse(registry.needs_gpu("stub"))
        self.assertTrue(all(registry.needs_gpu(n) for n in names if n != "stub"))

    def test_admission_equals_nir2_and_the_nir3_protocol(self):
        for name in [*models.MODELS, *models.TRAINED]:
            for corpus in ("sberquad_val_dev", "sberquad_val_eval", "xquad_ru", "sberquad_train_free"):
                self.assertEqual(registry.admitted(name, corpus)[0], runner.admitted(name, corpus), (name, corpus))
        for corpus, facts in nir3_protocol.PROTOCOL_SETTINGS["corpora"].items():
            admitted = [n for n in nir3_protocol.MODELS if registry.admitted(n, corpus)[0]]
            self.assertEqual(sorted(admitted), sorted(facts["models"]), corpus)
        self.assertTrue(all(registry.admitted(n, "demo")[0] for n in registry.model_names()))
        self.assertEqual([c for c in registry.CORPORA if registry.admitted("stub", c)[0]], ["demo", "sberquad_val_dev"])

    def test_excluded_contexts_equal_nir3(self):
        from scripts import nir3_eval
        for name in nir3_protocol.MODELS:
            for corpus in ("sberquad_val_eval", "xquad_ru", "sberquad_train_free"):
                self.assertEqual(registry.excluded_contexts(name, corpus), nir3_eval.excluded_contexts(corpus, name))
        self.assertEqual(len(registry.excluded_contexts("mbert_tydiqa", "sberquad_val_eval")), 1)

    def test_cache_identities_equal_nir2_and_nir3(self):
        from scripts import nir3_regression
        for name in [*models.MODELS, *models.TRAINED]:
            self.assertEqual(registry.oracle_identity(name), oracle.identity_of(name))
            self.assertEqual(registry.runner_identity(name, "nir2"), runner.model_identity(name))
            self.assertEqual(registry.runner_identity(name, "nir3"), nir3_regression.identity(name))
        copy = registry.oracle_identity("mdeberta_ctrl_20261002")
        self.assertTrue(copy["revision"].startswith("sha256:"))
        self.assertNotEqual(copy["revision"], registry.oracle_identity("mdeberta_ctrl")["revision"])
        stub = registry.oracle_identity("stub")
        self.assertEqual((stub["model"], stub["signal"]), ("stub", oracle.SIGNAL))
        self.assertEqual(registry.runner_identity("stub", "nir2"), registry.runner_identity("stub", "nir3"))
        self.assertEqual(registry.runner_identity("stub")["settings_sha256"], registry.stub_settings_sha256())
        with self.assertRaisesRegex(registry.RegistryError, "читатель"):
            registry.runner_identity("stub", "nir1")


class StubTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = registry.rows_of("demo")

    def changed(self, n=64):
        """Contexts that are not sources: a demo context with a suffix."""
        return [self.rows[i % len(self.rows)]["context"] + " " * (1 + i // len(self.rows)) for i in range(n)]

    def test_answers_as_the_fake_model_of_nir3(self):
        stub = registry.make_reader("stub", rows=self.rows)
        fake = FakeReader({r["context"] for r in self.rows})
        pairs, golds = [], []
        for context, row in zip(self.changed() + [r["context"] for r in self.rows], self.rows * 7):
            pairs.append((context, row["question"]))
            golds.append([(row["answers"]["text"][0], 0)])
        self.assertEqual(stub.predict_with_signal(pairs, golds), fake.predict_with_signal(pairs, golds))
        empty = [a for a, _ in stub.predict_with_signal(pairs, golds) if a["empty"]]
        self.assertTrue(0 < len(empty) < len(pairs))

    def test_sources_are_always_answered(self):
        stub = registry.StubReader(self.rows)
        for row in self.rows:
            answer = stub.predict([(row["context"], row["question"])])[0]
            if row["answers"]["text"][0] in row["context"]:
                self.assertEqual(answer["text"], row["answers"]["text"][0])
                self.assertEqual(row["context"][answer["start"]:answer["end"]], answer["text"])

    def test_predict_finds_a_recased_answer(self):
        stub = registry.StubReader([{"context": "Пётр родился в 1672 году.", "question": "Кто родился?",
                                     "answers": {"text": ["Пётр"], "answer_start": [0]}}])
        context = "В 1672 году родился пётр."
        while stub.wrong(context):
            context += " "
        answer = stub.predict([(context, "Кто родился?")])[0]
        self.assertEqual((answer["text"], answer["start"]), ("пётр", context.index("пётр")))
        self.assertTrue(stub.predict([("Нет ответа.", "Кто родился?")])[0]["empty"])

    def test_runs_through_the_oracle_of_nir3(self):
        with tempfile.TemporaryDirectory() as temp:
            stub = registry.StubReader(self.rows)
            ask = oracle.Oracle("stub", device="cpu", cache_dir=temp, reader=stub, identity=registry.oracle_identity("stub"))
            entries = ask.ask(self.rows)
            self.assertTrue(all(e["correct"] for e in entries))
            ask.flush()
            again = oracle.Oracle("stub", device="cpu", cache_dir=temp, reader=registry.StubReader(self.rows),
                                  identity=registry.oracle_identity("stub"))
            self.assertEqual(again.ask(self.rows), entries)
            self.assertEqual(again.calls, 0)

    def test_runs_through_the_runner_of_nir2(self):
        with tempfile.TemporaryDirectory() as temp:
            manifest = runner.run(registry.corpus_path("demo"), "sources", Path(temp) / "run",
                                  registry.runner_identity("stub", "nir2"), lambda: registry.StubReader(self.rows), "demo",
                                  cache_dir=Path(temp) / "cache", device_info={"device": "cpu"})
            self.assertEqual(manifest["status"], "complete")
            lines = (Path(temp) / "run/predictions.jsonl").read_text(encoding="utf8").splitlines()
            records = [json.loads(line) for line in lines]
            located = [r for r, row in zip(records, self.rows) if row["answers"]["text"][0] in row["context"]]
            self.assertTrue(located)
            self.assertTrue(all(r["source_correct"] for r in located))


if __name__ == "__main__":
    unittest.main()
