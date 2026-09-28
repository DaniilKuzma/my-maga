"""NIR-2 runner and answer comparison (PLAN_NIR2.md, Задача 4; research/NIR2.md §6.2-6.3, §7).

A fake reader stands in for the model: cache, shared source pairs, resume after a budget stop or a crash, and
byte-identical predictions. One short CLI run of the real mBERT is done when it is downloaded.
"""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from nir2 import models, oracle, runner
from scripts.audit_sberquad import canonical, digest

ROOT = runner.ROOT


class OracleTest(unittest.TestCase):
    def test_norm(self):
        self.assertEqual(oracle.norm("«Война и мир» — Л. Н. Толстой!"), "война и мир л н толстой")
        self.assertEqual(oracle.norm("  В   1812 году. "), "в 1812 году")
        self.assertNotEqual(oracle.norm("ёж"), oracle.norm("еж"))  # ё and е are not identified (§6.2)
        self.assertEqual(oracle.norm("the answer"), "the answer")  # no article removal

    def test_em_f1(self):
        self.assertEqual(oracle.score("в 1812 году", ["В 1812 году."]), (1.0, 1.0))
        self.assertEqual(oracle.score("1812", ["в 1812 году"]), (0.0, 0.5))
        self.assertEqual(oracle.score("Москва", ["Париж", "москва"]), (1.0, 1.0))
        self.assertEqual(oracle.score("", ["Париж"]), (0.0, 0.0))
        self.assertEqual(oracle.score("", ["—"]), (1.0, 1.0))  # both empty after norm
        with self.assertRaises(ValueError):
            oracle.score("x", [])

    def test_correct_threshold(self):
        self.assertTrue(oracle.correct(0.0, 0.8))
        self.assertFalse(oracle.correct(0.0, 0.79))
        self.assertTrue(oracle.correct(1.0, 0.0))

    def test_pair_events(self):
        events = oracle.pair_events("в 1812 году", ["в 1812 году"], "году", ["в 1812 году"])
        self.assertEqual((events["source_correct"], events["test_correct"], events["violation"], events["consistent"]),
                         (True, False, True, False))
        self.assertEqual(events["degradation"], round(events["test_f1"] - 1.0, 6))
        same = oracle.pair_events("Москва", ["Париж"], "Москва.", ["Париж"])
        self.assertEqual((same["violation"], same["consistent"]), (False, True))  # consistency needs no correct source


class FakeReader:
    """Answers with the first word of the context that also occurs in the question, else the first word."""
    calls = 0

    def __init__(self, fail_after=None):
        self.fail_after = fail_after

    def predict(self, pairs):
        FakeReader.calls += len(pairs)
        if self.fail_after is not None and FakeReader.calls > self.fail_after:
            raise RuntimeError("simulated crash")
        result = []
        for context, question in pairs:
            words, asked = context.split(), {w.strip(".,?").lower() for w in question.split()}
            chosen = next((w for w in words if w.strip(".,").lower() in asked), words[0])
            start = context.index(chosen)
            result.append({"text": chosen, "start": start, "end": start + len(chosen), "score": 1.0, "empty": False})
        return result


IDENTITY = {"model": "fake", "revision": "0" * 40, "hf_id": "fake/fake", "files_sha256": {},
            "settings_sha256": digest("fake-settings")}


def source(i, context):
    return {"id": i, "title": "t", "context": context, "question": f"Где стоит Москва {i}?",
            "answers": {"text": ["Москва"], "answer_start": [context.index("Москва")]}}


def test_record(src, new_context, corpus="smoke_train_1_100", status="ALLOW"):
    start = new_context.index("Москва")
    key = f"{digest(canonical(src))}:{digest(new_context)}:{start}"
    return {"schema": "nir2_test", "test_id": digest(key), "test_key": key, "corpus": corpus,
            "source": src, "source_sha256": digest(canonical(src)), "context_cluster": digest(src["context"]),
            "question": src["question"], "new_context": new_context, "new_context_sha256": digest(new_context),
            "mapped_answers": [{"source_answer_index": 0, "source_text": "Москва", "source_start":
                                src["answers"]["answer_start"][0], "text": "Москва", "start": start, "end": start + 6}],
            "status": status, "reason_codes": [], "layers": [status, "B"] if status != "REJECT" else ["B"],
            "primary": {"family": "time_group_move", "position": "sentence_start",
                        "group": {"text": "", "start": 0, "end": 0}},
            "certificate": {"character_map": {"runs": []}, "capitalization_changes": []}}


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


class StopAfter:
    """A budget that stops the run after `n` chunks."""

    def __init__(self, n):
        self.left = n

    def exceeded(self):
        self.left -= 1
        return {"reason": "time_budget", "limit_seconds": 0} if self.left < 0 else None


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        a = source(1, "В 1147 году Москва впервые упомянута в летописи.")
        b = source(2, "Москва стоит на реке Москве. Это столица.")
        self.suite = self.dir / "suite.jsonl"
        write_jsonl(self.suite, [test_record(a, "Москва впервые упомянута в летописи в 1147 году."),
                                 test_record(a, "Впервые Москва в 1147 году упомянута в летописи.", status="DEFER"),
                                 test_record(b, "Это столица. Москва стоит на реке Москве.", status="REJECT")])
        self.sources = self.dir / "sources.jsonl"
        write_jsonl(self.sources, [a, b])
        FakeReader.calls = 0

    def tearDown(self):
        self.tmp.cleanup()

    def go(self, output, cache="cache", kind="suite", **kwargs):
        path = self.suite if kind == "suite" else self.sources
        return runner.run(path, kind, self.dir / output, IDENTITY, kwargs.pop("make", FakeReader),
                          "smoke_train_1_100", cache_dir=self.dir / cache, device_info={"device": "cpu"}, **kwargs)

    def test_source_pairs_are_asked_once_and_records_follow_the_contract(self):
        manifest = self.go("run")
        self.assertEqual((manifest["status"], manifest["items"], manifest["pairs"]), ("complete", 3, 5))
        self.assertEqual(FakeReader.calls, 5)  # 2 sources + 3 tests; the shared source is asked once
        lines = [json.loads(l) for l in (self.dir / "run/predictions.jsonl").read_text(encoding="utf8").splitlines()]
        self.assertEqual([l["status"] for l in lines], ["ALLOW", "DEFER", "REJECT"])
        for line in lines:
            self.assertEqual(line["schema"], "nir2_prediction")
            for field in ("source_em", "source_f1", "test_em", "test_f1", "source_correct", "test_correct",
                          "violation", "consistent", "degradation", "family", "position", "layers"):
                self.assertIn(field, line)
            self.assertEqual(line["source_prediction"]["text"], "Москва")
        self.assertEqual(lines[0]["source_prediction"]["cache_key"], lines[1]["source_prediction"]["cache_key"])

    def test_cache_is_reused_and_output_is_byte_identical(self):
        self.go("first")
        FakeReader.calls = 0
        never = lambda: self.fail("the model must not be loaded when every pair is cached")
        manifest = self.go("second", make=never)
        self.assertEqual(manifest["invocations"][0]["model_calls"], 0)
        self.assertEqual((self.dir / "first/predictions.jsonl").read_bytes(),
                         (self.dir / "second/predictions.jsonl").read_bytes())

    def test_resume_after_budget_stop_is_byte_identical(self):
        reference = self.go("reference", cache="cache_a")
        stopped = self.go("run", cache="cache_b", budget=StopAfter(1), chunk=2)
        self.assertEqual(stopped["status"], "partial")
        self.assertEqual(stopped["invocations"][0]["stopped_by"]["reason"], "time_budget")
        self.assertFalse((self.dir / "run/predictions.jsonl").exists())
        resumed = self.go("run", cache="cache_b", resume=True, chunk=2)
        self.assertEqual(resumed["status"], "complete")
        self.assertEqual(len(resumed["invocations"]), 2)
        self.assertEqual(resumed["predictions_sha256"], reference["predictions_sha256"])
        self.assertEqual(FakeReader.calls, 5 + 5)  # reference run + stopped/resumed run, no pair asked twice

    def test_crash_keeps_finished_chunks(self):
        with self.assertRaises(RuntimeError):
            self.go("run", make=lambda: FakeReader(fail_after=2), chunk=2)
        manifest = json.loads((self.dir / "run/run.json").read_text(encoding="utf8"))
        self.assertEqual((manifest["status"], manifest["pairs_cached"]), ("partial", 2))
        resumed = self.go("run", resume=True, chunk=2)
        self.assertEqual(resumed["status"], "complete")

    def test_run_guards(self):
        self.go("run")
        with self.assertRaises(runner.RunError):
            self.go("run")  # exists, no --resume
        write_jsonl(self.suite, [json.loads(l) for l in self.suite.read_text(encoding="utf8").splitlines()][:2])
        with self.assertRaises(runner.RunError):
            self.go("run", resume=True)  # another input
        with self.assertRaises(runner.RunError):
            self.go("fresh", resume=True)  # nothing to resume
        broken = self.dir / "broken.jsonl"
        write_jsonl(broken, [{"schema": "nir2_test", "test_id": "x"}])
        with self.assertRaises(runner.RunError):
            runner.run(broken, "suite", self.dir / "b", IDENTITY, FakeReader, "smoke_train_1_100",
                       cache_dir=self.dir / "cache")
        with self.assertRaises(runner.RunError):  # tests of another corpus
            runner.run(self.suite, "suite", self.dir / "c", IDENTITY, FakeReader, "xquad_ru",
                       cache_dir=self.dir / "cache")

    def test_sources_kind(self):
        manifest = self.go("run", kind="sources")
        lines = [json.loads(l) for l in (self.dir / "run/predictions.jsonl").read_text(encoding="utf8").splitlines()]
        self.assertEqual((manifest["items"], [l["id"] for l in lines]), (2, ["1", "2"]))
        self.assertTrue(all(l["source_correct"] and "test_prediction" not in l for l in lines))


class AdmissionTest(unittest.TestCase):
    def test_corpus_admission_follows_the_registry(self):
        self.assertTrue(runner.admitted("mbert_squad1", "sberquad_val_eval"))
        self.assertTrue(runner.admitted("mbert_tydiqa", "sberquad_val_eval"))
        self.assertFalse(runner.admitted("mbert_tydiqa", "xquad_ru"))
        self.assertFalse(runner.admitted("xlmr_large_sberquad", "sberquad_val_eval"))
        self.assertTrue(runner.admitted("xlmr_large_sberquad", "xquad_ru"))
        self.assertTrue(runner.admitted("rubert_sberquad", "smoke_train_1_100"))
        with self.assertRaises(runner.RunError):
            runner.admitted("mbert_squad1", "sberquad_train")


MBERT = (importlib.util.find_spec("torch") is not None and models.record_path("mbert_squad1").exists()
         and not models.verify_files("mbert_squad1"))


@unittest.skipUnless(MBERT, "mBERT not downloaded")
class CliTest(unittest.TestCase):
    def test_cli_run_on_three_pilot_sources_matches_the_pilot(self):
        from scripts import qa_pilot as pilot
        rows = [r for r in pilot.source_questions() if r["corpus"] == "sberquad"][:3]
        saved = [json.loads(l)["prediction"] for l in
                 (pilot.OUTPUT / "originals/sberquad.jsonl").read_text(encoding="utf8").splitlines()[:3]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sources.jsonl"
            write_jsonl(path, [{"id": r["source_id"], "context": r["context"], "question": r["question"],
                                "answers": {"text": r["gold"], "answer_start": [0] * len(r["gold"])}} for r in rows])
            import torch
            command = [sys.executable, str(ROOT / "scripts/nir2_run.py"), "--model", "mbert_squad1", "--kind", "sources",
                       "--corpus", "smoke_train_1_100", "--input", str(path), "--output", str(Path(tmp) / "run"),
                       "--cache-dir", str(Path(tmp) / "cache"),
                       "--device", "cuda" if torch.cuda.is_available() else "cpu"]
            done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            lines = [json.loads(l) for l in (Path(tmp) / "run/predictions.jsonl").read_text(encoding="utf8").splitlines()]
            manifest = json.loads((Path(tmp) / "run/run.json").read_text(encoding="utf8"))
        self.assertEqual([(l["source_prediction"]["text"], l["source_prediction"]["start"]) for l in lines],
                         [(s["text"], s["start"]) for s in saved])
        self.assertEqual(manifest["status"], "complete")
        self.assertIn(manifest["invocations"][0]["device"]["device"], ("cuda", "cpu"))
        self.assertEqual(manifest["fingerprint"]["model"]["revision"], models.MODELS["mbert_squad1"]["revision"])

    def test_cli_refuses_unadmitted_corpus(self):
        done = subprocess.run([sys.executable, str(ROOT / "scripts/nir2_run.py"), "--model", "xlmr_large_sberquad",
                               "--kind", "sources", "--corpus", "sberquad_val_eval", "--input", "x.jsonl",
                               "--output", "y"], capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("not admitted", done.stderr)


if __name__ == "__main__":
    unittest.main()
