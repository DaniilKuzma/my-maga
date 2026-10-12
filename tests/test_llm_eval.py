"""The check on an LLM without the GPU (PLAN_SECOND_REVIEW.md, Задача 14; research/llm_protocol.md): the postprocessing
and the place of an answer (§3), the cache and the continuation of a stopped run (§11), the oracle with outside_text
(§4), the rule of the install (§2), the repeatability of dev (§9) and the refusal to read the evaluation corpora before
the protocol is registered. The generator is a fake: no model is loaded."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from nir4 import llm
from scripts import llm_eval

FACTS = {"name": "fake", "hf_id": "fake/model", "revision": "0" * 40, "quantization": "nf4",
         "chat_template_sha256": "t" * 64, "eos_token_id": [1, 2], "min_free_mib_before_load": 7680}


class FakeGenerator:
    """Answers the first five words of the context (or a fixed raw text); counts its calls; may fail at a call."""

    def __init__(self, raw=None, fail_at=None, drift=False):
        self.calls, self.raw, self.fail_at, self.drift = 0, raw, fail_at, drift

    def generate(self, context, question):
        self.calls += 1
        if self.fail_at is not None and self.calls == self.fail_at:
            raise KeyboardInterrupt
        raw = self.raw if self.raw is not None else " ".join(context.split()[:5]) + "\n"
        if self.drift and self.calls % 7 == 0:
            raw += " "
        return {"raw": raw, "new_tokens": 6, "prompt_tokens": 40 + len(context) // 4, "stopped": "newline"}

    def device_info(self):
        return {"device": "fake", "peak_vram_mib": 100}


class PostprocessTest(unittest.TestCase):
    def test_steps(self):
        self.assertEqual(llm.postprocess("в 1884 году\nПояснение"), ("в 1884 году", {
            "newline": True, "quotes": False, "dot": False, "refusal": False}))
        self.assertEqual(llm.postprocess("  «Война и мир».  ")[0], "Война и мир")
        text, flags = llm.postprocess("«Война и мир»")
        self.assertEqual(text, "Война и мир")
        self.assertTrue(flags["quotes"])
        self.assertEqual(llm.postprocess("Москва.")[0], "Москва")
        self.assertEqual(llm.postprocess("и так далее...")[0], "и так далее...")
        self.assertEqual(llm.postprocess("и так далее…")[0], "и так далее…")
        self.assertEqual(llm.postprocess("в 1884 г.")[0], "в 1884 г")
        self.assertEqual(llm.postprocess("\r\nтекст"), ("", {"newline": True, "quotes": False, "dot": False,
                                                           "refusal": False}))

    def test_refusals(self):
        for raw in ("Нет ответа.", "Ответа нет", "В тексте нет ответа на этот вопрос.", "Неизвестно",
                    "«Не указано»", "Текст не содержит такой информации"):
            text, flags = llm.postprocess(raw)
            self.assertEqual(text, "", raw)
            self.assertTrue(flags["refusal"], raw)
        self.assertEqual(llm.postprocess("нет")[0], "нет")  # a short answer «нет» is not a refusal
        self.assertEqual(llm.postprocess("Нетрудно")[0], "Нетрудно")

    def test_locate(self):
        context = "В 1884 году Москва. москва"
        self.assertEqual(llm.locate(context, "москва"), {"start": 12, "end": 18, "verbatim": True})
        self.assertEqual(llm.locate(context, "МОСКВА"), {"start": 12, "end": 18, "verbatim": False})
        self.assertEqual(llm.locate(context, "Петербург"), {"start": -1, "end": -1, "verbatim": False})
        self.assertEqual(llm.locate(context, ""), {"start": -1, "end": -1, "verbatim": False})

    def test_messages(self):
        system, user = llm.messages("Текст {question}", "Вопрос?")
        self.assertEqual(system["content"], llm.SYSTEM)
        self.assertEqual(user["content"].count("Текст {question}"), 1)  # fields are put in as they are
        self.assertTrue(user["content"].startswith("Текст:\nТекст {question}\n\nВопрос: Вопрос?\n\n"))


class CacheTest(unittest.TestCase):
    def test_resume_and_key(self):
        pairs = [(f"контекст номер {i} с ответом", f"вопрос {i}") for i in range(7)] + [("контекст номер 0 с ответом",
                                                                                         "вопрос 0")]
        with tempfile.TemporaryDirectory() as tmp:
            cache = llm.Cache(FACTS, tmp)
            broken = FakeGenerator(fail_at=6)
            with self.assertRaises(KeyboardInterrupt):
                llm.run(pairs, cache, lambda: broken, chunk=2)
            self.assertEqual(len(llm.Cache(FACTS, tmp).entries), 5)  # every answer before the stop is kept
            again = FakeGenerator()
            stats = llm.run(pairs, llm.Cache(FACTS, tmp), lambda: again, chunk=2)
            self.assertEqual((stats["pairs"], stats["cached_before"], stats["model_calls"], again.calls), (7, 5, 2, 2))
            self.assertTrue(stats["complete"])
            idle = FakeGenerator()
            stats = llm.run(pairs, llm.Cache(FACTS, tmp), lambda: idle)
            self.assertEqual((stats["model_calls"], idle.calls), (0, 0))  # no load when all is cached
            other = llm.Cache(dict(FACTS, chat_template_sha256="u" * 64), tmp)
            self.assertEqual(other.entries, {})  # other settings — other directory and keys
            self.assertNotEqual(other.key(*pairs[0]), llm.Cache(FACTS, tmp).key(*pairs[0]))

    def test_settings_hold_the_request(self):
        base = llm.settings_sha256(FACTS)
        with mock.patch.object(llm, "SYSTEM", llm.SYSTEM + " "):
            self.assertNotEqual(llm.settings_sha256(FACTS), base)
        with mock.patch.object(llm, "GENERATION", dict(llm.GENERATION, repetition_penalty=1.05)):
            self.assertNotEqual(llm.settings_sha256(FACTS), base)
        self.assertEqual(llm.GENERATION["repetition_penalty"], 1.0)
        self.assertEqual(llm.GENERATION["requests_per_pass"], 1)


def item(test_id="t1", context="Он родился в 1884 году в Москве.", new="В 1884 году он родился в Москве.",
         golds=("в 1884 году",), start=0):
    mapped = [{"text": g, "start": new.lower().find(g.lower()), "end": new.lower().find(g.lower()) + len(g),
               "source_answer_index": i, "source_text": g, "source_start": context.find(g)}
              for i, g in enumerate(golds)]
    return {"test_id": test_id, "corpus": "c", "context_cluster": "k" + test_id, "question": "Когда?",
            "source": {"context": context, "question": "Когда?", "answers": {"text": list(golds),
                                                                              "answer_start": [context.find(golds[0])]}},
            "new_context": new, "mapped_answers": mapped, "status": "ALLOW", "layers": ["ALLOW", "B"],
            "primary": {"family": "time_group_move", "position": "sentence_start",
                        "group": {"start": 13, "end": 24}},
            "certificate": {"character_map": {"runs": [{"source_start": 0, "source_end": len(context),
                                                         "target_start": 0}]}}}


class OracleTest(unittest.TestCase):
    def records(self, source_raw, test_raw):
        it = item()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(llm_eval, "allow_items", return_value=[it]):
            cache = llm.Cache(FACTS, tmp)
            entry = {"new_tokens": 3, "prompt_tokens": 50, "stopped": "eos"}
            cache.add([{"key": cache.key(it["source"]["context"], it["question"]), "raw": source_raw, **entry},
                       {"key": cache.key(it["new_context"], it["question"]), "raw": test_raw, **entry}])
            return llm_eval.llm_records("c", cache, "fake")[0]

    def test_types(self):
        record = self.records("в 1884 году", "Петербург")
        self.assertTrue(record["violation"])
        self.assertEqual((record["divergence_llm"], record["divergence"]), ("outside_text", "wrong_span"))
        record = self.records("в 1884 году", "Нет ответа.")
        self.assertEqual(record["divergence_llm"], "empty")
        self.assertTrue(record["test_prediction"]["flags"]["refusal"])
        record = self.records("в 1884 году", "Москве")
        self.assertEqual(record["divergence_llm"], "wrong_span")
        record = self.records("в 1884 году", "1884")  # overlaps the gold, other text
        self.assertEqual(record["divergence_llm"], "boundary_shift")
        self.assertEqual(record["test_prediction"]["start"], 2)
        record = self.records("«В 1884 году».", "в 1884 году")
        self.assertIsNone(record["divergence_llm"])
        self.assertTrue(record["consistent"])

    def test_missing_answer_stops(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(llm_eval, "allow_items", return_value=[item()]):
            with self.assertRaises(llm_eval.EvalError):
                llm_eval.llm_records("c", llm.Cache(FACTS, tmp), "fake")


class InstallTest(unittest.TestCase):
    def test_rule(self):
        before = {"torch": "2.14.0+cu130", "numpy": "2.3.5"}
        wanted = {"bitsandbytes": "0.50.2", "accelerate": "1.15.0", "psutil": "7.2.2"}
        self.assertEqual(llm_eval.install_problems(before, dict(wanted), {**before, **wanted}, wanted), [])
        problems = llm_eval.install_problems(before, {**wanted, "numpy": "2.4.0"}, None, wanted)
        self.assertTrue(any("numpy" in p for p in problems))
        problems = llm_eval.install_problems(before, {**wanted, "triton": "3.0"}, None, wanted)
        self.assertTrue(any("triton" in p for p in problems))
        problems = llm_eval.install_problems(before, wanted, {**wanted, "torch": "2.15.0", "numpy": "2.3.5"}, wanted)
        self.assertTrue(any("former" in p for p in problems))

    def test_parse(self):
        self.assertEqual(llm_eval.would_install("x\nWould install accelerate-1.15.0 bitsandbytes-0.50.2 psutil-7.2.2\n"),
                         {"accelerate": "1.15.0", "bitsandbytes": "0.50.2", "psutil": "7.2.2"})
        self.assertEqual(llm_eval.pins(llm_eval.REQUIREMENTS),
                         {"bitsandbytes": "0.50.2", "accelerate": "1.15.0", "psutil": "7.2.2"})


class DevTest(unittest.TestCase):
    def run_dev(self, make):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(llm_eval, "DEV", Path(tmp) / "dev.json"), \
                mock.patch.object(llm, "record", return_value=FACTS):
            if not (llm_eval.ROOT / llm_eval.DEV_INPUT[0]).exists():
                self.skipTest("нет data/sberquad_val_dev.jsonl")
            document = llm_eval.dev(rows=20, passes=2, make_generator=make)
            self.assertEqual(json.loads((Path(tmp) / "dev.json").read_text(encoding="utf-8")), document)
            return document

    def test_repeatable(self):
        document = self.run_dev(FakeGenerator)
        self.assertEqual(document["repeatability"], {"passes": 2, "equal_byte_for_byte": 20, "of": 20,
                                                     "differing_ids": []})
        self.assertEqual(document["format"]["questions"], 20)
        self.assertEqual(document["format"]["step_newline"], 20)
        self.assertNotIn("raw", json.dumps(document["format"]))

    def test_difference_is_found(self):
        passes = iter([FakeGenerator(), FakeGenerator(drift=True)])
        document = self.run_dev(lambda: next(passes))
        self.assertEqual(document["repeatability"]["equal_byte_for_byte"], 18)  # calls 7 and 14 drift
        self.assertEqual(len(document["repeatability"]["differing_ids"]), 2)


class RegistrationTest(unittest.TestCase):
    def test_evaluation_corpora_wait_for_the_protocol(self):
        from scripts import review2
        with mock.patch.object(review2, "last_entry", return_value=None):
            with self.assertRaises(llm_eval.EvalError):
                llm_eval.run_kind("sources", make_generator=FakeGenerator)
            with self.assertRaises(llm_eval.EvalError):
                llm_eval.analysis(write_predictions=False)
        stale = {"kind": "protocol_addendum", "key": "llm_protocol", "files_sha256": {llm_eval.PROTOCOL: "0" * 64}}
        with mock.patch.object(review2, "last_entry", return_value=stale):
            with self.assertRaises(llm_eval.EvalError):
                llm_eval.registered()

    def test_ea_rule(self):
        runs = {"invocations": [{"corpus": "sberquad_val_eval", "seconds": 4000},
                                {"corpus": "xquad_ru", "seconds": 1500, "load_seconds": 0}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runs.json"
            path.write_text(json.dumps(runs), encoding="utf-8")
            with mock.patch.object(llm_eval, "RUNS", path):
                with self.assertRaises(llm_eval.EvalError):
                    llm_eval.corpora(True)
                runs["invocations"][0]["seconds"] = 3000
                path.write_text(json.dumps(runs), encoding="utf-8")
                self.assertEqual(llm_eval.corpora(True), llm_eval.MAIN + (llm_eval.E_A,))
        self.assertEqual(llm_eval.corpora(False), llm_eval.MAIN)


if __name__ == "__main__":
    unittest.main()
