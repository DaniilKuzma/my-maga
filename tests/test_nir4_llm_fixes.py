"""The LLM in the complex after the third review (THIRD_REVIEW.md, finding 5; PLAN_NIR4_FINISH.md, Задача 4, item 4).

scripts/nir4.py turns an error of the model into one line and code 1, and a request that is too long names its
question; a model of the user is generative by its kind, not by a substring of the name; the chat template is hashed
as the Generator reads it (chat_template.jinja before tokenizer_config.json), the record of the LLM and the key of its
cache do not change; the estimate of the video memory of an NF4 model is calibrated by the LLM of the registry; the
form gives the reader back when the model becomes extractive; a run of the LLM of the registry on an evaluation corpus
is marked out of the protocol of the LLM. No GPU, no weights.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import warnings

from nir4 import llm, registry, settings
from tests.test_nir4_custom import call
from tests.test_nir4_llm_complex import LLM_DEMO, FakeGenerator, Sandbox

KEY_PREFIX = "57269b8e"  # the key of the cache of raw answers of the second review (nir4.llm.settings_sha256)


class TooLong(FakeGenerator):
    def generate(self, context, question):
        raise llm.LLMError(f"запрос длиннее {llm.MAX_PROMPT_TOKENS} токенов (9000)")


class NoCuda:
    def __init__(self, *args, **kwargs):
        raise llm.LLMError("CUDA недоступна: GPU обязателен")


class CommandLineTest(Sandbox):
    def run_cli(self, generator):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "llm.json"
            path.write_text(json.dumps({**LLM_DEMO, "kind": "single_step"}), encoding="utf-8")
            with mock.patch.object(llm, "Generator", generator), warnings.catch_warnings():
                warnings.simplefilter("ignore")  # a CUDA build of torch warns on a computer without NVIDIA
                return call(["run", str(path), "--until", "test", "--root", temp], Path(temp))

    def test_an_error_of_the_model_is_one_line(self):
        code, out, err = self.run_cli(NoCuda)
        self.assertEqual((code, err.strip()), (1, "CUDA недоступна: GPU обязателен"))

    def test_a_request_too_long_names_its_question(self):
        code, out, err = self.run_cli(TooLong)
        ids = {str(r["id"]) for r in registry.rows_of("demo")}
        self.assertEqual(code, 1)
        self.assertEqual(len(err.strip().splitlines()), 1, err)
        self.assertRegex(err, r"^вопрос \S+: запрос длиннее 8192 токенов \(9000\)")
        self.assertIn(err.split()[1].rstrip(":"), ids)


class KindTest(unittest.TestCase):
    def test_an_extractive_model_with_gen_in_its_name(self):
        extractive = {"hf_id": "someone/qa__gen-model", "revision": "0" * 40, "abstains": False}
        generative = {"kind": "generative", "hf_id": "someone/qa__gen-model", "revision": "0" * 40,
                      "quantization": "nf4"}
        self.assertFalse(registry.generative(registry.custom_name(extractive)))
        self.assertTrue(registry.generative(registry.custom_name(generative)))
        s = settings.normalize({**LLM_DEMO, "model": "custom", "custom_model": extractive, "strategies": ["S3"],
                                "reader": "nir3"})
        self.assertEqual((s["reader"], s["strategies"]), ("nir3", ["S3"]))
        self.assertTrue(registry.generative(registry.LLM))
        self.assertFalse(registry.generative("custom__someone__qa@0123456789ab"))


class ChatTemplateTest(unittest.TestCase):
    def test_as_the_generator_reads_it(self):
        from tokenizers import Tokenizer, models
        from transformers import AutoTokenizer
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            Tokenizer(models.WordLevel({"a": 0, "<unk>": 1}, unk_token="<unk>")).save(str(directory / "tokenizer.json"))
            config = {"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "<unk>", "chat_template": "CONFIG"}
            (directory / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
            self.assertEqual(registry.chat_template(directory), "CONFIG")
            self.assertEqual(AutoTokenizer.from_pretrained(directory).chat_template, "CONFIG")
            (directory / "chat_template.jinja").write_text("JINJA", encoding="utf-8")
            self.assertEqual(AutoTokenizer.from_pretrained(directory).chat_template, "JINJA")
            self.assertEqual(registry.chat_template(directory), "JINJA")

    def test_the_record_and_the_key_do_not_change(self):
        facts = llm.record()
        self.assertTrue(llm.settings_sha256(facts).startswith(KEY_PREFIX))
        self.assertEqual(facts["chat_template_sha256"],
                         "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f")


class MemoryTest(unittest.TestCase):
    def test_nf4_is_calibrated_by_the_llm_of_the_registry(self):
        facts = llm.record()
        estimate = registry.weights_mib(facts["files"]) * registry.nf4_share() + registry.LOAD_OVERHEAD_MIB
        self.assertGreaterEqual(round(estimate), facts["min_free_mib_before_load"])
        self.assertEqual(facts["min_free_mib_before_load"], 7680)


class FormTest(unittest.TestCase):
    def test_the_reader_comes_back(self):
        """The form put the reader llm for the LLM; the model changed to an extractive one gives the default reader back."""
        from starlette.datastructures import ImmutableMultiDict
        from nir4.web import runs
        llm_form = ImmutableMultiDict({"name": "f", "model": registry.LLM, "corpus": "demo",
                                       "reader": settings.DEFAULTS["reader"]})
        self.assertEqual(runs.parse(llm_form)["reader"], "llm")
        back = ImmutableMultiDict({"name": "f", "model": "mbert_squad1", "corpus": "demo", "reader": "llm"})
        self.assertEqual(runs.parse(back)["reader"], settings.DEFAULTS["reader"])


class OutOfProtocolTest(unittest.TestCase):
    def test_the_llm_of_the_registry_on_an_evaluation_corpus(self):
        from nir4 import report
        from nir4.web import results
        for corpus in ("sberquad_val_eval", "xquad_ru", "sberquad_train_free"):
            s = settings.normalize({**LLM_DEMO, "corpus": corpus})
            self.assertEqual(registry.out_of_protocol(s), registry.LLM_OUT_OF_PROTOCOL)
            self.assertEqual(report.protocol_mark(s), {"protocol": False, "protocol_note": registry.LLM_OUT_OF_PROTOCOL})
            with tempfile.TemporaryDirectory() as temp:
                summary = results.run_summary("runs/x", s, temp)
            self.assertEqual((summary["protocol_note"], summary["llm_note"]), (registry.LLM_OUT_OF_PROTOCOL, True))
        for corpus in ("demo", "sberquad_val_dev"):
            self.assertIsNone(registry.out_of_protocol(settings.normalize({**LLM_DEMO, "corpus": corpus})))
        self.assertIsNone(registry.out_of_protocol(settings.normalize(
            {**LLM_DEMO, "model": "mbert_squad1", "corpus": "sberquad_val_eval", "strategies": ["S1"]})))
        self.assertIn("research/llm_protocol.md §5", registry.LLM_OUT_OF_PROTOCOL)


if __name__ == "__main__":
    unittest.main()
