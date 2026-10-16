"""NIR-2 models (PLAN_NIR2.md, Задача 3): registry, answer choice, device rule, adapter on synthetic text and on
three saved predictions of the NIR-1 pilot. Model tests run only when requirements-qa.txt is installed and the
pinned files are downloaded (python scripts/nir2_models.py download).
"""
import importlib.util
import json
import re
import unittest
from unittest import mock

from nir2 import models
from scripts.audit_sberquad import digest
from tests import needs

HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None


def ready(name):
    # the weights lie in .cache/, which a clone does not have: missing files are a skip, not FileNotFoundError
    return (HAS_TORCH and models.record_path(name).exists() and not needs.missing(*needs.weights(name))
            and not models.verify_files(name))


class ChooseTest(unittest.TestCase):
    def test_span_wins_over_lower_null_score(self):
        self.assertEqual(models.choose((3, 9, 7.5), 2.0, abstains=True),
                         {"start": 3, "end": 9, "score": 7.5, "empty": False})

    def test_abstaining_model_returns_empty_when_null_is_higher(self):
        answer = models.choose((3, 9, 1.0), 4.25, abstains=True)
        self.assertEqual((answer["start"], answer["end"], answer["empty"], answer["score"]), (-1, -1, True, 4.25))

    def test_model_without_abstention_never_abstains(self):
        self.assertFalse(models.choose((3, 9, 1.0), 40.0, abstains=False)["empty"])
        self.assertTrue(models.choose(None, None, abstains=False)["empty"])

    def test_threshold_is_part_of_the_cache_key(self):
        self.assertEqual(models.settings_sha256(), digest(json.dumps(models.SETTINGS, ensure_ascii=False,
                                                                     sort_keys=True, separators=(",", ":"))))
        self.assertIn("null_threshold", models.SETTINGS)


class RegistryTest(unittest.TestCase):
    def test_three_to_five_pinned_models(self):
        self.assertTrue(3 <= len(models.MODELS) <= 5)
        for name, spec in models.MODELS.items():
            self.assertRegex(spec["revision"], r"^[0-9a-f]{40}$", name)
            self.assertIn("config.json", spec["files"])
            self.assertTrue(any(f in spec["files"] for f in ("model.safetensors", "pytorch_model.bin")), name)
            self.assertTrue(spec["license"] and spec["finetuning_data"] and spec["may_have_seen"], name)

    def test_plan_criteria_are_covered(self):
        specs = models.MODELS.values()
        self.assertTrue(any("SberQuAD" in s["finetuning_data"] for s in specs))                    # (a)
        self.assertTrue(any("SQuAD v1.1" in s["finetuning_data"] and not s["abstains"] for s in specs))  # (b)
        self.assertTrue(any(s["abstains"] and "SQuAD 2.0" in s["finetuning_data"] for s in specs))  # (c)

    def test_sberquad_metrics_rule(self):
        """research/NIR2.md §9.1: without SberQuAD in fine-tuning -> admitted; with SberQuAD -> admitted only if the
        recorded evidence says so; every SberQuAD-trained model has its evidence written down."""
        for name, spec in {**models.MODELS, **models.DIAGNOSTIC}.items():
            evidence = spec["sberquad_evidence"]
            self.assertTrue(evidence["card_config_script"] and evidence["decision"], name)
            if not spec["sberquad_splits_trained"]:
                self.assertEqual(spec["sberquad_metrics"], name in models.MODELS, name)
            else:
                self.assertEqual(spec["sberquad_metrics"], evidence["decision"].startswith("admitted"), name)
                self.assertIn("membership_check", evidence, name)

    def test_russian_qa_model_on_the_main_corpus(self):
        """User goal 27.09.2026: at least one model trained on Russian QA enters the SberQuAD metrics."""
        self.assertTrue(any(s["sberquad_metrics"] and "Russian" in s["finetuning_data"]
                            for s in models.MODELS.values()))

    def test_admission_fields(self):
        for name, spec in {**models.MODELS, **models.DIAGNOSTIC}.items():
            self.assertIsInstance(spec["xquad_metrics"], bool, name)
            for corpus, hashes in spec["excluded_contexts"].items():
                self.assertIn(corpus, ("sberquad_val_eval", "sberquad_val_dev", "xquad_ru"))
                self.assertTrue(all(re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes), name)
            if "XQuAD" in spec["finetuning_data"].split("(")[0] or "fine-tuned on XQuAD" in spec["finetuning_data"]:
                self.assertFalse(spec["xquad_metrics"], name)
        self.assertFalse(set(models.MODELS) & set(models.DIAGNOSTIC))


class DeviceTest(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_cuda_is_required_unless_cpu_is_asked(self):
        with mock.patch("torch.cuda.is_available", return_value=False):
            with self.assertRaises(SystemExit):
                models.pick_device("cuda")
            self.assertEqual(models.pick_device("cpu"), "cpu")
        with self.assertRaises(SystemExit):
            models.pick_device("mps")


class RecordTest(unittest.TestCase):
    def test_records_match_registry_and_files(self):
        for name, spec in {**models.MODELS, **models.DIAGNOSTIC}.items():
            path = models.record_path(name)
            if not path.exists():
                continue
            record = json.loads(path.read_text(encoding="utf8"))
            self.assertEqual((record["hf_id"], record["revision"]), (spec["hf_id"], spec["revision"]))
            self.assertEqual(sorted(record["files"]), sorted(spec["files"]))
            for field in ("sberquad_metrics", "xquad_metrics", "excluded_contexts", "sberquad_evidence", "license"):
                self.assertEqual(record[field], spec[field], (name, field))
            self.assertEqual(record["diagnostic_only"], name in models.DIAGNOSTIC)
            if models.model_dir(name).exists():
                self.assertEqual(models.verify_files(name), [], name)


SYNTHETIC = ("Александр Пушкин родился 6 июня 1799 года в Москве. В 1811 году он поступил в Царскосельский "
             "лицей, который окончил в 1817 году.")


class SyntheticAdapterTest(unittest.TestCase):
    """Every model on CPU: offsets are consistent and a trivial answer is found."""

    def check(self, name, device):
        reader = models.Reader(name, device)
        answers = reader.predict([(SYNTHETIC, "В каком году родился Пушкин?"),
                                  (SYNTHETIC, "Куда поступил Пушкин в 1811 году?"),
                                  ("Короткий текст.", "Кто написал «Войну и мир»?")])
        for answer in answers:
            self.assertEqual(set(answer), {"text", "start", "end", "score", "empty"})
            if answer["empty"]:
                self.assertEqual((answer["text"], answer["start"], answer["end"]), ("", -1, -1))
        self.assertIn("1799", answers[0]["text"])
        self.assertIn("лицей", answers[1]["text"].lower())
        for answer, context in zip(answers[:2], (SYNTHETIC, SYNTHETIC)):
            self.assertEqual(context[answer["start"]:answer["end"]], answer["text"])
        if not models.MODELS[name]["abstains"]:
            self.assertFalse(any(a["empty"] for a in answers))

    def test_all_models_cpu(self):
        names = [name for name in models.MODELS if ready(name)]
        if not names:  # no weights in .cache/: a skip with the command, not a green test without an assertion
            self.skipTest(needs.reason(*(p for name in models.MODELS for p in needs.weights(name)))
                          or "torch / transformers not installed")  # FOURTH_REVIEW.md, Т2
        for name in names:
            with self.subTest(model=name):
                self.check(name, "cpu")

    @needs.cuda
    def test_all_models_gpu(self):
        for name in models.MODELS:
            if ready(name):
                with self.subTest(model=name):
                    self.check(name, "cuda")


@unittest.skipUnless(ready("xlmr_large_squad2") and ready("xlmr_large_sberquad"),
                     needs.reason(*needs.weights("xlmr_large_squad2"), *needs.weights("xlmr_large_sberquad"))
                     or "XLM-R models not downloaded")
class ConvertedTokenizerTest(unittest.TestCase):
    """deepset ships only sentencepiece.bpe.model; the converted fast tokenizer must equal the tokenizer.json of
    the other XLM-R large model (same vocabulary), despite the transformers regex warning."""

    def test_same_ids_and_offsets(self):
        from transformers import AutoTokenizer
        converted = AutoTokenizer.from_pretrained(models.model_dir("xlmr_large_squad2"))
        reference = AutoTokenizer.from_pretrained(models.model_dir("xlmr_large_sberquad"))
        for text in (SYNTHETIC, "«Война и мир» — роман Л. Н. Толстого (1863–1869 гг.), т. е. эпопея.",
                     "В 1900 году Макс Планк установил… 3,14; ёж, Ёлка!"):
            a = converted(text, return_offsets_mapping=True)
            b = reference(text, return_offsets_mapping=True)
            self.assertEqual(a["input_ids"], b["input_ids"])
            self.assertEqual(a["offset_mapping"], b["offset_mapping"])


@unittest.skipUnless(ready("mbert_squad1"), needs.reason(*needs.weights("mbert_squad1")) or "mBERT not downloaded")
class PilotReproductionTest(unittest.TestCase):
    """The adapter with the pilot's settings reproduces three saved pilot predictions (spans, not logits)."""

    @classmethod
    def setUpClass(cls):
        from scripts import qa_pilot as pilot
        rows = [r for r in pilot.source_questions() if r["corpus"] == "sberquad"][:3]
        saved = [json.loads(line) for line in
                 (pilot.OUTPUT / "originals/sberquad.jsonl").read_text(encoding="utf8").splitlines()[:3]]
        for row, line in zip(rows, saved):
            assert line["key"] == pilot.pair_key(row["context"], row["question"])
        cls.pairs = [(r["context"], r["question"]) for r in rows]
        cls.saved = [line["prediction"] for line in saved]

    def check(self, device):
        answers = models.Reader("mbert_squad1", device).predict(self.pairs)
        for answer, saved in zip(answers, self.saved):
            self.assertEqual((answer["text"], answer["start"]), (saved["text"], saved["start"]))
            self.assertAlmostEqual(answer["score"], saved["score"], delta=0.01)

    def test_cpu(self):
        self.check("cpu")

    @needs.cuda
    def test_gpu(self):
        self.check("cuda")


if __name__ == "__main__":
    unittest.main()
