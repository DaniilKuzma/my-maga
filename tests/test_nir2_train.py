"""Control model of the NIR-2 extension (PLAN_NIR2.md, block 6, Задача 21): training examples, the training
manifest, the registry and the addenda."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from nir2 import extension, models
from scripts import nir2_models
from scripts import nir2_protocol as protocol
from scripts import nir2_train as train
from scripts.audit_sberquad import digest

ROOT = train.ROOT


def row(context, text, start, question="Что?"):
    return {"id": "1", "context": context, "question": question, "answers": {"text": [text], "answer_start": [start]}}


class AlignmentTest(unittest.TestCase):
    def test_the_four_steps_of_the_protocol(self):
        context = "Москва — столица. В Москве живёт москва."
        self.assertEqual(train.align(row(context, "Москва", 0)), (0, 6, "offset"))
        self.assertEqual(train.align(row(context, "Москв", 21)), (20, 25, "nearest_exact"))
        self.assertEqual(train.align(row(context, "Москва", 3)), (0, 6, "nearest_exact"))
        self.assertEqual(train.align(row(context, "МОСКВА", 30)), (33, 39, "nearest_case_insensitive"))
        self.assertEqual(train.align(row(context, "Петербург", 0)), (None, None, "left_out"))
        self.assertEqual(train.align(row(context, "", 0)), (None, None, "left_out"))

    def test_ties_go_to_the_earlier_occurrence(self):
        self.assertEqual(train.align(row("аб  аб", "аб", 2)), (0, 2, "nearest_exact"))

    def test_fold_keeps_the_length(self):
        for text in ("İstanbul", "Straße", "ЁЛКА"):
            self.assertEqual(len(train.fold(text)), len(text))
        self.assertEqual(train.fold("ЁЛКА Ok"), "ёлка ok")


class LabelsTest(unittest.TestCase):
    #            CLS  q    SEP  c0      c1      c2       SEP
    SEQUENCE = [None, 0, None, 1, 1, 1, None]
    OFFSETS = [(0, 0), (0, 3), (0, 0), (0, 6), (6, 14), (14, 20), (0, 0)]

    def test_answer_inside_the_window(self):
        self.assertEqual(train.labels(self.SEQUENCE, self.OFFSETS, 7, 14), (4, 4))
        self.assertEqual(train.labels(self.SEQUENCE, self.OFFSETS, 0, 20), (3, 5))
        self.assertEqual(train.labels(self.SEQUENCE, self.OFFSETS, 8, 16), (4, 5))

    def test_answer_outside_or_cut_goes_to_cls(self):
        self.assertEqual(train.labels(self.SEQUENCE, self.OFFSETS, 18, 25), (0, 0))
        self.assertEqual(train.labels([None, 0, None, 1, 1, None], self.OFFSETS[:5] + [(0, 0)], 15, 18), (0, 0))


class ScheduleTest(unittest.TestCase):
    def test_schedule_of_the_frozen_settings(self):
        self.assertEqual(train.schedule(21863), {"micro_batches_per_epoch": 2733, "steps_per_epoch": 1367,
                                                 "optimizer_steps": 2734, "warmup_steps": 274})

    def test_divergence_rule(self):
        self.assertIsNone(train.divergence([6.0] * 10 + [3.0] * 80 + [1.0] * 10))
        self.assertIn("not lower", train.divergence([2.0] * 50 + [2.0] * 50))
        self.assertEqual(train.divergence([5.0, math.nan, 1.0]), "non-finite loss")

    def test_variants_follow_the_protocol(self):
        main, fallback = train.variant(), train.variant(fallback=True)
        self.assertEqual((main["name"], main["pair"], main["base_model"], main["revision"]),
                         ("mdeberta_ctrl", "mdeberta_squad2", "microsoft/mdeberta-v3-base",
                          extension.TRAINING["revision"]))
        self.assertEqual(main["pinned_sha256"], extension.TRAINING["weights_sha256"])
        self.assertEqual((fallback["name"], fallback["pair"], fallback["base_model"]),
                         ("xlmr_base_ctrl", "xlmr_base_squad2", "FacebookAI/xlm-roberta-base"))
        self.assertTrue(set(main["pinned_sha256"]) <= set(main["files"]))


@unittest.skipUnless((models.model_dir("mdeberta_squad2") / "tokenizer.json").exists(), "mdeberta tokenizer not cached")
class WindowsTest(unittest.TestCase):
    """The tokenizer of mdeberta_squad2 has the vocabulary of the base model."""

    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tokenizer = AutoTokenizer.from_pretrained(models.model_dir("mdeberta_squad2"))

    def test_labels_point_at_the_answer(self):
        filler = " ".join(f"слово{i}" for i in range(600))
        rows = [row("Столица России — Москва, крупнейший город.", "Москва", 17),
                row("Начало. Ответ: Казань. " + filler, "Казань", 15),
                row(filler + " Ответ: Казань. " + filler, "Казань", len(filler) + 8),
                row("Текст без ответа.", "Самара", 0)]
        features, accounting = train.windows(rows, self.tokenizer)
        self.assertEqual(accounting["alignment"], {"offset": 3, "nearest_exact": 0, "nearest_case_insensitive": 0,
                                                   "left_out": 1})
        self.assertEqual(accounting["trained_questions"], 3)
        self.assertEqual((accounting["windows"], accounting["windows_with_answer"]), (5, 2))
        # the answer of the third question lies beyond the windows of the installed tokenizer (see below)
        self.assertEqual(accounting["questions_without_an_answer_window"], 1)
        encoded = self.tokenizer([r["question"] for r in rows[:3]], [r["context"] for r in rows[:3]],
                                 truncation="only_second", max_length=384, stride=128, return_overflowing_tokens=True,
                                 return_offsets_mapping=True, padding="max_length")
        for window, owner in enumerate(encoded["overflow_to_sample_mapping"]):
            start, end = features["start_positions"][window], features["end_positions"][window]
            self.assertEqual(len(features["input_ids"][window]), 384)
            if start:
                offsets = encoded["offset_mapping"][window]
                self.assertEqual(rows[owner]["context"][offsets[start][0]:offsets[end][1]].strip(),
                                 rows[owner]["answers"]["text"][0])
            else:
                self.assertEqual(end, 0)

    def test_installed_tokenizer_gives_one_overflow_window(self):
        """tokenizers 0.23.2 returns a single overflow window for a long context, so the windows of the adapter
        (nir2/models.py::Reader) and of training cover about max_length context tokens; the rest of a long context
        is not seen (research/NIR2.md, Задача 21). A change of this behaviour changes the adapter's results."""
        context = " ".join(f"слово{i}" for i in range(800))
        encoded = self.tokenizer(["Что?"], [context], truncation="only_second", max_length=384, stride=128,
                                 return_overflowing_tokens=True, return_offsets_mapping=True)
        self.assertEqual(len(encoded["input_ids"]), 2)
        covered = max(o[1] for w in range(2) for o, s in zip(encoded["offset_mapping"][w], encoded.sequence_ids(w))
                      if s == 1)
        self.assertLess(covered, len(context) // 3)


class RegistryTest(unittest.TestCase):
    def test_the_control_model_is_registered_apart_from_the_experiment_models(self):
        spec = models.spec_of("mdeberta_ctrl")
        self.assertIs(spec, models.TRAINED["mdeberta_ctrl"])
        self.assertNotIn("mdeberta_ctrl", models.MODELS)
        self.assertNotIn("mdeberta_ctrl", models.DIAGNOSTIC)
        self.assertEqual(len(models.MODELS), 5)
        self.assertTrue(spec["trained_here"])
        self.assertFalse(spec["abstains"])
        self.assertEqual((spec["base_model"], spec["base_revision"], spec["pair"]),
                         (extension.TRAINING["base_model"], extension.TRAINING["revision"], extension.TRAINING["pair"]))
        self.assertEqual(models.model_dir("mdeberta_ctrl"), ROOT / extension.TRAINING["weights_dir"] / "mdeberta_ctrl")
        self.assertEqual(set(models.CTRL_DATA.values()),
                         {extension.FILES["ctrl_train"], extension.FILES["ctrl_sanity"],
                          extension.DATA_MANIFEST.relative_to(ROOT).as_posix()})
        for corpus in ("sberquad_val_eval", "E_A", "XQuAD", "ctrl_sanity"):
            self.assertIn(corpus, spec["may_have_seen"].split("Not seen:")[1])
        with self.assertRaises(SystemExit):
            models.download("mdeberta_ctrl")
        with self.assertRaises(KeyError):
            models.spec_of("no_such_model")


@unittest.skipUnless(train.training_manifest_path("mdeberta_ctrl").exists(), "control model not trained")
class TrainedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(train.training_manifest_path("mdeberta_ctrl").read_text(encoding="utf8"))
        cls.record = json.loads(models.record_path("mdeberta_ctrl").read_text(encoding="utf8"))

    def test_training_manifest(self):
        m = self.manifest
        self.assertEqual((m["status"], m["divergence"]), ("trained", None))
        self.assertEqual(m["settings"], extension.TRAINING)
        self.assertEqual(m["base"]["files_sha256"]["pytorch_model.bin"],
                         extension.TRAINING["weights_sha256"]["pytorch_model.bin"])
        self.assertEqual(m["data_sha256"], train.data_hashes())
        data = json.loads(extension.DATA_MANIFEST.read_text(encoding="utf8"))["files"]
        self.assertEqual(m["data_sha256"][extension.FILES["ctrl_train"]], data["ctrl_train"]["sha256"])
        self.assertEqual(m["windows"]["alignment"], {"offset": 17376, "nearest_exact": 1033,
                                                     "nearest_case_insensitive": 2559, "left_out": 1387})
        self.assertEqual(m["schedule"], train.schedule(m["windows"]["windows"]))
        self.assertEqual(len(m["loss"]["per_step"]), m["schedule"]["optimizer_steps"])
        self.assertLess(m["loss"]["last_10pct_mean"], m["loss"]["first_10pct_mean"])
        self.assertEqual(m["device"]["device"], "cuda")
        for key in ("packages", "seconds", "code_sha256", "nondeterminism", "started_at_utc", "finished_at_utc"):
            self.assertIn(key, m)
        self.assertEqual(m["weights"]["files"], self.record["files"])

    def test_model_record(self):
        r = self.record
        self.assertTrue(r["trained_here"])
        self.assertEqual(r["revision"], "sha256:" + r["files"]["model.safetensors"]["sha256"])
        self.assertEqual(r["training_data_sha256"], train.data_hashes())
        self.assertEqual(r["may_have_seen"], models.TRAINED["mdeberta_ctrl"]["may_have_seen"])
        self.assertEqual(r["settings"], models.SETTINGS)
        self.assertIsNotNone(r["sanity"])
        self.assertEqual(r["sanity"], self.manifest["sanity"])
        self.assertEqual(r["sanity"]["passed"], r["sanity"]["mean_f1"] >= extension.TRAINING["sanity_threshold_f1"])
        self.assertEqual(r["sanity"]["questions"], 1266)

    @unittest.skipUnless(models.model_dir("mdeberta_ctrl").exists(), "weights not present")
    def test_weights_are_pinned(self):
        self.assertEqual(models.verify_files("mdeberta_ctrl"), [])

    def test_registered_in_the_extension_manifest(self):
        document = json.loads(protocol.EXT_MANIFEST.read_text(encoding="utf8"))
        entries = [e for e in document["addenda"] if e.get("kind") == "trained_model" and e["key"] == "mdeberta_ctrl"]
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["record_sha256"], digest(models.record_path("mdeberta_ctrl").read_bytes()))
        self.assertEqual(protocol.trained_models(document), [])


@unittest.skipUnless(train.membership_path("mdeberta_ctrl").exists(), "negative control not run")
class MembershipTest(unittest.TestCase):
    def test_same_rows_controls_and_rule_as_the_main_check(self):
        result = json.loads(train.membership_path("mdeberta_ctrl").read_text(encoding="utf8"))
        recorded = json.loads(nir2_models.MEMBERSHIP.read_text(encoding="utf8"))
        self.assertEqual(result["question_ids_sha256"], recorded["question_ids_sha256"])
        self.assertEqual(result["delta0_controls"], recorded["delta0_controls"])
        for name, entry in result["controls"].items():
            self.assertEqual(entry["f1_A_validation"], recorded["models"][name]["f1_A_validation"])
        value = result["result"]["delta_minus_delta0"]
        memorised = value["value"] >= recorded["margin_f1_points"] and value["ci95"][0] > 0
        self.assertEqual(result["result"]["reading"].startswith("train"), memorised)
        self.assertEqual(result["as_expected"], memorised)
        self.assertEqual(digest((ROOT / result["predictions"]).read_bytes()), result["predictions_sha256"])


class AddendaTest(unittest.TestCase):
    def manifest(self, folder, addenda):
        path = Path(folder) / "manifest.json"
        path.write_text(json.dumps({"addenda": addenda}, ensure_ascii=False), encoding="utf8")
        return path

    def test_an_entry_is_registered_once(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.manifest(folder, [])
            entry = {"kind": "trained_model", "key": "m", "record_sha256": "a"}
            self.assertEqual(len(protocol.add_addenda(path, [entry], "test")), 1)
            self.assertEqual(protocol.add_addenda(path, [entry], "test"), [])
            with self.assertRaises(SystemExit):
                protocol.add_addenda(path, [{**entry, "record_sha256": "b"}], "test")

    def test_a_changed_record_is_reported(self):
        record = models.record_path("mdeberta_squad2").relative_to(ROOT).as_posix()
        good = {"kind": "trained_model", "key": "mdeberta_squad2", "record": record,
                "record_sha256": digest((ROOT / record).read_bytes())}
        self.assertEqual(protocol.trained_models({"addenda": [good]}), [])
        self.assertEqual(protocol.trained_models({"addenda": [{**good, "record_sha256": "0" * 64}]}),
                         ["trained model record changed: mdeberta_squad2"])


if __name__ == "__main__":
    unittest.main()
