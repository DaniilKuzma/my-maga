"""Copies of the control model with other seeds (PLAN_NIR3.md, Задача 22; scripts/nir3_ctrl_seeds.py).

Only the seed and the name differ from the training settings of the extension protocol; the copies enter the registry
of nir2/models.py in the process only, their records under outputs/nir3/; the GPU budget stops a step before it
starts. No training and no model here.
"""
import unittest
from unittest import mock

from nir2 import extension, models
from scripts import nir2_train, nir3_ctrl_seeds as cs


class SettingsTest(unittest.TestCase):
    def test_only_the_seed_and_the_name_change(self):
        for seed in cs.SEEDS:
            changed = {k for k in extension.TRAINING if extension.TRAINING[k] != cs.settings(seed)[k]}
            self.assertEqual(changed, {"seed", "name"})
            self.assertNotEqual(seed, extension.TRAINING["seed"])
        self.assertEqual(len(set(cs.NAMES)), len(cs.SEEDS))

    def test_use_sets_the_training_script(self):
        with mock.patch.object(nir2_train, "T", nir2_train.T), \
                mock.patch.object(nir2_train, "TRAINING_OUTPUT", nir2_train.TRAINING_OUTPUT):
            cs.use(cs.SEEDS[0])
            self.assertEqual(nir2_train.variant()["name"], cs.name_of(cs.SEEDS[0]))
            self.assertEqual(nir2_train.T["seed"], cs.SEEDS[0])
            self.assertEqual(nir2_train.training_manifest_path(cs.name_of(cs.SEEDS[0])).parent, cs.OUT / "training")
        self.assertEqual(nir2_train.T["seed"], extension.TRAINING["seed"])  # restored


class RegistryTest(unittest.TestCase):
    def test_copies_in_the_process_only(self):
        with mock.patch.dict(models.TRAINED), mock.patch.object(models, "record_path", models.record_path):
            base_record = models.record_path(cs.BASE)
            cs.register()
            for name, seed in cs.NAMES.items():
                spec = models.spec_of(name)
                self.assertEqual((spec["seed"], spec["copy_of"], spec["pair"]), (seed, cs.BASE, "mdeberta_squad2"))
                self.assertEqual(models.model_dir(name), cs.ROOT / ".cache/qa_model/ctrl" / name)
                self.assertEqual(models.record_path(name), cs.OUT / "models" / name / "model.json")
                self.assertEqual(models.spec_of(name)["excluded_contexts"], {})
            self.assertEqual(models.record_path(cs.BASE), base_record)
        self.assertNotIn(cs.name_of(cs.SEEDS[0]), models.TRAINED)  # the registry is back


class BudgetTest(unittest.TestCase):
    def test_a_step_stops_before_the_limit(self):
        with mock.patch.object(cs, "gpu_seconds", return_value=cs.GPU_HOURS * 3600 - 100):
            with self.assertRaises(SystemExit):
                cs.ensure_budget("train")
        with mock.patch.object(cs, "gpu_seconds", return_value=0.0):
            self.assertEqual(cs.ensure_budget("runs"), 0.0)


if __name__ == "__main__":
    unittest.main()
