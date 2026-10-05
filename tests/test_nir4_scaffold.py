"""Scaffold of semester 4 (PLAN_NIR4.md, Задача 1; nir4/, research/NIR4.md).

The package names the record schemas and the stages that research/NIR4.md §4 defines; the contracts are written in the
document; the code of semester 4 lies outside every freeze list, so the integrity checks of NIR-1–3 do not see it.
"""
import unittest

import nir4
from scripts import main_experiment, nir2_protocol, nir3_protocol


class ScaffoldTest(unittest.TestCase):
    def setUp(self):
        self.text = nir4.DOCUMENT.read_text(encoding="utf8")

    def test_stages_and_schemas(self):
        self.assertEqual(nir4.STAGES, ("generate", "test", "search", "minimize", "packet", "read", "report"))
        self.assertEqual(set(nir4.SCHEMAS.values()), {"nir4_settings", "nir4_stage", "nir4_job", "nir4_report"})
        self.assertEqual(nir4.OUTPUT, nir4.ROOT / "outputs/nir4")

    def test_contracts_are_written(self):
        for heading in ("### 4.2. Файл настроек конвейера", "### 4.3. Этапы и каталог прогона",
                        "### 4.4. Запись задачи очереди", "### 4.5. Отчёт конвейера"):
            self.assertIn(heading, self.text)
        for schema in nir4.SCHEMAS.values():
            self.assertIn(f"`{schema}`", self.text)
        stages = self.text.split("### 4.3.")[1].split("### 4.4.")[0]
        for stage in nir4.STAGES:
            self.assertIn(f"`{stage}`", stages)
        self.assertIn(nir4.FROZEN_TAG, self.text)

    def test_code_of_semester_4_is_outside_the_freeze(self):
        lists = (main_experiment.FROZEN_CODE, nir2_protocol.code_files(), nir3_protocol.code_files())
        for paths in lists:
            self.assertFalse([p for p in paths if p.startswith(("nir4/", "scripts/nir4"))])


if __name__ == "__main__":
    unittest.main()
