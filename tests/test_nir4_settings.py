"""Settings file of the pipeline (PLAN_NIR4.md, Задача 2; nir4/settings.py, contract research/NIR4.md §4.2).

Defaults of NIR3.md §30.7; normalization (canonical order of lists, paths, merged nested objects) and the hash without
the name and the output; every problem reported at once with the field, the value and what is allowed; the schema
FIELDS equals the table of the contract.
"""
import json
from pathlib import Path
import re
import tempfile
import unittest

import nir4
from nir4 import settings

DEMO = nir4.ROOT / "nir4/data/demo_settings.json"
MINIMAL = {"schema": "nir4_settings", "name": "demo", "model": "stub", "corpus": "demo", "device": "cpu"}


def problems(value):
    try:
        settings.normalize(value)
    except settings.SettingsError as error:
        return error.problems
    return []


class NormalizeTest(unittest.TestCase):
    def test_defaults_of_nir3(self):
        s = settings.load(DEMO)
        self.assertEqual((s["kind"], s["chain_mode"], s["profile"], s["strategies"], s["budgets"], s["depth"]),
                         ("chains", "R1", "P-strict", ["S1"], [16], 4))
        self.assertEqual((s["depth_cap"], s["k_int"], s["strategy_params"]), (1000, 4, {"S1": {"tries": 32},
                                                                                        "S4": {"beam": 4}}))
        self.assertEqual(s["generator"]["families"], ["time_group_move", "argument_group_move", "source_group_move",
                                                      "place_group_move", "adverbial_clause_swap"])
        self.assertEqual((s["output"], s["prediction_cache"]), ("outputs/nir4/runs/demo", "outputs/nir4/cache/nir3"))
        self.assertEqual(settings.deviations(s), {"device": "cpu"})
        self.assertEqual(settings.output_dir(s), nir4.ROOT / "outputs/nir4/runs/demo")

    def test_canonical_order_and_merge(self):
        s = settings.normalize({**MINIMAL, "strategies": ["S4", "S0"], "strategy_params": {"S1": {"tries": 8}},
                                "generator": {"families": ["adverbial_clause_swap", "time_group_move"]},
                                "sample": {"limit": 3}, "reader": "nir2"})
        self.assertEqual(s["strategies"], ["S0", "S4"])
        self.assertEqual(s["strategy_params"], {"S1": {"tries": 8}, "S4": {"beam": 4}})
        self.assertEqual(s["generator"]["families"], ["time_group_move", "adverbial_clause_swap"])
        self.assertEqual(s["generator"]["casing"], "strict")
        self.assertEqual(s["sample"], {"fraction": 1.0, "seed": "nir4-sample", "limit": 3})
        self.assertEqual(s["prediction_cache"], "outputs/nir4/cache/nir2")
        same = settings.normalize({**MINIMAL, "strategies": ["S0", "S4"], "strategy_params": {"S1": {"tries": 8}},
                                   "generator": {"families": ["time_group_move", "adverbial_clause_swap"]},
                                   "sample": {"limit": 3}, "reader": "nir2"})
        self.assertEqual(settings.settings_sha256(s), settings.settings_sha256(same))

    def test_hash_ignores_name_and_output_only(self):
        base = settings.normalize(MINIMAL)
        renamed = settings.normalize({**MINIMAL, "name": "other", "output": "outputs/nir4/eval/other"})
        self.assertEqual(renamed["output"], "outputs/nir4/eval/other")
        self.assertEqual(settings.settings_sha256(base), settings.settings_sha256(renamed))
        self.assertNotEqual(settings.settings_sha256(base),
                            settings.settings_sha256(settings.normalize({**MINIMAL, "budgets": [8, 16]})))

    def test_input_is_not_changed(self):
        value = {**MINIMAL, "generator": {"families": ["place_group_move", "time_group_move"]}}
        settings.normalize(value)
        self.assertEqual(value["generator"], {"families": ["place_group_move", "time_group_move"]})

    def test_a_number_of_5000_digits_in_a_file(self):
        """PLAN_REVIEW_FIXES.md, Задача 24: json.loads raises ValueError on an integer of more than 4300 digits; load
        answers with SettingsError, as for any other unreadable file."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "settings.json"
            path.write_text('{"depth": ' + "9" * 5000 + "}", encoding="utf-8")
            with self.assertRaises(settings.SettingsError) as caught:
                settings.load(path)
        self.assertIn("файл настроек не разбирается", caught.exception.problems[0])

    def test_numbers_are_finite(self):
        """PLAN_REVIEW_FIXES.md, Задача 11: infinity and NaN are refused; the settings are written as standard JSON."""
        base = json.loads(DEMO.read_text(encoding="utf-8"))
        for field, value in (("min_free_disk_gb", float("inf")), ("min_free_disk_gb", float("nan")),
                             ("min_free_disk_gb", float("-inf")), ("sample", {"fraction": float("inf")}),
                             ("sample", {"fraction": float("nan")})):
            with self.assertRaises(settings.SettingsError, msg=(field, value)) as caught:
                settings.normalize({**base, field: value})
            self.assertTrue(any(f"`{field}" in p for p in caught.exception.problems), caught.exception.problems)
        normalized = settings.normalize({**base, "min_free_disk_gb": 12.5})
        self.assertEqual(json.loads(settings.dumps(normalized)), normalized)
        with self.assertRaises(ValueError):
            settings.dumps({**normalized, "min_free_disk_gb": float("inf")})

    def test_paths_inside_the_project(self):
        ok = settings.normalize({**MINIMAL, "prediction_cache": "outputs\\nir3\\cache", "output": "outputs/nir4/a/b"})
        self.assertEqual((ok["prediction_cache"], ok["output"]), ("outputs/nir3/cache", "outputs/nir4/a/b"))
        for field, value in (("prediction_cache", "C:/cache"), ("prediction_cache", "/tmp/cache"),
                             ("prediction_cache", "outputs/../data"), ("prediction_cache", "data/cache"),
                             ("output", "outputs/nir3/x"), ("output", "outputs/nir4"), ("output", "outputs/nir4/cache/x"),
                             ("output", "outputs/nir4/logs"), ("output", "outputs/nir4/../nir3"), ("output", 5)):
            found = problems({**MINIMAL, field: value})
            self.assertEqual(len(found), 1, (field, value, found))
            self.assertIn(f"`{field}`", found[0])


class ProblemsTest(unittest.TestCase):
    def test_every_problem_at_once(self):
        found = problems({"schema": "nir4_settings", "name": "Bad Name", "model": "stub", "corpus": "sberquad_val_eval",
                          "budget": [16], "budgets": [16, 8], "depth": True, "profile": "P-guard",
                          "strategies": ["S9", "S1", "S1"], "generator": {"famlies": []}, "sample": {"fraction": 0}})
        expected = ["неизвестное поле `budget`; возможно, имелось в виду `budgets`", "поле `name`",
                    "модель `stub` не допущена к корпусу `sberquad_val_eval`", "профиль P-guard не образован",
                    "поле `strategies`: значение \"S9\"", "стратегии повторяются", "по возрастанию без повторов",
                    "поле `depth`: значение true — нужно целое число", "`generator.famlies`; возможно, имелось в виду `families`",
                    "поле `sample.fraction`", "модель stub не использует GPU"]
        self.assertEqual(len(found), len(expected), found)
        for part, problem in zip(expected, found):
            self.assertIn(part, problem)

    def test_required_fields_and_type(self):
        self.assertEqual(problems({}), [f"нет обязательного поля `{f}`" for f in ("schema", "name", "model", "corpus")])
        self.assertEqual(problems([MINIMAL]), ["настройки — один JSON-объект, а не list"])
        self.assertIn("нужно \"nir4_settings\"", problems({**MINIMAL, "schema": "nir3_settings"})[0])

    def test_models_corpora_and_admission(self):
        self.assertIn("допустимо: mbert_squad1", problems({**MINIMAL, "model": "gpt"})[0])
        self.assertIn("допустимо: demo", problems({**MINIMAL, "corpus": "squad"})[0])
        found = problems({**MINIMAL, "model": "xlmr_large_sberquad", "corpus": "sberquad_val_eval", "device": "cuda"})
        self.assertEqual(len(found), 1)
        self.assertIn("sberquad_metrics = false", found[0])
        self.assertEqual(problems({**MINIMAL, "model": "mbert_tydiqa", "corpus": "sberquad_val_eval", "device": "cuda"}),
                         [])
        self.assertIn("на E_A допущены только", problems({**MINIMAL, "model": "mdeberta_ctrl_20261002",
                                                          "corpus": "sberquad_train_free", "device": "cuda"})[0])

    def test_numbers_and_choices(self):
        cases = {"depth": [0, 5, 2.0, "4"], "depth_cap": [0], "seed": [-1], "k_int": [1, 9], "budgets": [[], [0], [8, 8],
                 "16", [16.0]], "kind": ["chain"], "chain_mode": ["R3"], "profile": ["P-loose"], "reader": ["nir1"],
                 "device": ["gpu"], "min_free_disk_gb": [-1, "20"], "strategies": [[], "S1"]}
        for field, values in cases.items():
            for value in values:
                found = problems({**MINIMAL, field: value})
                self.assertEqual(len(found), 1, (field, value, found))
                self.assertIn(f"`{field}`", found[0])

    def test_guards_are_the_detectors_and_keep_their_order(self):
        from nir4 import detectors
        self.assertEqual(settings.DETECTORS, tuple(detectors.detectors()))
        value = settings.normalize({**MINIMAL, "generator": {"guards": ["coordination", "predicate_attachment"]}})
        self.assertEqual(value["generator"]["guards"], ["predicate_attachment", "coordination"])
        self.assertEqual(settings.normalize(MINIMAL)["generator"]["guards"], [])
        self.assertNotEqual(settings.settings_sha256(value), settings.settings_sha256(settings.normalize(MINIMAL)))
        # the tests of the generator too (Задача 14): single_step with guards is a valid run
        single = settings.normalize({**MINIMAL, "kind": "single_step", "generator": {"guards": ["coordination"]}})
        self.assertEqual(single["generator"]["guards"], ["coordination"])

    def test_nested_objects(self):
        cases = [({"strategy_params": {"S2": {}}}, "`strategy_params.S2`"),
                 ({"strategy_params": {"S4": {"beam": 0}}}, "`strategy_params.S4.beam`"),
                 ({"strategy_params": {"S1": {"try": 3}}}, "`strategy_params.S1.try`; допустимые поля: tries"),
                 ({"generator": {"casing": "upper"}}, "`generator.casing`"),
                 ({"generator": {"families": ["time_group_move", "time_group_move"]}}, "семейства повторяются"),
                 ({"generator": {"families": ["swap"]}}, "`generator.families`"),
                 ({"generator": {"guards": ["coordinate"]}}, "`generator.guards`: значение \"coordinate\""),
                 ({"generator": {"guards": ["coordination", "coordination"]}}, "детекторы повторяются"),
                 ({"generator": {"guards": "coordination"}}, "нужен список детекторов"),
                 ({"generator": "S2"}, "`generator`: значение \"S2\" — нужен объект"),
                 ({"sample": {"seed": ""}}, "`sample.seed`"), ({"sample": {"limit": 0}}, "`sample.limit`"),
                 ({"review": {"cap_per_group": 0}}, "`review.cap_per_group`"),
                 ({"bootstrap": {"resamples": "many"}}, "`bootstrap.resamples`")]
        for change, part in cases:
            found = problems({**MINIMAL, **change})
            self.assertEqual(len(found), 1, (change, found))
            self.assertIn(part, found[0])

    def test_files(self):
        with tempfile.TemporaryDirectory() as temp:
            broken = Path(temp) / "broken.json"
            broken.write_text('{"schema": "nir4_settings",\n "name": }', encoding="utf-8")
            with self.assertRaisesRegex(settings.SettingsError, "ошибка JSON в строке 2, столбце 10"):
                settings.load(broken)
            with self.assertRaisesRegex(settings.SettingsError, "не читается"):
                settings.load(Path(temp) / "missing.json")
            bom = Path(temp) / "bom.json"
            bom.write_bytes(b"\xef\xbb\xbf" + json.dumps(MINIMAL).encode("utf-8"))
            self.assertEqual(settings.load(bom)["name"], "demo")
            latin = Path(temp) / "latin.json"
            latin.write_bytes('{"name": "имя"}'.encode("cp1251"))
            with self.assertRaisesRegex(settings.SettingsError, "UTF-8"):
                settings.load(latin)
        message = str(settings.SettingsError(["a", "b"]))
        self.assertEqual(message, "файл настроек не прошёл проверку:\n- a\n- b")


class ContractTest(unittest.TestCase):
    def test_fields_equal_the_table_of_the_contract(self):
        text = nir4.DOCUMENT.read_text(encoding="utf8").split("### 4.2.")[1].split("### 4.3.")[0]
        table = re.findall(r"^\| `([a-z_]+)` \|", text, flags=re.M)
        self.assertEqual(table, list(settings.FIELDS))
        self.assertEqual(set(settings.FIELDS) - set(settings.DEFAULTS),
                         {"schema", "name", "model", "corpus", *settings.OPTIONAL})  # optional: second review, Задача 17
        for field, facts in settings.FIELDS.items():
            self.assertIn("help", facts)
            self.assertEqual(facts.get("default"), settings.DEFAULTS.get(field))


if __name__ == "__main__":
    unittest.main()
