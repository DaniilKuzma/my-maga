"""The finishing of the complex of semester 4 (PLAN_NIR4_FINISH.md; scripts/review2.py, series «Доработка комплекса»).

Задача 3 — the recommended settings: the file (schema, the guards by the decision on case, runs to the report), the
button of the form, DEFAULTS unchanged, the demonstration and its entry. Задача 2 — the LLM in the complex: outputs/nir4/finish/llm_equivalence.json (no problems, the answers and events
of Задача 15, the model not loaded, its entry llm_in_complex). Задача 1 — the guard case (research/method.md §22): the counting of flagged states on made-up results (at the step of
the casing error or at any step, in one mode or in every mode, a state derived in no mode), the breakdown by code and by
part of speech; the saved scan outputs/nir4/finish/case_scan.json — its decision follows the rule of §22.4 from its own
counts, it was counted after the definitions method_md-7 and method_md-8 by the registered code of the guard, it holds
counts and ids only, and its last entry (case_guard-2) pins it; the block broad_reading added after the scan at the
request of the user (13.10.2026) is descriptive: the fields of the scan and its decision stay those of case_guard.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile
import unittest

from scripts import nir4_protocol, review2
from scripts.audit_sberquad import digest
from tests import needs

ROOT = review2.ROOT
SCAN = ROOT / "outputs/nir4/finish/case_scan.json"
HEX = re.compile(r"[0-9a-f]{64}")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def step(number, codes=(), pos="PROPN", status="ALLOW"):
    return {"step": number, "family": "time_group_move", "generator_status": status, "codes": list(codes), "pos": pos}


class CaseCountingTest(unittest.TestCase):
    """method.md §22.4: a state of the 18 is flagged at the step of its casing error in at least one derived mode; a state
    of the 707 at any step in at least one mode; a state derived in no mode is not flagged."""

    def test_flags(self):
        result = {"modes": {"R1": {"steps": [step(1), step(2, ["case_propn_unknown"])]},
                            "R2": {"steps": [step(1), step(2)]}}}
        self.assertEqual(review2.case_flags(result, 2)[:2], (True, False))
        self.assertEqual(review2.case_flags(result, 1)[:2], (False, False))
        self.assertEqual(review2.case_flags(result)[:2], (True, False))
        self.assertEqual(review2.case_flags({"modes": {"R1": {"error": "step 1: …"}}})[:2], (False, False))
        both = {"modes": {"R1": {"steps": [step(1, ["case_single_letter"])]},
                          "R2": {"steps": [step(1, ["case_single_letter"])]}}}
        self.assertEqual(review2.case_flags(both)[:2], (True, True))

    def test_breakdown(self):
        found = review2.case_breakdown([[step(1, ["case_name_ambiguous"], "NOUN"), step(2, ["case_name_ambiguous"],
                                                                                         "NOUN")],
                                        [step(1, ["case_propn_unknown"], "PROPN")]])
        self.assertEqual(found["by_code"], {"case_name_ambiguous": 1, "case_propn_unknown": 1})
        self.assertEqual(found["by_pos"], {"NOUN": 1, "PROPN": 1})
        self.assertEqual(found["by_code_and_pos"], {"case_name_ambiguous": {"NOUN": 1},
                                                    "case_propn_unknown": {"PROPN": 1}})

    def test_regression(self):
        not_fixed = [{"state_id": "a", "class": "capital_inside|propn_unknown", "casing_step": 2},
                     {"state_id": "b", "class": "lower_name|no_propn_unknown", "casing_step": 1}]
        unchanged = [{"state_id": "c", "label": "sound"}, {"state_id": "d", "label": "defective_move"}]
        results = [{"state_id": "a", "modes": {"R1": {"steps": [step(1, ["case_name_unknown"]), step(2)]},
                                               "R2": {"steps": [step(1), step(2, ["case_propn_unknown"])]}}},
                   {"state_id": "b", "modes": {"R1": {"error": "step 1: the move is not enumerated any more"}}},
                   {"state_id": "c", "modes": {"R1": {"steps": [step(1, ["case_name_ambiguous"], "NOUN")]}}},
                   {"state_id": "d", "modes": {"R2": {"steps": [step(1)]}}}]
        found = review2.case_regression(not_fixed, unchanged, results)
        self.assertEqual((found["counted_states"], found["derived"]), (4, 3))
        part, rest = found["not_fixed"], found["unchanged"]
        self.assertEqual((part["flagged"], part["flagged_every_mode"], part["flagged_any_step"]), (1, 0, 1))
        self.assertEqual(part["not_derived"], ["b"])
        self.assertEqual(part["by_class"], {"capital_inside|propn_unknown": {"states": 1, "flagged": 1},
                                            "lower_name|no_propn_unknown": {"states": 1, "flagged": 0}})
        self.assertEqual(part["by_code"], {"case_propn_unknown": 1})  # the code at the step of the error only
        self.assertEqual((rest["flagged"], rest["flagged_ids"], rest["flagged_by_label"]), (1, ["c"], {"sound": 1}))
        self.assertEqual(found["errors"], {"the move is not enumerated any more": 1})


class CaseScanTest(unittest.TestCase):
    """The saved scan of Задача 1."""

    @classmethod
    def setUpClass(cls):
        cls.document = load(SCAN)
        cls.manifest = load(nir4_protocol.MANIFEST)

    def test_the_decision_follows_the_rule(self):
        rule, regression = self.document["rule"], self.document["regression"]
        self.assertEqual(rule | {"text": None}, {**review2.CASE_RULE, "text": None})
        self.assertEqual((regression["not_fixed"]["states"], regression["unchanged"]["states"]), (18, 707))
        self.assertEqual(self.document["regression_set"] | {"note": None},
                         {"labelled": 748, "casing": 41, "fixed_by_the_patch": 23, "not_fixed": 18, "unchanged": 707,
                          "note": None})
        decision = self.document["decision"]
        self.assertEqual((decision["not_fixed_flagged"], decision["unchanged_flagged"]),
                         (regression["not_fixed"]["flagged"], regression["unchanged"]["flagged"]))
        self.assertEqual(decision["accepted"], decision["not_fixed_flagged"] >= 15 and decision["unchanged_flagged"] <= 35)
        self.assertEqual(sum(v["states"] for v in regression["not_fixed"]["by_class"].values()), 18)
        self.assertEqual(sum(v["flagged"] for v in regression["not_fixed"]["by_class"].values()),
                         regression["not_fixed"]["flagged"])
        self.assertEqual(len(regression["unchanged"]["flagged_ids"]), regression["unchanged"]["flagged"])

    def test_counted_after_the_definitions_by_the_registered_code(self):
        entries = {e.get("key"): e for e in self.manifest["addenda"]}
        self.assertEqual(self.document["definitions"]["research/method.md"],
                         entries["method_md-8"]["definitions_sha256"]["research/method.md"])
        scan = entries["case_guard"]
        self.assertLess(entries["method_md-8"]["recorded_at_utc"], scan["recorded_at_utc"])
        self.assertEqual(scan["task"], "Доработка комплекса, Задача 1")
        revised = [e["revised_sha256"] for e in self.manifest["addenda"]
                   if e.get("kind") == "code_revision" and e.get("path") == "nir4/detectors/case.py"]
        self.assertIn(self.document["code"]["nir4/detectors/case.py"], revised)
        revisions = [e for e in self.manifest["addenda"] if e.get("kind") == "code_revision"
                     and e.get("path") == "nir4/detectors/case.py"]
        self.assertLess(entries["method_md-8"]["recorded_at_utc"], revisions[0]["recorded_at_utc"])

    def test_the_entry_pins_the_file(self):
        entry = review2.last_entry("case_guard", self.manifest)
        self.assertEqual((entry["kind"], entry["key"]), ("correction", "case_guard-2"))
        self.assertEqual(entry["files_sha256"], {"outputs/nir4/finish/case_scan.json": digest(SCAN.read_bytes())})
        self.assertEqual(entry["totals"], review2.case_summary(self.document))

    def test_counts_and_ids_only(self):
        regression = self.document["regression"]
        for part in ("not_fixed", "unchanged"):
            for state_id in regression[part]["flagged_ids"]:
                self.assertRegex(state_id, HEX)
        for corpus, layer in self.document["layer1_r1_p_strict"].items():
            for item in layer["flagged_ids"]:
                self.assertRegex(item, r"^\d+:[0-9a-f]{16}$")
        cyrillic = []

        def walk(value, path):
            if isinstance(value, dict):
                for key, item in value.items():
                    walk(item, f"{path}.{key}" if path else key)
            elif isinstance(value, list):
                for item in value:
                    walk(item, path)
            elif isinstance(value, str) and re.search("[А-Яа-яЁё]", value):
                cyrillic.append(path)
        walk(self.document, "")
        # no text of a corpus, only the words of the record
        self.assertEqual(sorted(cyrillic), ["broad_reading.note", "decision.words", "task"])

    def test_the_broad_reading_is_descriptive(self):
        """The broad reading «the whole word or at least one part of a word with a hyphen outside the dictionary» flags a
        superset of the states the definition flags; the decision of the scan is that of its first entry."""
        broad, regression = self.document["broad_reading"], self.document["regression"]
        self.assertEqual(broad["note"], review2.BROAD_NOTE)
        for part in ("not_fixed", "unchanged"):
            narrow, wide = set(regression[part]["flagged_ids"]), set(broad[part]["flagged_ids"])
            self.assertLessEqual(narrow, wide)
            self.assertEqual(sorted(wide - narrow), broad["added_to_narrow"][part])
        self.assertEqual(len(broad["not_fixed"]["not_flagged"]) + broad["not_fixed"]["flagged"], 18)
        first = next(e for e in self.manifest["addenda"] if e.get("key") == "case_guard")
        self.assertEqual(first["totals"]["accepted"], self.document["decision"]["accepted"])
        self.assertEqual({k: first["totals"][k] for k in ("not_fixed", "unchanged")},
                         {k: review2.case_summary(self.document)[k] for k in ("not_fixed", "unchanged")})
        self.assertTrue(review2.broad_outside("Ростов-на-Дону") is False and review2.broad_outside("Кнутсдоттир"))


class LLMEquivalenceTest(unittest.TestCase):
    """Задача 2 (уточнение 13.10.2026): the LLM through the code of the complex on eval and XQuAD against the cache and
    the records of Задача 15 of the second review, the model never loaded."""

    @classmethod
    def setUpClass(cls):
        cls.path = ROOT / "outputs/nir4/finish/llm_equivalence.json"
        cls.document = load(cls.path)

    def test_the_answers_and_events_are_those_of_task_15(self):
        self.assertEqual(self.document["problems"], [])
        self.assertEqual(sorted(self.document["corpora"]), ["sberquad_val_eval", "xquad_ru"])
        analysis = ROOT / "outputs/nir4/review2/llm/analysis.json"
        self.assertEqual(self.document["analysis_sha256"], digest(analysis.read_bytes()))
        for corpus, found in self.document["corpora"].items():
            with self.subTest(corpus=corpus):
                runner, events = found["runner"], found["events"]
                self.assertEqual((runner["model_calls"], runner["generator_loaded"]), (0, False))
                done, total = map(int, found["records_equal_to_task15"].split(" / "))
                self.assertEqual(done, total)
                self.assertEqual(found["raw_answers_same"], f"{total} / {total}")
                self.assertTrue(events["equal_on_same_tests"] and events["equal_to_analysis"])
                self.assertEqual(found["misses"]["unexplained"], [])
                suite = found["suite"]
                self.assertEqual(suite["allow_same_text"] + suite["allow_case_only"]
                                 + suite["s2_allow_not_in_complex_allow"]["tests"], suite["allow_s2"])
                self.assertEqual(found["pairs"]["sources"]["missed"], 0)

    def test_the_entry_pins_the_file(self):
        entry = review2.last_entry("llm_in_complex", load(nir4_protocol.MANIFEST))
        self.assertEqual((entry["kind"], entry["task"]), ("correction", "Доработка комплекса, Задача 2"))
        self.assertEqual(entry["files_sha256"], {"outputs/nir4/finish/llm_equivalence.json":
                                                 digest(self.path.read_bytes())})
        self.assertEqual(entry["totals"], review2.llm_equivalence_summary(self.document))

    def test_counts_and_ids_only(self):
        text = self.path.read_text(encoding="utf-8")
        self.assertLessEqual(set(re.findall("[А-Яа-яЁё]+", text)), {"Доработка", "комплекса", "Задача"})  # no texts


DEFAULTS_SHA256 = "085e0363dcdfccd6d36cdca1de93ae91a395b1181fc665e12c73ed73eb65cba4"  # nir4/settings.py::DEFAULTS at f031f70


class RecommendedSettingsTest(unittest.TestCase):
    """Задача 3: the file of the recommended settings, the button of the form, the defaults kept, the demonstration."""

    def test_the_file(self):
        from nir4 import settings
        s = settings.load(ROOT / "nir4/data/recommended_settings.json")
        self.assertEqual(settings.normalize(s), s)
        self.assertEqual((s["chain_mode"], s["profile"], s["strategies"], s["budgets"]), ("R1", "P-strict", ["S1"], [16]))
        accepted = load(SCAN)["decision"]["accepted"]  # the guard case enters only if the rule of §22.4 accepted it
        # verb_final and object_fronting: accepted on the fresh sample by the rule of method.md §24.9 (§24.19)
        guards = load(ROOT / "outputs/relabel/guards/acceptance.json")["accepted"]
        self.assertEqual(s["generator"]["guards"], ["focus", "boundaries"] + (["case"] if accepted else []) + guards)

    def test_the_defaults_do_not_change(self):
        from nir4 import settings
        from scripts.audit_sberquad import canonical
        self.assertEqual(digest(canonical(settings.DEFAULTS)), DEFAULTS_SHA256)
        self.assertEqual(settings.DEFAULTS["generator"]["guards"], [])

    @needs.udpipe  # the profile P-strict parses with UDPipe (THIRD_REVIEW.md, finding 1)
    def test_the_file_runs(self):
        import tempfile
        from nir4 import pipeline, settings
        from scripts import nir4 as cli
        s = settings.load(ROOT / "nir4/data/recommended_settings.json")
        with tempfile.TemporaryDirectory() as temp:
            done = pipeline.run_stages(s, "report", root=temp)
            self.assertTrue(all(done[k]["status"] == "complete" for k in pipeline.IMPLEMENTED))
            self.assertEqual(cli.verify(pipeline.Run(s, temp)), [])
            self.assertIn("nir4/detectors/focus.py", done["search"]["code"])

    def test_the_button(self):
        from fastapi.testclient import TestClient
        from starlette.datastructures import FormData
        from nir4 import jobs, settings
        from nir4.web import create_app, runs
        raw = {"schema": "nir4_settings", "name": "mine", "model": "mbert_squad1", "corpus": "sberquad_val_dev",
               "profile": "P-base", "strategies": ["S3", "S4"], "budgets": [8, 32], "chain_mode": "R2"}
        pairs = [(f["path"], v) for group in runs.layout(raw).values() for item in group for f in item["fields"]
                 for v in (f["value"] if f["widget"] == "checkboxes" else [f["value"]])]
        filled = settings.normalize(runs.recommended(runs.parse(FormData(pairs))))
        self.assertEqual((filled["profile"], filled["strategies"], filled["budgets"], filled["generator"]["guards"]),
                         ("P-strict", ["S1"], [16], ["focus", "boundaries", "verb_final", "object_fronting"]))
        self.assertEqual((filled["model"], filled["corpus"], filled["chain_mode"], filled["name"]),
                         ("mbert_squad1", "sberquad_val_dev", "R2", "mine"))  # the user's fields stay
        with tempfile.TemporaryDirectory() as temp:
            queue = jobs.Queue(root=Path(temp), gpu_probe=lambda: None, disk_probe=lambda p: 50.0)
            with TestClient(create_app(queue, run_scheduler=False), base_url="http://127.0.0.1") as client:
                page = client.get("/runs").text
                self.assertIn("Рекомендуемые настройки</button>", page)
                self.assertIn('hx-post="/runs/recommended"', page)
                data = {}
                for key, value in pairs:
                    data.setdefault(key, []).append(value)
                text = client.post("/runs/recommended", headers={"HX-Request": "true"}, data=data).text
                self.assertIn('name="generator.guards" value="focus" checked', text)
                self.assertIn('name="strategies" value="S1" checked', text)
                self.assertNotIn('name="strategies" value="S3" checked', text)
                self.assertIn('<option value="P-strict" selected>', text)
                self.assertIn("Настройки прошли проверку", text)
                self.assertEqual(client.post("/runs/recommended", data=data).status_code, 403)

    def test_the_demonstration(self):
        path = ROOT / "outputs/nir4/finish/recommended_demo.json"
        document = load(path)
        runs_, taken = document["runs"], document["taken_away"]
        self.assertEqual(runs_["recommended"]["guards"], ["focus", "boundaries", "verb_final", "object_fronting"])
        self.assertEqual(taken["states"], runs_["default"]["counts"]["states"] - runs_["recommended"]["counts"]["states"])
        self.assertGreaterEqual(min(taken.values()), 0)
        entry = review2.last_entry("recommended_settings", load(nir4_protocol.MANIFEST))
        self.assertEqual(entry["files_sha256"], {
            "outputs/nir4/finish/recommended_demo.json": digest(path.read_bytes()),
            "nir4/data/recommended_settings.json": digest((ROOT / "nir4/data/recommended_settings.json").read_bytes())})


class ThirdReviewConclusionsTest(unittest.TestCase):
    """Задача 6 (THIRD_REVIEW.md, findings 11–14): the formulas of the definitions (с), (т) on known numbers, the
    comparison on common tests on synthetic records, and the stored results of the task."""

    def test_the_formulas(self):
        self.assertAlmostEqual(review2.nested_se(5 / 33, 33, 5 / 11, 11), 0.0406, places=4)
        delta = (11 / 44) * (5 / 33 - 5 / 11)  # (с): the observed difference of П1
        self.assertAlmostEqual(review2.wald_power(delta, review2.nested_se(5 / 33, 33, 5 / 11, 11)), 0.4618, places=4)
        self.assertAlmostEqual(review2.wald_power(0.0, 0.05), 0.05, places=3)  # the level at no difference
        self.assertAlmostEqual(review2.mcnemar(3, 10), 0.0923, places=4)
        self.assertAlmostEqual(review2.mcnemar(6, 35), 4.87e-06, places=7)
        self.assertEqual(review2.mcnemar(4, 4), 1.0)
        self.assertIsNone(review2.mcnemar(0, 0))

    def test_common_support_on_synthetic_records(self):
        def record(test, source_correct, violation, context, divergence=None, refused=False):
            return {"test_id": test, "source_correct": source_correct, "violation": violation, "context_cluster": context,
                    "divergence": divergence, "source_prediction": {"empty": refused}}
        first = [record("a", True, True, "x"), record("b", True, False, "x"), record("c", True, False, "y"),
                 record("d", True, False, "y")]
        second = [record("a", True, False, "x"), record("b", True, True, "x", "empty"), record("c", True, True, "y"),
                  record("d", False, False, "y", refused=True), record("e", True, True, "z")]
        found = review2.common_support(first, second, ("one", "two"))
        self.assertEqual((found["common"], found["source_correct_only_first"], found["in_one_model_only"]), (3, 1, 1))
        self.assertEqual(found["of_them_refusals_of_the_other_on_the_source"], {"only_first": 1, "only_second": 0})
        self.assertEqual(found["violations"], {"one": 1, "two": 2})
        self.assertEqual(found["discordant"], {"only_first": 1, "only_second": 2, "contexts": 2})
        self.assertEqual(found["difference"]["value"], round(-1 / 3, 4))
        self.assertEqual(found["refusal_channel"]["violations_by_refusal"], {"one": 0, "two": 1})

    def test_the_stored_results(self):
        finish = ROOT / "outputs/nir4/finish"
        p1 = load(finish / "p1_power_nested.json")
        self.assertTrue(p1["nested"])
        self.assertEqual((p1["nesting"]["common"], p1["nesting"]["only_P_base"]), (33, 11))
        self.assertEqual(p1["observed"]["delta"], load(ROOT / "outputs/nir4/eval/reading.json")["p1"]["lower"]
                         ["difference"]["value"])
        b2 = load(finish / "b2_common_support.json")
        self.assertEqual((b2["B2_prime"]["sberquad_val_eval"]["common"],
                          b2["B2_prime"]["sberquad_val_eval"]["violations"]),
                         (357, {"mdeberta_ctrl": 5, "mdeberta_squad2": 12}))
        alarms = load(finish / "false_alarms_per_test.json")["corpora"]
        self.assertEqual([alarms[c][l]["by_tests"]["false_alarm"]["value"] for c, l in
                          (("sberquad_val_eval", "S2"), ("sberquad_val_eval", "D"), ("xquad_ru", "S2"))],
                         [0.0484, 0.2833, 0.1026])
        scan = load(finish / "word_integrity_scan_w5.json")
        self.assertEqual((scan["totals"]["records_failed"], scan["w5_failures"]["exports_and_states"]), (0, 0))
        equivalence = load(finish / "word_integrity_w5_equivalence.json")
        self.assertTrue(equivalence["equal"] and equivalence["outputs_equal_byte_for_byte"])
        self.assertEqual(load(finish / "guards_scan_glue.json")["checks"]["e_13005"]["boundaries"], 5)


class DistantMovesTest(unittest.TestCase):
    """Задача 7 (definitions (ф)): the measures of one triple on synthetic records and the stored result."""

    def test_the_measures(self):
        records = [("x", True, True, -0.5), ("x", True, False, 0.0), ("y", False, False, 0.0), ("y", False, False, 0.0),
                   ("z", False, True, -1.0), ("z", False, False, 0.0), ("z", False, False, 0.0), ("z", False, False, 0.0)]
        found = review2.distant_stats(records)
        self.assertEqual((found["inside"]["states"], found["inside"]["violations"], found["inside"]["share"]["value"]),
                         (2, 1, 0.5))
        self.assertEqual((found["outside"]["states"], found["outside"]["share"]["value"]), (6, round(1 / 6, 4)))
        self.assertEqual(found["difference_inside_minus_outside"]["value"], round(0.5 - 1 / 6, 4))
        self.assertEqual(found["ratio_outside_over_inside"]["value"], round((1 / 6) / 0.5, 4))
        self.assertEqual((found["inside"]["delta_f1"]["value"], found["contexts"]), (-0.25, 3))

    def test_the_stored_result(self):
        document = load(ROOT / "outputs/nir4/finish/distant_moves.json")
        self.assertEqual(document["cache_misses"], 0)
        self.assertEqual(sorted(document["corpora"]), ["sberquad_train_free", "sberquad_val_eval", "xquad_ru"])
        for corpus, part in document["corpora"].items():
            for combo, value in part["by_combo"].items():
                self.assertEqual(len(value["models"]), 5, (corpus, combo))
                self.assertTrue(value["local_action_shown"], (corpus, combo))


if __name__ == "__main__":
    unittest.main()
