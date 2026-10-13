"""The finishing of the complex of semester 4 (PLAN_NIR4_FINISH.md; scripts/review2.py, series «Доработка комплекса»).

Задача 2 — the LLM in the complex: outputs/nir4/finish/llm_equivalence.json (no problems, the answers and events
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
import unittest

from scripts import nir4_protocol, review2
from scripts.audit_sberquad import digest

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


if __name__ == "__main__":
    unittest.main()
