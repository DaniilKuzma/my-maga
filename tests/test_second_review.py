"""The second review (SECOND_REVIEW.md; PLAN_SECOND_REVIEW.md; scripts/review2.py)."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from scripts import nir4_protocol, review2, review_fixes
from scripts.audit_sberquad import digest
from tests import needs

ROOT = review2.ROOT


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def revisions(path):
    """The SHA-256 of the registered revisions of a file of code (code_revision of the manifest of semester 4)."""
    return [e["revised_sha256"] for e in load(nir4_protocol.MANIFEST)["addenda"]
            if e.get("kind") == "code_revision" and e.get("path") == path]


class DefinitionsTest(unittest.TestCase):
    """Задача 1: the definitions of the analyses are pinned before they are counted."""

    def test_the_file_is_that_of_its_last_entry(self):
        """The last entry pins the file up to the sections of the third review; since PLAN_NIR4_FINISH.md, Задача 3а
        (rule 12) a section of the third review is pinned by its commit before the counting, without an entry: every
        section after the registered part is marked «третье ревью»."""
        entry = review2.last_entry(review2.DEFINITIONS_KEY)
        self.assertIsNotNone(entry, "the definitions are not registered (scripts/review2.py addendum)")
        self.assertEqual(entry["kind"], "protocol_addendum")
        text = (ROOT / review2.DEFINITIONS).read_text(encoding="utf-8")
        cut = text.find("\n## (с)")
        registered = text[:cut] if cut >= 0 else text
        self.assertEqual(entry["files_sha256"], {review2.DEFINITIONS: digest(registered.encode("utf-8"))})
        later = [line for line in text[len(registered):].splitlines() if line.startswith("## ")]
        self.assertTrue(all("третье ревью" in line for line in later), later)

    def test_line_endings_lf(self):
        for path in (review2.DEFINITIONS, "scripts/review2.py", "tests/test_second_review.py"):
            self.assertNotIn(b"\r\n", (ROOT / path).read_bytes(), path)


class LLMProtocolTest(unittest.TestCase):
    """Задачи 13–14: research/llm_protocol.md is pinned by its protocol_addendum before the evaluation corpora are read;
    the files of the check on an LLM are LF."""

    def test_the_protocol_is_that_of_its_last_entry(self):
        path = "research/llm_protocol.md"
        entry = review2.last_entry("llm_protocol")
        self.assertIsNotNone(entry, "the protocol of the LLM is not registered (scripts/review2.py addendum)")
        self.assertEqual(entry["kind"], "protocol_addendum")
        self.assertEqual(entry["files_sha256"].get(path), digest((ROOT / path).read_bytes()))

    def test_the_run_is_registered(self):
        """Задача 15: the entry llm_run pins analysis.json and runs.json; every answer was asked under the registered
        protocol; the analysis has no missing answer and the encoders equal measure_nir2.json."""
        entry = review2.last_entry("llm_run")
        self.assertIsNotNone(entry, "the runs of the LLM are not registered (scripts/review2.py addendum --kind llm_run)")
        self.assertEqual(entry["kind"], "llm_run")
        for path in ("outputs/nir4/review2/llm/analysis.json", "outputs/nir4/review2/llm/runs.json"):
            self.assertEqual(entry["files_sha256"].get(path), digest((ROOT / path).read_bytes()), path)
        protocol = review2.last_entry("llm_protocol")["files_sha256"]["research/llm_protocol.md"]
        runs = load(ROOT / "outputs/nir4/review2/llm/runs.json")["invocations"]
        self.assertTrue(runs and all(r["protocol_sha256"] == protocol for r in runs))
        analysis = load(ROOT / "outputs/nir4/review2/llm/analysis.json")
        self.assertEqual(analysis["protocol_sha256"], protocol)
        for corpus, part in analysis["corpora"].items():
            self.assertEqual(part["llm"]["measure"]["tests"], {"sberquad_val_eval": 680, "xquad_ru": 430,
                                                               "sberquad_train_free_a": 2090}[corpus])
            if "encoders_match_measure_nir2" in part:
                self.assertTrue(all(part["encoders_match_measure_nir2"].values()), corpus)
        self.assertNotIn('"raw"', (ROOT / "outputs/nir4/review2/llm/analysis.json").read_text(encoding="utf-8"))

    def test_the_analysis_again_from_the_cache(self):
        """Задача 15: the analysis made again from the cache (no model) gives the same bytes."""
        from scripts import llm_eval
        from tests import needs
        needs.require("outputs/nir4/review2/llm/cache/", *(path for path, _ in llm_eval.SUITES.values()))
        stored = ROOT / "outputs/nir4/review2/llm/analysis.json"
        ea = "sberquad_train_free_a" in load(stored)["corpora"]
        with tempfile.TemporaryDirectory() as folder:
            again, predictions = Path(folder) / "analysis.json", Path(folder) / "predictions"
            original, stored_predictions = llm_eval.relative, llm_eval.PREDICTIONS

            def relative(path):  # the predictions written to the temporary directory keep the path of the stored ones
                path = Path(path)
                if path.parent.exists() and path.parent.samefile(predictions):
                    return (stored_predictions / path.name).relative_to(ROOT).as_posix()
                return original(path)
            # the predictions go to a temporary directory and are compared with the stored files, which are never
            # written (THIRD_REVIEW.md, finding 7)
            with mock.patch.object(llm_eval.llm, "Generator", side_effect=AssertionError("the model is not loaded")), \
                    mock.patch.object(llm_eval, "PREDICTIONS", predictions), \
                    mock.patch.object(llm_eval, "relative", relative):
                llm_eval.analysis(ea=ea, output=again, write_predictions=True)
            for written in sorted(predictions.iterdir()):
                self.assertEqual(written.read_bytes(), (stored_predictions / written.name).read_bytes(), written.name)
            self.assertTrue(any(predictions.iterdir()))
            # the analysis names the SHA-256 of the definitions file, which later tasks extend by new sections
            # (Задача 19: (р)); the stored one must be a registered version of it, the rest the same bytes
            used = load(stored)["definitions"][review2.DEFINITIONS]
            registered = [e["files_sha256"][review2.DEFINITIONS] for e in load(nir4_protocol.MANIFEST)["addenda"]
                          if e.get("kind") == "protocol_addendum"
                          and str(e.get("key", "")).startswith(review2.DEFINITIONS_KEY)]
            self.assertIn(used, registered)
            current = digest((ROOT / review2.DEFINITIONS).read_bytes())
            self.assertEqual(again.read_bytes().replace(current.encode(), used.encode()), stored.read_bytes())

    def test_line_endings_lf(self):
        for path in ("research/llm_protocol.md", "nir4/llm.py", "scripts/llm_eval.py", "tests/test_llm_eval.py",
                     "requirements-llm.txt"):
            self.assertNotIn(b"\r\n", (ROOT / path).read_bytes(), path)


class WrappersTest(unittest.TestCase):
    """Задача 1: the commands of registration call those of scripts/review_fixes.py with the task «Второе ревью, …»."""

    def test_the_task(self):
        self.assertEqual(review2.task_of("Задача 3"), "Второе ревью, Задача 3")

    def test_the_new_script_is_code_of_semester_4(self):
        self.assertIn("scripts/review2.py", nir4_protocol.code_files())
        self.assertEqual(review_fixes.freezing("scripts/review2.py"), ["research/nir4_manifest.json"])

    def test_calls(self):
        task = "Второе ревью, Задача 7"
        cases = (
            (["revise", "--path", "nir4/jobs.py", "--task", "Задача 7", "--reason", "R"], review_fixes, "revise",
             (("nir4/jobs.py", task, "R"), {})),
            (["reference", "--task", "Задача 7"], review_fixes, "reference", ((task,), {})),
            (["documents", "--task", "Задача 7", "--reason", "R"], review_fixes, "register_documents",
             ((task, "R"), {})),
            (["definitions", "--task", "Задача 7", "--reason", "R"], nir4_protocol, "record_definitions",
             (("Задача 7: R", task), {})))
        for argv, module, name, expected in cases:
            with mock.patch.object(module, name, return_value=[]) as called, mock.patch("builtins.print"):
                review2.main(argv)
            self.assertEqual((called.call_args.args, called.call_args.kwargs), expected, name)

    def test_the_series(self):
        """PLAN_NIR4_FINISH.md, rule 1: --series "Доработка комплекса" names the entries «Доработка комплекса, Задача N»;
        without it the series is «Второе ревью»."""
        self.assertEqual(review2.task_of("Задача 2", review2.FINISH), "Доработка комплекса, Задача 2")
        task, series = "Доработка комплекса, Задача 1", ["--series", "Доработка комплекса"]
        cases = (
            (["revise", "--path", "nir4/jobs.py", "--task", "Задача 1", "--reason", "R", *series], review_fixes,
             "revise", (("nir4/jobs.py", task, "R"), {})),
            (["reference", "--task", "Задача 1", *series], review_fixes, "reference", ((task,), {})),
            (["documents", "--task", "Задача 1", "--reason", "R", *series], review_fixes, "register_documents",
             ((task, "R"), {})),
            (["definitions", "--task", "Задача 1", "--reason", "R", *series], nir4_protocol, "record_definitions",
             (("Задача 1: R", task), {})))
        for argv, module, name, expected in cases:
            with mock.patch.object(module, name, return_value=[]) as called, mock.patch("builtins.print"):
                review2.main(argv)
            self.assertEqual((called.call_args.args, called.call_args.kwargs), expected, name)
        with mock.patch.object(nir4_protocol, "add_addenda", return_value=[]) as called, mock.patch("builtins.print"):
            review2.main(["addendum", "--kind", "correction", "--key", "k", "--task", "Задача 1", "--reason", "R",
                          *series])
        entries, recorded = called.call_args.args
        self.assertEqual((entries[0]["reason"], recorded), (f"{task}: R", task))


class AddendumTest(unittest.TestCase):
    """Задача 1: `addendum` writes one entry with files_sha256 into (a copy of) the manifest of semester 4."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.manifest = Path(self.folder.name) / "nir4_manifest.json"
        shutil.copyfile(nir4_protocol.MANIFEST, self.manifest)
        self.before = load(self.manifest)

    def tearDown(self):
        self.folder.cleanup()

    def add(self, kind="correction", key="k", files=(review2.DEFINITIONS,), fields=None, reason="причина"):
        return review2.addendum(kind, key, "Задача 2", reason, files, fields, manifest=self.manifest)

    def test_the_entry(self):
        added = self.add(fields={"totals": {"n": 1}})
        document = load(self.manifest)
        self.assertEqual(document["addenda"][:-1], self.before["addenda"])
        entry = document["addenda"][-1]
        self.assertEqual(added, [entry])
        self.assertEqual({k: entry[k] for k in ("kind", "key", "reason", "task", "totals", "files_sha256")},
                         {"kind": "correction", "key": "k", "reason": "Второе ревью, Задача 2: причина",
                          "task": "Второе ревью, Задача 2", "totals": {"n": 1},
                          "files_sha256": {review2.DEFINITIONS: digest((ROOT / review2.DEFINITIONS).read_bytes())}})
        self.assertIn("recorded_at_utc", entry)
        self.assertEqual(review2.last_entry("k", manifest=self.manifest), entry)

    def test_once(self):
        self.add(fields={"totals": {"n": 1}})
        self.assertEqual(self.add(fields={"totals": {"n": 1}}), [])  # the same entry: nothing added
        with self.assertRaisesRegex(SystemExit, "already hold a different"):
            self.add(fields={"totals": {"n": 2}})
        self.add(key="k-2", fields={"totals": {"n": 2}})
        self.assertEqual(review2.last_entry("k", manifest=self.manifest)["key"], "k-2")
        self.assertEqual(len(load(self.manifest)["addenda"]), len(self.before["addenda"]) + 2)

    def test_refused(self):
        for kind in ("code_revision", "documents", "definitions", "anything"):
            with self.assertRaisesRegex(SystemExit, "not a kind of this plan"):
                self.add(kind=kind)
        with self.assertRaisesRegex(SystemExit, "may not set"):
            self.add(fields={"files_sha256": {}})
        with self.assertRaisesRegex(SystemExit, "no such file"):
            self.add(files=("research/missing.md",))
        with self.assertRaisesRegex(SystemExit, "outside the project"):
            self.add(files=(str(self.manifest),))
        self.assertEqual(load(self.manifest), self.before)


class NewKindsTest(unittest.TestCase):
    """PLAN_SECOND_REVIEW.md, rule 4: the kinds new to the manifest of semester 4 (protocol_addendum; llm_run of Задача
    15) are accepted by scripts/nir4_protocol.py verify and by the test of the snapshot."""

    def entries(self):
        files = {review2.DEFINITIONS: digest((ROOT / review2.DEFINITIONS).read_bytes())}
        return [{"kind": kind, "key": f"test_{kind}", "reason": "тест", "files_sha256": files, "task": "тест",
                 "recorded_at_utc": "2099-01-01T00:00:00+00:00"} for kind in ("protocol_addendum", "llm_run")]

    @needs.udpipe  # verify reads the frozen environment, the model of UDPipe among it (the first CI run, Задача 21)
    def test_verify(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = Path(folder) / "nir4_manifest.json"
            document = load(nir4_protocol.MANIFEST)
            document["addenda"].extend(self.entries())
            manifest.write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            self.assertEqual(nir4_protocol.verify(manifest), nir4_protocol.verify())

    def snapshot_test(self, entries):
        from tests import test_nir4_snapshot
        case = test_nir4_snapshot.SnapshotTest("test_the_entries_after_the_snapshot")
        result = unittest.TestResult()
        with mock.patch.object(test_nir4_snapshot.SnapshotTest, "later", lambda self: entries):
            case.run(result)
        self.assertEqual(result.skipped, [], "the snapshot of semester 4 is not written")
        return result.wasSuccessful()

    def test_the_test_of_the_snapshot(self):
        self.assertTrue(self.snapshot_test(self.entries()))
        wrong = [{**self.entries()[0], "files_sha256": {"README.md": digest((ROOT / "README.md").read_bytes())}}]
        self.assertFalse(self.snapshot_test(wrong))  # a file of the snapshot is checked strictly



def record(source, s_em, s_f1, test, t_em, t_f1, divergence=None, start=0, context="cluster"):
    """A prediction record of NIR-2 with the fields the variants read (the scores are given, not computed)."""
    from nir2.oracle import correct
    return {"source_prediction": {"text": source}, "test_prediction": {"text": test, "start": start,
                                                                       "end": start + len(test)},
            "source_em": s_em, "source_f1": s_f1, "test_em": t_em, "test_f1": t_f1,
            "source_correct": correct(s_em, s_f1), "violation": correct(s_em, s_f1) and not correct(t_em, t_f1),
            "divergence": divergence, "context_cluster": context}


class VariantsTest(unittest.TestCase):
    """Задача 2: research/second_review_definitions.md (а), (б) on synthetic records with known answers."""

    gold = {"source_golds": ["в 1884 году"], "mapped": [{"text": "в 1884 году", "start": 10, "end": 21}]}

    def variants(self, *args, **kwargs):
        return review2.variants(record(*args, **kwargs), self.gold)

    def test_trimmed_and_nested(self):
        self.assertEqual(review2.trimmed(" «1884», ", 5, 14), (7, 11))
        self.assertTrue(review2.nested({"text": "1884", "start": 12, "end": 16}, self.gold["mapped"]))
        self.assertTrue(review2.nested({"text": "в 1884 году,", "start": 10, "end": 22}, self.gold["mapped"]))
        self.assertTrue(review2.nested({"text": "родился в 1884 году", "start": 2, "end": 21}, self.gold["mapped"]))
        self.assertFalse(review2.nested({"text": "году родился", "start": 17, "end": 29}, self.gold["mapped"]))
        with self.assertRaises(ValueError):
            review2.trimmed("abc", 0, 5)

    def test_soft_score(self):
        self.assertEqual(review2.soft_score("1884", ["в 1884 году"]), (1.0, 1.0))
        self.assertEqual(review2.soft_score("в 1884 г.", ["1884 году"]), (1.0, 1.0))
        self.assertEqual(review2.soft_score("XIX веке", ["в XIX в."]), (1.0, 1.0))
        self.assertEqual(review2.soft_score("", ["в 1884 году"]), (0.0, 0.0))
        # a gold without soft tokens keeps its norm tokens; the answer does not (the definition, (а) V5)
        self.assertEqual(review2.soft_score("в", ["в"]), (0.0, 0.0))
        self.assertEqual(review2.soft_score("в году", ["в"]), (0.0, 0.0))
        self.assertEqual(review2.soft_score("1884", ["в", "1884 году"]), (1.0, 1.0))
        self.assertEqual(review2.soft_score("Германии", ["в Германии"]), (1.0, 1.0))

    def test_a_small_drop_at_the_boundary(self):
        """«1884 году» (F1 0,8, correct) -> «1884» (F1 0,5, not): V0 only; nested, so not V2; soft EM, so not V5."""
        found = self.variants("1884 году", 0.0, 0.8, "1884", 0.0, 0.5, "boundary_shift", start=12)
        self.assertEqual({k: v[1] for k, v in found.items()},
                         {"V0": True, "V1": False, "V2": False, "V3": False, "V4": False, "V5": False, "V6": False})

    def test_a_large_drop(self):
        """EM 1 -> F1 0 on another span: a violation by every variant."""
        found = self.variants("в 1884 году", 1.0, 1.0, "Москве", 0.0, 0.0, "wrong_span", start=30)
        self.assertEqual({k for k, v in found.items() if v[1]}, set(review2.VARIANTS))

    def test_thresholds(self):
        drop = self.variants("1884 году", 0.0, 0.8, "году", 0.0, 0.4, "boundary_shift", start=17)
        self.assertEqual((drop["V1"][1], drop["V6"][1], drop["V3"][1]), (True, True, True))
        exact = self.variants("1884 году", 0.0, 0.84, "году", 0.0, 0.5, "wrong_span", start=40)
        self.assertTrue(exact["V1"][1])  # a drop of exactly 0,34 is large
        em_only = self.variants("в 1884 году", 1.0, 1.0, "в 1884 году,", 0.0, 0.9, "both_correct")
        self.assertEqual((em_only["V0"][1], em_only["V4"]), (False, (True, True)))
        low = self.variants("году", 0.0, 0.5, "Москве", 0.0, 0.0, "wrong_span", start=30)
        self.assertEqual((low["V0"], low["V3"]), ((False, False), (True, True)))  # V3: correct at 0,5

    def test_a_shift_not_nested_stays_in_v2(self):
        found = self.variants("1884 году", 0.0, 0.8, "году родился", 0.0, 0.4, "boundary_shift", start=17)
        self.assertTrue(found["V2"][1])

    def test_length_and_date(self):
        self.assertEqual([review2.length_class([g]) for g in ("1884", "в 1884", "в 1884 году", "a b c d",
                                                              "a b c d e f")], ["1", "2", "3", "4-5", "6+"])
        self.assertTrue(review2.date_pattern("1884 году", "1884"))
        self.assertTrue(review2.date_pattern("в 1884 году,", "«1884»"))
        self.assertFalse(review2.date_pattern("1884 году", "1884 г"))
        self.assertFalse(review2.date_pattern("18841 году", "18841"))
        self.assertFalse(review2.date_pattern("1884 веке", "1884"))

    def test_layer_measure(self):
        from nir2 import metrics
        rows = []
        cases = [(("1884 году", 0.0, 0.8, "1884", 0.0, 0.5, "boundary_shift"), 12, "a"),
                 (("в 1884 году", 1.0, 1.0, "Москве", 0.0, 0.0, "wrong_span"), 30, "b"),
                 (("Москве", 0.0, 0.0, "в 1884 году", 1.0, 1.0, "improved"), 10, "c"),
                 (("в 1884 году", 1.0, 1.0, "в 1884 году", 1.0, 1.0, None), 10, "d")]
        for args, start, context in cases:
            r = record(*args, start=start, context=context)
            r.update(consistent=args[0] == args[3], family="time_group_move", position="sentence_start",
                     layers=["ALLOW"], degradation=round(r["test_f1"] - r["source_f1"], 6))
            row = {k: r[k] for k in ("context_cluster", "family", "position", "layers", "divergence", "source_em",
                                     "source_f1", "test_em", "test_f1", "violation", "source_correct", "consistent",
                                     "degradation")}
            for name, (ok, v) in review2.variants(r, self.gold).items():
                row[f"ok_{name}"], row[f"v_{name}"] = ok, v
            row.update(length="3", golds=1, date=row["v_V0"] and review2.date_pattern(args[0], args[3]))
            rows.append(row)
        found = review2.layer_measure(metrics.Corpus({"a", "b", "c", "d"}, count=200), rows)
        self.assertEqual((found["transitions"]["down"], found["transitions"]["up"], found["small_drops"]), (2, 1, 1))
        self.assertEqual(found["drop_bins"], {"(-0.2, 0)": 0, "[-0.34, -0.2]": 1, "(-0.5, -0.34)": 0,
                                              "[-0.8, -0.5]": 0, "(-1, -0.8)": 0, "-1": 1})
        self.assertEqual((found["source_em_1"], found["test_f1_0"], found["date_pattern"]), (1, 1, 1))
        self.assertEqual((found["variants"]["V0"]["violations"], found["variants"]["V0"]["source_correct"]), (2, 3))
        self.assertEqual(found["variants"]["V0"]["violation_rate"]["value"], 0.6667)
        self.assertTrue(found["variants"]["V0"]["violation_rate"]["low_data"])
        self.assertEqual(found["by_gold_length"]["3"]["V1"], 1)
        self.assertEqual(found["empty"]["violations"], 0)


class MeasureNir2Test(unittest.TestCase):
    """Задача 2: the stored result reproduces the records (V0) and is the registered file."""

    def test_the_result(self):
        document = load(review2.MEASURE_NIR2)
        self.assertTrue(document["reproduced"])
        self.assertTrue(all(all(p["reproduced"].values()) for p in document["pairs"]))
        self.assertEqual({c: t["violations"] for c, t in document["totals_allow"].items()},
                         {"sberquad_val_eval": 80, "xquad_ru": 44, "sberquad_train_free": 425})
        entry = review2.last_entry("violation_measure_nir2")
        self.assertIsNotNone(entry, "not registered (scripts/review2.py measure-nir2 --register)")
        path = review2.MEASURE_NIR2.relative_to(ROOT).as_posix()
        self.assertEqual(entry["files_sha256"], {path: digest(review2.MEASURE_NIR2.read_bytes())})


class VariantViewTest(unittest.TestCase):
    """Задача 3: the fields of a variant are put into a record of NIR-2 in memory."""

    item = {"source_golds": ["в 1884 году"], "mapped": [{"text": "в 1884 году", "start": 10, "end": 21}],
            "primary": {"group": {"start": 40, "end": 50}},
            "certificate": {"character_map": {"runs": [{"source_start": 0, "source_end": 60, "target_start": 0}]}}}

    def full(self, *args, **kwargs):
        r = record(*args, **kwargs)
        from nir2.oracle import correct
        r.update(test_correct=correct(r["test_em"], r["test_f1"]), consistent=args[0] == args[3], test_id="t",
                 test_prediction={**r["test_prediction"], "empty": False})
        return r

    def test_subsets_change_the_violation_only(self):
        r = self.full("1884 году", 0.0, 0.8, "1884", 0.0, 0.5, "boundary_shift", start=12)
        self.assertIs(review2.variant_view(r, self.item, "V0"), r)
        for name in ("V1", "V2", "V6"):
            view = review2.variant_view(r, self.item, name)
            self.assertEqual({k: v for k, v in view.items() if v != r[k]}, {"violation": False})

    def test_own_correctness_and_divergence(self):
        """V4: «в 1884 году» (EM 1) -> «в 1884 году и» (EM 0, F1 0,86) is a violation of type boundary_shift; under V0
        the pair is both_correct."""
        r = self.full("в 1884 году", 1.0, 1.0, "в 1884 году и", 0.0, 0.857143, "both_correct", start=10)
        view = review2.variant_view(r, self.item, "V4")
        self.assertEqual((view["violation"], view["source_correct"], view["test_correct"], view["divergence"]),
                         (True, True, False, "boundary_shift"))
        improved = self.full("1884 году", 0.0, 0.8, "в 1884 году", 1.0, 1.0, "both_correct", start=10)
        self.assertEqual(review2.variant_view(improved, self.item, "V4")["divergence"], "improved")
        other = self.full("в 1884 году", 1.0, 1.0, "Москве", 0.0, 0.0, "wrong_span", start=42)
        self.assertEqual(review2.variant_view(other, self.item, "V3")["divergence"], "inside_moved_group")

    def test_narrowed_key(self):
        key = {"cap": 5, "groups": {"g": {"corpus": "c", "suite": "S2", "layer": "ALLOW", "model": "m", "violations": 3,
                                          "inclusion_probability": 0.5,
                                          "items": [{"test_id": "a"}, {"test_id": "b"}]}}}
        narrowed = review2.narrowed_key(key, {("c", "S2", "ALLOW", "m"): {"a", "z"}})
        self.assertEqual(narrowed["groups"]["g"]["items"], [{"test_id": "a"}])
        self.assertEqual((narrowed["groups"]["g"]["violations"], narrowed["groups"]["g"]["inclusion_probability"]),
                         (2, 0.5))
        self.assertEqual(key["groups"]["g"]["violations"], 3)  # the key itself is not changed
        self.assertEqual(review2.narrowed_key(key, {})["groups"]["g"]["items"], [])

    def test_b4_boundary(self):
        models = {"a": {"most_frequent": "boundary_shift", "verdict": "подтверждено"},
                  "b": {"most_frequent": "boundary_shift", "verdict": "не подтверждено"},
                  "c": {"most_frequent": "empty", "verdict": "подтверждено"}}
        self.assertEqual(review2.b4_boundary(models), {"most_frequent_boundary_shift": 2,
                                                       "confirmed_boundary_shift": 1, "models": 3})


class VerdictsNir2Test(unittest.TestCase):
    """Задача 3: V0 reproduces the records; the stored result is the registered file."""

    def test_the_result(self):
        document = load(review2.VERDICTS_NIR2)
        self.assertEqual(document["reproduced"], {"main_reading": True, "extension_reading": True,
                                                  "extension_conclusions": True, "main_questions": True})
        self.assertEqual(set(document["variants"]), set(review2.VARIANTS))
        stored = load(ROOT / "outputs/nir2/extension/conclusions.json")["questions"]
        v0 = document["variants"]["V0"]["summary"]
        self.assertEqual(v0["B2_prime"]["sberquad_val_eval"]["verdict"], stored["B2_prime"]["verdict"])
        for name in ("V3", "V4", "V5"):
            self.assertIsNone(document["variants"][name]["summary"]["B3"])
        entry = review2.last_entry("verdicts_by_measure")
        self.assertIsNotNone(entry, "not registered (scripts/review2.py verdicts-nir2 --register)")
        path = review2.VERDICTS_NIR2.relative_to(ROOT).as_posix()
        self.assertEqual(entry["files_sha256"], {path: digest(review2.VERDICTS_NIR2.read_bytes())})



class StrictNir3Test(unittest.TestCase):
    """Задача 4: the strict violations of the records of NIR-3 (definitions (л))."""

    def runs(self):
        run = {"searched": True, "source_correct": True, "skip": None, "queries": 9, "complete": False,
               "capped": None, "by_depth": {"1": 4, "2": 5}, "q": [2, 5, 7], "d": [1, 2, 2],
               "divergence": ["boundary_shift", "wrong_span", "boundary_shift"], "f1": [0.5, 0.0, 0.4],
               "source_f1": 0.8, "dates": [True, False, False]}
        return {("R1|P-base", "S2"): {3: run}, ("R1|P-base", "S0"): {3: {**run, "dates": None}}, "texts": {3: "x"}}

    def test_strict(self):
        self.assertEqual([review2.strict(n, 0.8, 0.5) for n in review2.STRICT], [True, False, False])
        self.assertEqual([review2.strict(n, 0.84, 0.5) for n in review2.STRICT], [True, True, False])
        self.assertEqual([review2.strict(n, 1.0, 0.4) for n in review2.STRICT], [True, True, True])
        self.assertFalse(review2.strict("V1", None, 0.0))

    def test_view_keeps_the_strict_violations(self):
        runs = self.runs()
        self.assertEqual(review2.strict_view(runs, "V0")[("R1|P-base", "S2")][3]["q"], [2, 5, 7])
        v1 = review2.strict_view(runs, "V1")[("R1|P-base", "S2")][3]
        self.assertEqual((v1["q"], v1["d"], v1["divergence"]), ([5, 7], [2, 2], ["wrong_span", "boundary_shift"]))
        self.assertEqual(review2.strict_view(runs, "V6")[("R1|P-base", "S0")][3]["q"], [5, 7])
        self.assertNotIn("texts", review2.strict_view(runs, "V1"))
        self.assertEqual(v1["queries"], 9)

    def test_s2_shares(self):
        shares = review2.s2_shares(self.runs())
        self.assertEqual(shares, {"R1|P-base": {"V0": 3, "V1": 2, "V6": 2, "small_drops": 1, "date_pattern": 1,
                                                "boundary_shift": 2, "small_drops_boundary_shift": 1}})

    def test_transfer(self):
        transfer = [{"state_id": "s", "input_index": 3, "answers": {"a": {"correct": False, "em": 0.0, "f1": 0.5},
                                                                    "b": {"correct": True, "em": 1.0, "f1": 1.0},
                                                                    "c": {"correct": False, "em": 0.0, "f1": 0.0}}}]
        source = {"a": {3: 0.8}, "b": {3: 1.0}, "c": {3: 1.0}}
        self.assertIs(review2.strict_transfer(transfer, source, "V0"), transfer)
        v1 = review2.strict_transfer(transfer, source, "V1")[0]["answers"]
        self.assertEqual({m: a["correct"] for m, a in v1.items()}, {"a": True, "b": True, "c": False})
        self.assertFalse(transfer[0]["answers"]["a"]["correct"])  # the records themselves are not changed


class MeasureNir3Test(unittest.TestCase):
    """Задача 4: V0 reproduces Ц1 and Ц6 of outputs/nir3/reading.json; the stored result is the registered file."""

    def test_the_result(self):
        document = load(review2.MEASURE_NIR3)
        self.assertEqual(document["reproduced"], {c: {"c1": True, "c6": True}
                                                  for c in ("sberquad_val_eval", "xquad_ru", "sberquad_train_free")})
        entry = review2.last_entry("violation_measure_nir3")
        self.assertIsNotNone(entry, "not registered (scripts/review2.py measure-nir3 --register)")
        path = review2.MEASURE_NIR3.relative_to(ROOT).as_posix()
        self.assertEqual(entry["files_sha256"], {path: digest(review2.MEASURE_NIR3.read_bytes())})



class C1SpendTest(unittest.TestCase):
    """Задача 5: the spending, the first violation and the exact sign test (definitions (в), (з), (м))."""

    def test_spend_and_first_violation(self):
        run = {"queries": 9, "q": [7, 3], "d": [2, 1]}
        self.assertEqual([review2.spend(run, b) for b in (8, 16)], [8, 9])
        self.assertEqual(review2.first_violation(run, 16), (3, 1))
        self.assertEqual(review2.first_violation(run, 2), None)

    def test_sign_test(self):
        four = review2.sign_test({"a": 1, "b": 2, "c": 1, "d": 1}, 0.01)
        self.assertEqual((four["discordant_contexts"], four["for_chain"], four["p"], four["verdict"], four["applies"]),
                         (4, 4, 0.0625, "not_shown", True))  # 4 : 0 is not shown at 2,5 %
        six = review2.sign_test({c: 1 for c in "abcdef"}, 0.01)
        self.assertEqual((six["p"], six["verdict"]), (0.015625, "above_0"))  # 6 : 0 is the least that is shown
        mixed = review2.sign_test({"a": 1, "b": -1, "c": 0, "d": 2}, 0.01)
        self.assertEqual((mixed["for_chain"], mixed["for_S0"], mixed["discordant_contexts"], mixed["p"]),
                         (2, 1, 3, 0.5))
        below = review2.sign_test({c: -1 for c in "abcdefg"}, -0.02)
        self.assertEqual((below["side"], below["verdict"]), ("S0", "below_0"))
        self.assertFalse(review2.sign_test({str(i): 1 for i in range(10)}, 0.1)["applies"])
        self.assertEqual(review2.sign_test({}, 0.0)["p"], 1.0)


class C1SpendResultTest(unittest.TestCase):
    """Задача 5: the protocol comparisons of Ц1 are reproduced; the stored result is the registered file."""

    def test_the_result(self):
        document = load(review2.C1_SPEND)
        self.assertTrue(document["reproduced"])
        self.assertEqual(set(document["corpora"]), {"sberquad_val_eval", "xquad_ru", "sberquad_train_free"})
        entry = review2.last_entry("c1_spend")
        self.assertIsNotNone(entry, "not registered (scripts/review2.py c1-spend --register)")
        path = review2.C1_SPEND.relative_to(ROOT).as_posix()
        self.assertEqual(entry["files_sha256"], {path: digest(review2.C1_SPEND.read_bytes())})



class C6ControlsTest(unittest.TestCase):
    """Задача 6: the baseline of the same question, the labels and the question level (definitions (г), (н))."""

    def observation(self, context, violated, asked, hit, label="sound", undecided=False, complete=True):
        return {"context": context, "donor": "d", "violated": violated, "asked": asked, "hit": hit,
                "asked_alt": asked - 1 if undecided else asked, "undecided": undecided, "complete": complete,
                "length": 2, "label": label}

    def test_question_comparison(self):
        from nir3 import reading
        boot = reading.Bootstrap(["a", "b", "c"], count=200)
        observations = [self.observation("a", True, 4, 1), self.observation("b", False, 2, 0),
                        self.observation("c", True, 0, 0)]  # no other state: left out
        found = review2.question_comparison(boot, observations)
        self.assertEqual((found["observations"], found["without_other_states"]), (2, 1))
        self.assertEqual(found["transfer"]["value"], 0.5)
        self.assertEqual(found["question_baseline"]["value"], 0.125)  # (1/4 + 0/2) / 2
        self.assertEqual(found["difference"]["value"], 0.375)
        self.assertEqual(found["verdict"], "insufficient_data")  # fewer than 20 observations
        undecided = [self.observation("a", False, 1, 1, undecided=True)]
        self.assertEqual(review2.question_comparison(boot, undecided, alt=True)["observations"], 0)
        self.assertEqual(review2.question_comparison(boot, [])["verdict"], "insufficient_data")

    def test_labels(self):
        observations = [self.observation("a", True, 1, 0, "defective_move"),
                        self.observation("a", True, 1, 0, "defective_move"),
                        self.observation("a", True, 1, 0, "sound"), self.observation("a", False, 1, 0, "sound"),
                        self.observation("a", True, 1, 0, review2.NOT_LABELLED)]
        found = review2.label_breakdown(observations)
        self.assertEqual(found["by_label"]["sound"], {"observations": 2, "transfers": 1, "share": 0.5})
        self.assertEqual((found["transfers_labelled"], found["transfers_from_defective_move"],
                          found["share_from_defective_move"]), (3, 2, 0.6667))

    def test_question_level(self):
        def run(q, searched=True, correct=True):
            return {"searched": searched, "source_correct": correct, "q": q}
        donor = {("R1|P-base", "S2"): {1: run([3]), 2: run([]), 3: run([5]), 4: run([2])}}
        recipient = {("R1|P-base", "S2"): {1: run([1]), 2: run([4]), 3: run([]), 4: run([1], correct=False)}}
        found = review2.question_level({"d": donor, "r": recipient}, "R1|P-base", "d", "r")
        self.assertEqual(found, {"questions": 3, "donor_violated": 2, "p_recipient_given_donor": 0.5,
                                 "p_recipient": 0.6667})


class C6ControlsResultTest(unittest.TestCase):
    """Задача 6: the protocol cells of Ц6 are reproduced; the stored result is the registered file."""

    def test_the_result(self):
        document = load(review2.C6_CONTROLS)
        self.assertTrue(document["reproduced"])
        self.assertEqual(len(document["summary"]), 6)
        self.assertEqual({k: v["anomalies"] for k, v in document["summary"].items()},
                         {k: 0 for k in document["summary"]})
        entry = review2.last_entry("c6_controls")
        self.assertIsNotNone(entry, "not registered (scripts/review2.py c6-controls --register)")
        path = review2.C6_CONTROLS.relative_to(ROOT).as_posix()
        self.assertEqual(entry["files_sha256"], {path: digest(review2.C6_CONTROLS.read_bytes())})



class StratifiedTotalTest(unittest.TestCase):
    """Задача 7: the stratified total of Horvitz–Thompson and its variance with the finite population correction (ж)."""

    def test_known_answer(self):
        strata = [(10, [1, 0]), (4, [1, 1, 0, 0])]  # the second stratum is reviewed whole: no variance
        total, variance = review2.stratified_total(strata, lambda e: e)
        self.assertEqual(total, 10 * 0.5 + 4 * 0.5)
        self.assertAlmostEqual(variance, 10 ** 2 * (1 - 2 / 10) * 0.5 / 2)  # s² = 0,5 at n = 2
        self.assertEqual(review2.stratified_total([(5, [1])], lambda e: e), (5.0, 0.0))

    def test_strata_bootstrap(self):
        draws = review2.strata_bootstrap([(10, [1, 1]), (3, [0, 1, 0])], {"y": lambda e: e}, count=500, seed=1)
        self.assertEqual(draws["y"].shape, (500,))
        self.assertTrue(((draws["y"] >= 10) & (draws["y"] <= 13)).all())  # the first stratum is constant


class StandardizedTest(unittest.TestCase):
    """Задача 7: (д) — the strata differences weighted by the weights of the observations of length ≥ 2."""

    def test_two_strata(self):
        from nir3 import reading
        boot = reading.Bootstrap(["a", "b"], count=200)

        def obs(context, mode, length, label, weight):
            return {"context": context, "mode": mode, "profile": "P-base", "defer": False, "length": length,
                    "label": label, "weight": weight}
        observations = [obs("a", "R1", 1, "sound", 1.0), obs("a", "R1", 2, "defective_move", 1.0),
                        obs("b", "R2", 1, "sound", 1.0), obs("b", "R2", 2, "sound", 3.0),
                        obs("b", "R2", 2, "defective_move", 1.0), obs("a", "R2", 3, "sound", 0.5)]
        found = review2.standardized(boot, observations)
        # R1: 1 − 0 = 1 at weight 1; R2: 1/4,5 − 0 at weight 4,5 -> (1 + 1) / 5,5
        self.assertEqual(found["value"], round(2 / 5.5, 4))
        self.assertEqual([s["stratum"] for s in found["strata"]], ["R1|P-base|False", "R2|P-base|False"])
        lonely = observations + [obs("a", "R1", 2, "sound", 1.0) | {"profile": "P-wide"}]
        self.assertEqual(review2.standardized(boot, lonely)["strata_left_out"], ["R1|P-wide|False"])


class C3HtResultTest(unittest.TestCase):
    """Задача 7: the comparisons of Ц3 and the estimates of NIR-3 are reproduced; the files are the registered ones."""

    def test_the_results(self):
        for path, key in ((review2.C3_STRATA, "c3_strata"), (review2.HT_INTERVALS, "ht_intervals")):
            self.assertTrue(load(path)["reproduced"], path)
            entry = review2.last_entry(key)
            self.assertIsNotNone(entry, f"not registered: {key}")
            relative = path.relative_to(ROOT).as_posix()
            self.assertEqual(entry["files_sha256"], {relative: digest(path.read_bytes())})
        ht = load(review2.HT_INTERVALS)["estimates"]["all|sound"]
        self.assertEqual((ht["total"], ht["ci95"]), (1497.7, [1432.1, 1563.3]))



class SmallNumbersTest(unittest.TestCase):
    """Задача 8: the zero-group case, the reading of a simulated comparison, the power of two shares (и), (к), (о)."""

    def test_zero_group(self):
        self.assertTrue(review2.zero_group(0, 5))
        self.assertTrue(review2.zero_group(9, 1))
        self.assertFalse(review2.zero_group(2, 9))
        self.assertFalse(review2.zero_group(0, 4))
        self.assertFalse(review2.zero_group(0, 0))

    def test_word(self):
        self.assertEqual(review2.word(0.001, 0.2, False), "above_0")
        self.assertEqual(review2.word(-0.2, -0.0001, False), "below_0")
        self.assertEqual(review2.word(0.0, 0.2, False), "not_shown")  # a bound of exactly 0 is not shown
        self.assertEqual(review2.word(0.1, 0.2, True), "insufficient_data")

    def test_power(self):
        self.assertAlmostEqual(review2.power_two_shares(0.3, 50, 0.3, 50), 0.05, places=3)  # no difference: alpha
        a, b = review2.power_two_shares(0.2, 100, 0.4, 100), review2.power_two_shares(0.4, 100, 0.2, 100)
        self.assertAlmostEqual(a, b)
        self.assertGreater(review2.power_two_shares(0.2, 400, 0.4, 400), a)
        self.assertAlmostEqual(a, 0.876, delta=0.002)  # 0,2 against 0,4 at 100 each, the formula of (и) by hand

    def test_simulation_of_a_small_structure(self):
        from nir2 import metrics
        records = []
        for c in range(30):
            for family in ("a", "b"):
                records.append({"context_cluster": f"c{c}", "source_correct": True, "violation": (c + len(family)) % 7 == 0,
                                "family": family, "position": "p"})
        corpus = metrics.Corpus({r["context_cluster"] for r in records}, count=200)
        structure = review2.Structure(corpus, records)
        self.assertEqual([structure.name(k) for k in range(len(structure.groups))],
                         ["family:a", "family:b", "position:p"])
        self.assertEqual(structure.pairs, [(0, 1)])
        found = review2.simulate(corpus, {"m": structure}, repeats=10, seed=1)
        entry = found["models"]["m"]["pairs"]["family:a - family:b"]
        self.assertEqual(entry["sizes"], [30, 30])
        self.assertEqual(entry["zero_group"] + entry["other"], 10)
        self.assertEqual(found["any_pair_majority"], 0.0)  # one model: the majority (3) never passes


class SmallNumbersResultTest(unittest.TestCase):
    """Задача 8: the vectorised reading reproduces nir2/reading.py::compare; the stored result is the registered file."""

    def test_the_result(self):
        document = load(review2.SMALL_NUMBERS)
        self.assertEqual(document["reproduced"], {"sberquad_val_eval": True, "xquad_ru": True})
        self.assertEqual(document["repeats"], 1000)
        entry = review2.last_entry("small_numbers")
        self.assertIsNotNone(entry, "not registered (scripts/review2.py bootstrap-calibration --register)")
        path = review2.SMALL_NUMBERS.relative_to(ROOT).as_posix()
        self.assertEqual(entry["files_sha256"], {path: digest(review2.SMALL_NUMBERS.read_bytes())})



class WordIntegrityScanTest(unittest.TestCase):
    """Задача 9: the categories of the scan and its stored result (research/method.md §20)."""

    def test_categories(self):
        self.assertEqual(review2.scan_category("outputs/main_experiment/xquad/M0/run.allowed.jsonl"), "main_experiment")
        self.assertEqual(review2.scan_category("outputs/nir2/eval/gen/xquad_ru/S2/run.allowed.jsonl"), "nir2_s2")
        self.assertEqual(review2.scan_category("outputs/nir2/extension/gen/sberquad_train_free/S2/run.allowed.jsonl"),
                         "nir2_s2")
        self.assertEqual(review2.scan_category("outputs/nir2/eval/gen/xquad_ru/S3/run.allowed.jsonl"), "other")
        self.assertEqual(review2.scan_category("outputs/nir3/eval/runs/xquad_ru/mbert_squad1/states.jsonl"), "nir3")
        self.assertEqual(review2.scan_category("outputs/nir4/eval/runs/x/generate/run.allowed.jsonl"), "nir4")
        self.assertEqual(review2.scan_category("outputs/generator/demo.allowed.jsonl"), "demonstration")

    def test_word_bag(self):
        self.assertEqual(review2.word_bag("В 1990 году Иван."), review2.word_bag("Иван в 1990 году."))
        self.assertNotEqual(review2.word_bag("Иван 1990х."), review2.word_bag("Иван 1990 х."))

    def test_the_result(self):
        document = load(review2.WORD_INTEGRITY_SCAN)
        self.assertEqual(document["totals"]["records_failed"], 0)
        self.assertEqual(document["totals"]["main_experiment_allow"], 6004)
        self.assertEqual(document["space_moves"]["admitted_failed"], 0)
        self.assertEqual(document["rejected_sample_review"]["false_alarm"], 0)
        # the checker of the scan is a registered revision of it (Задача 10 added validate, the rules unchanged)
        self.assertEqual(list(document["checker"]), ["scripts/check_word_integrity.py"])
        self.assertIn(document["checker"]["scripts/check_word_integrity.py"], revisions("scripts/check_word_integrity.py"))
        entry = review2.last_entry("word_integrity_scan")
        self.assertIsNotNone(entry, "not registered (scripts/review2.py word-integrity-scan --register)")
        path = review2.WORD_INTEGRITY_SCAN.relative_to(ROOT).as_posix()
        self.assertEqual(entry["files_sha256"], {path: digest(review2.WORD_INTEGRITY_SCAN.read_bytes())})



class WordIntegrityPipelineTest(unittest.TestCase):
    """Задача 10: the copy of a run under another directory name, and the stored result of the equivalence."""

    def test_relocated(self):
        with tempfile.TemporaryDirectory() as temp:
            before, target = Path(temp) / "before", Path(temp) / "target"
            (before / "test").mkdir(parents=True)
            suite = b"outputs/nir4/a/b/test/suite.jsonl\n"
            (before / "test/suite.jsonl").write_bytes(suite)
            (before / "test/stage.json").write_text(json.dumps(
                {"outputs": {"outputs/nir4/a/b/test/suite.jsonl": digest(suite)}}), encoding="utf8")
            (before / "test/blob.bin").write_bytes(b"\x00\x01")
            changed = review2.relocated(before, target, "outputs/nir4/a/b", "outputs/nir4/c")
            moved = (target / "test/suite.jsonl").read_bytes()
            self.assertEqual(moved, b"outputs/nir4/c/test/suite.jsonl\n")
            self.assertEqual(load(target / "test/stage.json"),
                             {"outputs": {"outputs/nir4/c/test/suite.jsonl": digest(moved)}})
            self.assertEqual((target / "test/blob.bin").read_bytes(), b"\x00\x01")
            self.assertEqual(changed, 2)
            self.assertEqual((before / "test/suite.jsonl").read_bytes(), suite)

    def test_the_result(self):
        document = load(review2.WORD_INTEGRITY_EQUIVALENCE)
        self.assertTrue(document["equal"], document["problems"])
        self.assertTrue(document["against_before"]["equal"])
        self.assertEqual({h for s in document["against_before"]["outputs"].values() for h in s.values()}, {"bytes"})
        self.assertFalse(any(v for part in document["model_calls"].values() for v in part.values()))
        self.assertEqual(sum(c["records_failed"] for c in document["word_integrity_of_the_run"].values()), 0)
        spaces = document["stored_spaces_nir3"]  # the failures: real defects named in no record (a finding)
        self.assertGreater(spaces["states"], 0)
        self.assertEqual(spaces["words_changed"], spaces["failed"])
        self.assertEqual(spaces["named_in_records"], 0)
        self.assertEqual(sum(v["violations"] for v in spaces["affected_searches"].values()), 0)
        # the checker of the run: a recorded version of the file (frozen, or by a code revision: W5 came after it,
        # PLAN_NIR4_FINISH.md, Задача 6)
        manifest = load(nir4_protocol.MANIFEST)
        path = "scripts/check_word_integrity.py"
        recorded = {manifest["frozen"]["code_sha256"].get(path)} | {
            e["revised_sha256"] for e in manifest["addenda"] if e.get("kind") == "code_revision" and e["path"] == path}
        self.assertIn(document["checker"][path], recorded)
        self.assertEqual(list(document["checker"]), [path])
        entry = review2.last_entry("word_integrity_pipeline")
        self.assertIsNotNone(entry, "not registered (scripts/review2.py word-integrity-equivalence --register)")
        path = review2.WORD_INTEGRITY_EQUIVALENCE.relative_to(ROOT).as_posix()
        self.assertEqual(entry["files_sha256"], {path: digest(review2.WORD_INTEGRITY_EQUIVALENCE.read_bytes())})



class DetectorsUnchangedTest(unittest.TestCase):
    """Задача 11: the frames of dev and eval made again with the three detectors of semester 4, the guards in the
    registry, give the recorded codes and counters (method.md §18.6)."""

    def test_compare_frame(self):
        stored = [{"input_index": 0, "moves": [{"move_id": "m", "codes": {"a": ["x"], "b": []}}], "layer1": []}]
        again = [{"input_index": 0, "moves": [{"move_id": "m", "codes": {"a": ["x"], "b": ["y"]}}], "layer1": []}]
        self.assertEqual(review2.compare_frame(stored, again, ["a"])["moves"]["codes_differ"], 0)
        self.assertEqual(review2.compare_frame(stored, again, ["a", "b"])["moves"]["codes_differ"], 1)

    def test_the_result(self):
        document = load(review2.DETECTORS_UNCHANGED)
        self.assertTrue(document["equal"])
        for frame in document["frames"].values():
            self.assertEqual(frame["detectors_compared"], list(review2.SEMESTER_4_DETECTORS))
            self.assertTrue(frame["counts_equal"])
        self.assertIn("nir4/detectors/focus.py", document["code"])
        entry = review2.last_entry("detectors_unchanged")
        self.assertIsNotNone(entry, "not registered (scripts/review2.py detectors-unchanged --register)")
        path = review2.DETECTORS_UNCHANGED.relative_to(ROOT).as_posix()
        self.assertEqual(entry["files_sha256"], {path: digest(review2.DETECTORS_UNCHANGED.read_bytes())})


class GuardsScanTest(unittest.TestCase):
    """Задача 12 (definitions (п) and its two clarifications): the guards on the saved data, the review of the flagged
    moves, the acceptance of detector A read again (method.md §18.6)."""

    def test_round_robin_strata(self):
        def entry(focus=(), boundaries=()):
            return {"codes": {"focus": list(focus), "boundaries": list(boundaries)}}
        population = {("c", "space", i, f"m{i}"): entry(["focus_neighbor"]) for i in range(5)}
        population[("c", "space", 9, "m9")] = entry(["focus_neighbor"], ["local_start"])
        population[("c", "space", 8, "m8")] = entry([], ["local_start"])
        with mock.patch.object(review2, "REVIEW_LIMIT", 4):
            chosen, stratum = review2.review_strata(population)
        self.assertEqual(len(chosen), 4)
        self.assertEqual(len(set(chosen)), 4)
        self.assertEqual(set(stratum.values()), {"focus_neighbor", "local_start"})
        self.assertEqual(sum(1 for v in stratum.values() if v == "local_start"), 2)

    def test_wilson(self):
        self.assertIsNone(review2.wilson(0, 0))
        low, high = review2.wilson(51, 120)
        self.assertTrue(low < 51 / 120 < high)

    def test_text_match(self):
        self.assertEqual(review2.text_match("Абв где.", "Абв где."), "exact")
        self.assertEqual(review2.text_match("Абв где.", "абв где."), "case")
        self.assertEqual(review2.text_match("Абв где.", "Абв ге."), "other")

    def test_the_control(self):
        document = load(review2.CONTROL)
        self.assertTrue(document["equal_up_to_case"])
        for corpus in review2.GUARD_CORPORA:
            part = document["corpora"][corpus]
            self.assertEqual(part["questions"], review2.CONTROL_PER_CORPUS)
            self.assertEqual((part["only_stored"], part["only_again"]), (0, 0))
        entry = review2.last_entry("guards_enumeration_control")
        path = review2.CONTROL.relative_to(ROOT).as_posix()
        self.assertEqual(entry["key"], "guards_enumeration_control-2")
        self.assertEqual(entry["files_sha256"], {path: digest(review2.CONTROL.read_bytes())})

    def test_the_scan(self):
        document = load(review2.GUARDS_SCAN)
        for corpus, part in document["s2_allow"].items():
            self.assertLessEqual(part["not_matched_or_other_share"], 0.01, corpus)
        self.assertEqual(document["checks"]["strong_total"], 0)
        e = document["checks"]["e_13005"]
        self.assertEqual(e["allow_tests"], 6)
        self.assertGreater(e["boundaries"], 0)
        for part in document["chains"].values():
            self.assertEqual(part["not_derived"], 0)
        self.assertEqual(document["chains"]["nir3|confirmed"]["states"], 517)
        entry = review2.last_entry("guards_scan")
        self.assertIsNotNone(entry, "not registered")
        path = review2.GUARDS_SCAN.relative_to(ROOT).as_posix()
        self.assertEqual(entry["files_sha256"], {path: digest(review2.GUARDS_SCAN.read_bytes())})

    def test_the_review(self):
        directory = review2.GUARDS_REVIEW
        key = load(directory / "key.json")
        self.assertEqual(len(key["items"]), review2.REVIEW_LIMIT)
        self.assertEqual(digest((directory / "packet.jsonl").read_text(encoding="utf-8")), key["packet_sha256"])
        fields = {"item", "question", "gold_before", "gold_after", "answer_sentence_before", "answer_sentence_after",
                  "steps", "context_before", "context_after", "answers_before", "answers_after", "moved_before",
                  "moved_after"}
        for line in (directory / "packet.jsonl").read_text(encoding="utf-8").splitlines():
            self.assertEqual(set(json.loads(line)), fields)  # hidden: no codes, corpus, question number
        labels = [json.loads(line) for line in (directory / "labels.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([l["item"] for l in labels], [i["item"] for i in key["items"]])
        self.assertTrue(all(l["reviewer"] == "assistant" and l["independent"] is False for l in labels))
        document = load(review2.GUARDS_READING)
        self.assertFalse(document["independent"])
        self.assertEqual(document["all"]["items"], review2.REVIEW_LIMIT)
        self.assertEqual(document["labels_sha256"], digest((directory / "labels.jsonl").read_bytes()))
        entry = review2.last_entry("guards_review")
        self.assertIsNotNone(entry, "not registered")
        self.assertEqual(entry["files_sha256"][review2.GUARDS_READING.relative_to(ROOT).as_posix()],
                         digest(review2.GUARDS_READING.read_bytes()))

    def test_detector_a(self):
        document = load(review2.DETECTOR_A)
        half = document["flagged_half"]
        self.assertLessEqual(half["now"], half["former"])
        self.assertEqual(half["left_families"], {"argument_group_move": half["former"] - half["now"]})
        self.assertFalse(document["now"]["accepted"])
        self.assertLess(document["now"]["main"]["flagged"]["share"], 0.5)
        self.assertEqual(document["code"], {"nir4/detectors/predicate_attachment.py": digest(
            (ROOT / "nir4/detectors/predicate_attachment.py").read_bytes())})
        entry = review2.last_entry("detector_a_definition")
        path = review2.DETECTOR_A.relative_to(ROOT).as_posix()
        self.assertEqual(entry["files_sha256"], {path: digest(review2.DETECTOR_A.read_bytes())})


def relocation_record(source, answer, test, test_answer, start=None):
    """A synthetic test: the source context with `answer` at its first occurrence (or `start`), the test context with
    the certified answer `test_answer` at its last occurrence in `test`."""
    start = source.index(answer) if start is None else start
    return {"source": {"context": source, "answers": {"text": [answer], "answer_start": [start]}}, "context": test,
            "answers": {"text": [test_answer], "answer_start": [test.rindex(test_answer)]}}


class AnswerRelocationTest(unittest.TestCase):
    """Задача 19 (definitions (р)): the answer string searched again against the certified position."""

    def test_a_repeated_answer_string(self):
        # the group with another occurrence of the answer string moves before the certified one
        record = relocation_record("Иван поздравил Петра в день рождения Петра.", "Петра",
                                   "В день рождения Петра Иван поздравил Петра.", "Петра")
        [row] = review2.relocation_rows(record)
        self.assertEqual(row["exact"], (review2.MATCHED, review2.OTHER_OCCURRENCE))
        self.assertEqual(row["nocase"], (review2.MATCHED, review2.OTHER_OCCURRENCE))
        self.assertEqual((row["occurrences"], row["case_changed"], row["length"]), ("2", False, "1"))
        # the certified occurrence is not the first one already in the source: an error of the corpus, not introduced
        record = relocation_record("Анна дала Петру тетрадь, а Иван дал Петру книгу.", "Петру",
                                   "Анна дала Петру тетрадь, а Петру Иван дал книгу.", "Петру", start=36)
        [row] = review2.relocation_rows(record)
        self.assertEqual(row["exact"], (review2.OTHER_OCCURRENCE, review2.OTHER_OCCURRENCE))

    def test_the_case_changed_at_the_start(self):
        record = relocation_record("Летом Иван уехал.", "Летом", "Иван уехал летом.", "летом")
        [row] = review2.relocation_rows(record)
        self.assertEqual(row["exact"], (review2.MATCHED, review2.NOT_FOUND))
        self.assertEqual(row["nocase"], (review2.MATCHED, review2.MATCHED))
        self.assertTrue(row["case_changed"])
        self.assertEqual(row["occurrences"], "0")

    def test_a_moved_answer(self):
        record = relocation_record("Иван уехал в Москву в 1990 году.", "в Москву",
                                   "В 1990 году Иван уехал в Москву.", "в Москву")
        [row] = review2.relocation_rows(record)
        self.assertEqual(row["exact"], (review2.MATCHED, review2.MATCHED))
        self.assertEqual(row["length"], "2")
        # the answer itself moved to the start of the sentence: its first letter changes case
        record = relocation_record("Иван уехал в 1990 году.", "в 1990 году", "В 1990 году Иван уехал.", "В 1990 году")
        [row] = review2.relocation_rows(record)
        self.assertEqual(row["exact"], (review2.MATCHED, review2.NOT_FOUND))
        self.assertEqual(row["nocase"], (review2.MATCHED, review2.MATCHED))
        self.assertEqual(row["length"], "3")

    def test_counts(self):
        counts = review2.relocation_counts()
        review2.relocation_add(counts, review2.relocation_rows(relocation_record(
            "Иван поздравил Петра в день рождения Петра.", "Петра", "В день рождения Петра Иван поздравил Петра.",
            "Петра")), {"corpus": "x"})
        review2.relocation_add(counts, review2.relocation_rows(relocation_record(
            "Летом Иван уехал.", "Летом", "Иван уехал летом.", "летом")), {"corpus": "y"})
        review2.relocation_add(counts, review2.relocation_rows(relocation_record(
            "Анна дала Петру тетрадь, а Иван дал Петру книгу.", "Петру",
            "Анна дала Петру тетрадь, а Петру Иван дал книгу.", "Петру", start=36)), {"corpus": "x"})
        document = review2.relocation_document(counts)
        self.assertEqual((document["tests"], document["annotations"]), (3, 3))
        exact, nocase = document["exact"], document["nocase"]
        self.assertEqual(exact["test"], {"matched": 0, "other_occurrence": 2, "not_found": 1})
        self.assertEqual((exact["wrong"], exact["tests_wrong"], exact["introduced"], exact["source_not_matched"]),
                         (3, 3, 2, 1))
        self.assertEqual(nocase["test"], {"matched": 1, "other_occurrence": 2, "not_found": 0})
        self.assertEqual((nocase["wrong"], nocase["introduced"]), (2, 1))
        self.assertEqual(exact["source_to_test"], {"matched->not_found": 1, "matched->other_occurrence": 1,
                                                   "other_occurrence->other_occurrence": 1})
        self.assertEqual(document["by"]["corpus"]["x"]["exact"]["other_occurrence"], 2)
        self.assertEqual(document["by"]["case_changed"]["true"]["annotations"], 1)
        self.assertEqual(document["by"]["corpus"]["y"]["nocase"]["wrong_share"], 0.0)

    def test_kinds(self):
        chain = {"chain": {"corpus": "xquad_ru"}}
        self.assertEqual(review2.relocation_kind("outputs/main_experiment/xquad/M0/run.allowed.jsonl", {}),
                         "main_experiment")
        self.assertEqual(review2.relocation_corpus("outputs/main_experiment/xquad/M0/run.allowed.jsonl", {},
                                                   "main_experiment"), "main_experiment/xquad")
        path = "outputs/nir2/extension/gen/sberquad_train_free/S2/run.allowed.jsonl"
        self.assertEqual(review2.relocation_kind(path, {}), "nir2_s2")
        self.assertEqual(review2.relocation_corpus(path, {}, "nir2_s2"), "sberquad_train_free")
        self.assertEqual(review2.relocation_kind("outputs/nir2/eval/gen/xquad_ru/S3/run.allowed.jsonl", {}), "other")
        self.assertEqual(review2.relocation_kind("outputs/nir3/eval/runs/xquad_ru/m/states.jsonl", chain),
                         "nir3_states")
        self.assertEqual(review2.relocation_kind("outputs/nir3/search/nir2_dev/gen/run.allowed.jsonl", {}), "other")
        self.assertEqual(review2.relocation_kind("outputs/nir4/eval/runs/r/search/states.jsonl", chain), "nir4_states")
        self.assertEqual(review2.relocation_kind("outputs/nir4/eval/runs/r/generate/run.allowed.jsonl", {}), "other")
        self.assertIsNone(review2.relocation_kind("outputs/nir4/review2/equivalence_run/search/states.jsonl", chain))
        self.assertEqual(review2.relocation_corpus("outputs/nir4/eval/runs/r/search/states.jsonl", chain,
                                                   "nir4_states"), "xquad_ru")
        self.assertEqual([review2.occurrences("аааа", "аа"), review2.occurrences("абв", "г")], ["3+", "0"])

    def test_the_result(self):
        document = load(review2.ANSWER_RELOCATION)
        self.assertEqual(document["scope"], list(review2.RELOCATION_SCOPE))
        # 6004 ALLOW records of the main experiment (Задача 9); the configurations share tests (M0 … M2 ⊂ M2_L)
        self.assertEqual(document["categories"]["main_experiment"]["records"], 6004)
        self.assertEqual(document["categories"]["nir2_s2"]["tests"], 680 + 430 + 4391)
        self.assertEqual(document["categories"]["nir3_states"]["records"], 48347)
        for part in (document["all"], *document["categories"].values()):
            for search in review2.SEARCHES:
                self.assertEqual(sum(part[search]["test"].values()), part["annotations"])
                self.assertEqual(sum(part[search]["source"].values()), part["annotations"])
                self.assertLessEqual(part[search]["introduced"], part[search]["wrong"])
            # an exact occurrence is one regardless of case too: (б) misses no more than (а)
            self.assertGreaterEqual(part["exact"]["test"]["not_found"], part["nocase"]["test"]["not_found"])
        self.assertLessEqual(document["all"]["tests"], sum(document["categories"][k]["tests"]
                                                           for k in review2.RELOCATION_SCOPE))
        self.assertNotIn('"context"', json.dumps(document))  # counts only
        entry = review2.last_entry("answer_relocation")
        self.assertIsNotNone(entry, "not registered (scripts/review2.py answer-relocation --register)")
        path = review2.ANSWER_RELOCATION.relative_to(ROOT).as_posix()
        self.assertEqual(entry["files_sha256"], {path: digest(review2.ANSWER_RELOCATION.read_bytes())})


def eda_source_test(context, answer, new_context):
    """A synthetic first ALLOW test: the source row with one gold and the context of the test."""
    from scripts.audit_sberquad import canonical
    source = {"id": 7, "title": "t", "context": context, "question": "Кто уехал?",
              "answers": {"text": [answer], "answer_start": [context.index(answer)]}}
    return {"test_id": "first", "input_index": 3, "source": source, "question": source["question"],
            "source_sha256": digest(canonical(source)), "new_context": new_context, "layers": ["ALLOW"]}


class EdaBaselineTest(unittest.TestCase):
    """Задача 20 (research/eda_baseline_protocol.md): the EDA swap test, its checkers, the allocation of the review."""

    def test_changed_span(self):
        before = "Первое предложение. Иван в 1990 году уехал в Москву. Третье."
        after = "Первое предложение. В 1990 году Иван уехал в Москву. Третье."
        begin, stop = review2.changed_span(before, after)
        self.assertEqual(before[begin:stop], "Иван в 1990 году уехал в Москву.")

    def test_tokens_outside_the_golds(self):
        text = "Иван в 1990 году уехал в Москву."
        tokens = review2.eda_tokens(text, 0, len(text), [(text.index("Москву"), text.index("Москву") + 6)])
        self.assertEqual([text[a:b] for a, b in tokens], ["Иван", "в", "1990", "году", "уехал", "в"])

    def test_the_pair_is_seeded_and_different(self):
        text = "в в в Иван"
        tokens = review2.eda_tokens(text, 0, len(text), [])
        pair = review2.eda_pair(text, tokens, "abc")
        self.assertEqual(pair, review2.eda_pair(text, tokens, "abc"))
        self.assertNotEqual(text[slice(*pair[0])], text[slice(*pair[1])])
        self.assertIsNone(review2.eda_pair("в в", review2.eda_tokens("в в", 0, 3, []), "abc"))

    def test_the_swap_passes_both_checkers(self):
        from scripts import check_qa_export, check_word_integrity
        test = eda_source_test("Первое предложение. Иван в 1990 году уехал в Москву. Третье.", "Москву",
                               "Первое предложение. В 1990 году Иван уехал в Москву. Третье.")
        export, record, details = review2.eda_test(test, "sberquad_val_eval")
        self.assertEqual(check_qa_export.validate(export), 1)
        check_word_integrity.validate(export)
        context, new = test["source"]["context"], export["context"]
        self.assertEqual(sorted(context.split()), sorted(new.split()))  # two words exchanged, nothing else
        self.assertNotEqual(context, new)
        self.assertEqual(new[:20], context[:20])  # outside the sentence nothing moves
        self.assertEqual(new[export["answers"]["answer_start"][0]:][:6], "Москву")
        self.assertEqual((record["status"], record["layers"], record["primary"]["family"]), ("EDA", ["EDA"], "eda_swap"))
        self.assertEqual(details["sentence"], [20, 52])
        start, end = record["primary"]["group"]["start"], record["primary"]["group"]["end"]
        self.assertTrue(20 <= start < end <= 52)

    def test_a_swap_around_the_answer_maps_it(self):
        text = "Анна видела Ивана вчера."
        new, runs = review2.eda_swap(text, (0, 4), (18, 23))  # «Анна» and «вчера» around «Ивана»
        self.assertEqual(new, "вчера видела Ивана Анна.")
        self.assertEqual(new[review2.image(runs, 12):][:5], "Ивана")

    def test_allocation(self):
        self.assertEqual(review2.eda_allocation({"a": 10, "b": 20}), {"a": 10, "b": 20})
        self.assertEqual(review2.eda_allocation({"a": 90, "b": 30}), {"a": 45, "b": 15})
        places = review2.eda_allocation({"a": 1000, "b": 1})
        self.assertEqual((places["b"], sum(places.values())), (1, 60))
        self.assertEqual(sum(review2.eda_allocation({"a": 77, "b": 41}).values()), 60)

    def test_the_protocol_is_registered_first(self):
        entry = review2.last_entry(review2.EDA_KEY)
        self.assertIsNotNone(entry)
        self.assertEqual(entry["files_sha256"], {review2.EDA_PROTOCOL: digest((ROOT / review2.EDA_PROTOCOL).read_bytes())})
        self.assertNotIn(b"\r\n", (ROOT / review2.EDA_PROTOCOL).read_bytes())


class EdaBaselineResultTest(unittest.TestCase):
    """Задача 20: the stored result, the suites built again and the runs and the reading again from the cache."""

    def test_the_result(self):
        document = load(review2.EDA_RESULT)
        self.assertEqual(document["protocol"], {review2.EDA_PROTOCOL: digest((ROOT / review2.EDA_PROTOCOL).read_bytes())})
        self.assertEqual(document["problems"], [])
        for corpus, part in document["corpora"].items():
            build = part["build"]
            self.assertEqual(build["checkers"]["check_word_integrity"]["records_failed"], 0)
            self.assertEqual(build["checkers"]["check_qa_export"]["records"], build["tests"])
            self.assertEqual(sorted(part["models"]), sorted(review2.eda_models(corpus)))
        review = document["review"]
        self.assertFalse(review["independent"])
        self.assertLessEqual(document["packet"]["items"], review2.EDA_LIMIT)
        self.assertNotIn('"new_context"', json.dumps(document))  # counts, ids and hashes only
        entry = review2.last_entry("eda_baseline")
        self.assertIsNotNone(entry, "not registered (scripts/review2.py eda-baseline --register)")
        for path in (review2.EDA_RESULT, *(review2.EDA_REVIEW / n for n in ("packet.jsonl", "key.json", "reviews.json"))):
            self.assertEqual(entry["files_sha256"][path.relative_to(ROOT).as_posix()], digest(path.read_bytes()))
        reviews = load(review2.EDA_REVIEW / "reviews.json")
        self.assertEqual((reviews["reviewer"], reviews["independent"]), ("assistant", False))
        key = load(review2.EDA_REVIEW / "key.json")
        fields = {"item", "question", "gold_before", "gold_after", "sentence_before", "sentence_after", "answers",
                  "context", "new_context"}
        for line in (review2.EDA_REVIEW / "packet.jsonl").read_text(encoding="utf-8").splitlines():
            self.assertEqual(set(json.loads(line)), fields)  # hidden: model, corpus, layer, family
        self.assertEqual(set(reviews["reviews"]), {t["review_item"] for t in key["tests"].values()})

    def test_the_suites_built_again(self):
        from tests import needs
        needs.require(*(f"outputs/nir2/eval/suites/{c}/S2/suite.jsonl" for c in review2.EDA_CORPORA))
        builds = {c: v["build"] for c, v in load(review2.EDA_RESULT)["corpora"].items()}
        with tempfile.TemporaryDirectory() as folder:
            for corpus in review2.EDA_CORPORA:
                again = review2.eda_build(corpus, Path(folder) / corpus)
                self.assertEqual({k: again[k] for k in ("export_sha256", "suite_sha256", "tests")},
                                 {k: builds[corpus][k] for k in ("export_sha256", "suite_sha256", "tests")})

    def test_the_runs_and_the_reading_again_from_the_cache(self):
        """The runs made again from the cache (the model refused) give the same predictions; the result the same
        bytes."""
        from nir2 import runner
        from tests import needs
        needs.require("outputs/nir4/review2/eda/cache/", "outputs/nir4/review2/eda/runs/",
                      *(f"outputs/nir4/review2/eda/{c}/suite.jsonl" for c in review2.EDA_CORPORA))
        stored = load(review2.EDA_RESULT)

        def refused():
            raise AssertionError("the model is not loaded")
        with tempfile.TemporaryDirectory() as folder:
            for corpus in review2.EDA_CORPORA:
                for model in review2.eda_models(corpus):
                    manifest = runner.run(review2.EDA / corpus / "suite.jsonl", "suite", Path(folder) / corpus / model,
                                          runner.model_identity(model), refused, corpus, cache_dir=review2.EDA_CACHE)
                    self.assertEqual(manifest["invocations"][-1]["model_calls"], 0)
                    self.assertEqual(manifest["predictions_sha256"],
                                     stored["corpora"][corpus]["models"][model]["predictions_sha256"])
            again = Path(folder) / "eda_baseline.json"
            review2.eda_baseline(output=again)
            self.assertEqual(again.read_bytes(), review2.EDA_RESULT.read_bytes())


if __name__ == "__main__":
    unittest.main()
