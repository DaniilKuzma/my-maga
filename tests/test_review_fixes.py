"""Fixes of the independent review (REVIEW.md; PLAN_REVIEW_FIXES.md; scripts/review_fixes.py)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from scripts import review_fixes
from scripts.audit_sberquad import digest
from tests import needs

ROOT = review_fixes.ROOT
NIR4, NIR2, EXTENSION, NIR3 = review_fixes.MANIFESTS


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class ReviseTest(unittest.TestCase):
    """Задача 1: a revision goes into every manifest that freezes the path; the core of NIR-1 is refused."""

    def test_the_manifests_that_freeze_a_path(self):
        self.assertEqual(review_fixes.freezing("nir2/runner.py"), [NIR4, NIR2, EXTENSION, NIR3])
        self.assertEqual(review_fixes.freezing("scripts/nir2_eval.py"), [NIR4, NIR2, EXTENSION, NIR3])
        self.assertEqual(review_fixes.freezing("scripts/nir3_eval.py"), [NIR4, NIR3])
        self.assertEqual(review_fixes.freezing("nir4/jobs.py"), [NIR4])
        self.assertEqual(review_fixes.freezing("scripts/review_fixes.py"), [NIR4])  # a new file of semester 4
        self.assertEqual(review_fixes.freezing("tests/test_nir3_chain.py"), [])
        self.assertEqual(review_fixes.freezing("nir4/data/demo_reference.json"), [NIR4])  # code for the snapshot

    def test_refused(self):
        for path in ("nir1/generator.py", "nir1/ext/attachment.py", "scripts/audit_sberquad.py",
                     "scripts/check_qa_export.py", "scripts/generate_qa.py", "scripts/review_selection.py"):
            with self.assertRaisesRegex(SystemExit, "core of NIR-1"):
                review_fixes.revise(path, "тест", "тест")
        with self.assertRaisesRegex(SystemExit, "frozen by no manifest"):
            review_fixes.revise("tests/test_nir3_chain.py", "тест", "тест")
        with self.assertRaisesRegex(SystemExit, "no such file"):
            review_fixes.revise("nir3/missing.py", "тест", "тест")

    def test_written_entries(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for path in [*review_fixes.MANIFESTS, review_fixes.NIR1_MANIFEST]:
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_bytes((ROOT / path).read_bytes())
            result = review_fixes.revise("scripts/nir3_eval.py", "тест", "причина", root=root)
            current = digest((ROOT / "scripts/nir3_eval.py").read_bytes())
            self.assertEqual(result["revised_sha256"], current)
            for manifest in review_fixes.MANIFESTS:
                document, before = load(root / manifest), load(ROOT / manifest)
                if manifest in (NIR4, NIR3):
                    entry = document["addenda"][-1]
                    self.assertEqual(len(document["addenda"]), len(before["addenda"]) + 1)
                    self.assertEqual({k: entry[k] for k in ("kind", "task", "path", "frozen_sha256", "revised_sha256",
                                                            "reason")},
                                     {"kind": "code_revision", "task": "тест", "path": "scripts/nir3_eval.py",
                                      "frozen_sha256": before["frozen"]["code_sha256"].get("scripts/nir3_eval.py"),
                                      "revised_sha256": current, "reason": "причина"})
                else:
                    self.assertEqual(document, before)


class ReferenceTest(unittest.TestCase):
    """Задача 2 (decision of the user 08.10.2026): the reference of the demonstration is made again after a change of
    the code of the stages; its outputs must stay the same."""

    def test_the_path_of_the_reference(self):
        from scripts import nir4_install_check
        self.assertEqual(review_fixes.REFERENCE, nir4_install_check.REFERENCE.as_posix())

    def test_compare_references(self):
        old = load(ROOT / review_fixes.REFERENCE)
        self.assertEqual(review_fixes.compare_references(old, old), ({}, {}))
        new = json.loads(json.dumps(old))
        path = sorted(new["stages"]["search"]["code"])[0]
        new["stages"]["search"]["code"][path] = "0" * 64
        output = sorted(new["stages"]["read"]["outputs"])[0]
        new["stages"]["read"]["outputs"][output] = "1" * 64
        self.assertEqual(review_fixes.compare_references(old, new), ({"search": [path]}, {"read": [output]}))
        del new["stages"]["packet"]
        self.assertIn("packet", review_fixes.compare_references(old, new)[1])


class LineEndingCheckTest(unittest.TestCase):
    """Задача 4: the outputs of search and minimize may differ from the former reference by line endings only."""

    def references(self, files, former):
        new = {"stages": {"search": {"outputs": {p: digest(b) for p, b in files.items()}}, "read": {"outputs": {}}}}
        old = {"stages": {"search": {"outputs": {p: digest(b) for p, b in former.items()}}, "read": {"outputs": {}}}}
        return old, new

    def test_line_endings_and_the_hash_of_such_a_file(self):
        lines = b'{"a":1}\n{"b":2}\n'
        crlf = lines.replace(b"\n", b"\r\n")
        run = json.dumps({"searches_sha256": digest(lines)}).encode()
        former_run = json.dumps({"searches_sha256": digest(crlf)}).encode()
        files = {"s/searches.jsonl": lines, "s/search_run.json": run, "s/states.jsonl": b'{"c":3}\n'}
        former = {"s/searches.jsonl": crlf, "s/search_run.json": former_run, "s/states.jsonl": b'{"c":3}\n'}
        old, new = self.references(files, former)
        self.assertEqual(review_fixes.line_ending_check(old, new, files),
                         {"s/searches.jsonl": "line_endings", "s/search_run.json": "hash_of_line_endings"})
        former["s/searches.jsonl"] = b'{"a":1}\r\n{"b":3}\r\n'  # another record
        old, new = self.references(files, former)
        with self.assertRaisesRegex(ValueError, "more than line endings"):
            review_fixes.line_ending_check(old, new, files)
        old, new = self.references(files, files)
        old["stages"]["read"]["outputs"]["r.json"], new["stages"]["read"]["outputs"]["r.json"] = "0" * 64, "1" * 64
        with self.assertRaisesRegex(ValueError, "other stages"):
            review_fixes.line_ending_check(old, new, files)


@unittest.skipUnless(importlib.util.find_spec("natasha") is not None, "natasha not installed")
class CacheLegacyTest(unittest.TestCase):
    """Задача 5: a demonstration run whose caches are moved to the former layout; another run in the same root asks the
    model only when the legacy directories have no entry cache_legacy."""

    def test_legacy_directories_of_a_demonstration_run(self):
        from unittest import mock
        from nir2 import runner
        from nir4 import pipeline, registry, settings
        from scripts.audit_sberquad import canonical
        base = load(ROOT / "nir4/data/demo_settings.json")
        first = settings.normalize({**base, "profile": "P-base"})
        with tempfile.TemporaryDirectory() as temp:
            pipeline.run_stages(first, "search", root=temp)
            cache = Path(temp) / first["prediction_cache"] / registry.STUB
            legacy = []
            for directory in sorted({p.parent for p in cache.rglob("chunk-*.jsonl")}):
                if directory.name == "stub":  # <model>/<settings[:16]>/stub: the runner
                    for chunk in directory.glob("chunk-*.jsonl"):
                        chunk.rename(directory.parent / chunk.name)
                    directory.rmdir()
                    legacy.append(directory.parent)
                else:  # the oracle: back to the directory of its identity alone
                    old = cache / digest(canonical(registry.oracle_identity(registry.STUB)))[:16]
                    directory.rename(old)
                    legacy.append(old)
            entries = {}
            for directory in legacy:
                _, hashes = runner.read_chunks(directory)
                entries[runner.shown(directory)] = {"chunks": len(hashes),
                                                    "composition_sha256": runner.composition_sha256(hashes)}

            def calls(name, entries_):
                s = settings.normalize({**first, "name": name, "output": f"outputs/nir4/runs/{name}"})
                with mock.patch.object(runner, "legacy_entries", lambda: entries_):
                    manifests = pipeline.run_stages(s, "search", root=temp)
                run_dir = Path(temp) / s["output"]
                test = sum(i["model_calls"] for part in ("sources", "run")
                           for i in load(run_dir / "test" / part / "run.json")["invocations"])
                states = {load(run_dir / "test" / part / "run.json")["cache_legacy"]["status"]
                          for part in ("sources", "run")}
                return test, manifests["search"]["counts"]["model_calls"], states, manifests["search"]

            test, search, states, manifest = calls("with-entries", entries)
            self.assertEqual((test, search, states), (0, 0, {"read"}))
            self.assertTrue(manifest["cache_directory"].startswith(first["prediction_cache"] + "/stub/"))
            test, search, states, _ = calls("without-entries", {})
            self.assertGreater(test, 0)
            self.assertGreater(search, 0)
            self.assertEqual(states, {"no_entry"})


class ReadingRecheckTest(unittest.TestCase):
    """Задача 18 (REVIEW.md, finding 10): the registered words of В3, В4, В5 of NIR-2 and of its extension are those
    of the corrected mapping (REFUTED) on the stored readings — no interval of them lies below 0."""

    def test_nir2_words_are_the_registered_ones(self):
        rows = review_fixes.recheck_nir2()
        self.assertEqual(len(rows), 25)
        self.assertEqual([r for r in rows if not r["same"]], [])
        self.assertNotIn("below_0", {r["interval"] for r in rows})


class C2BudgetTest(unittest.TestCase):
    """Задача 19 (REVIEW.md, finding 5): S3 and S4 at the budgets of the protocol on synthetic records of two questions
    with known answers."""

    @staticmethod
    def record(strategy, index, queries, violations, combo=("R2", "P-wide"), searched=True):
        return {"strategy": strategy, "input_index": index, "mode": combo[0], "profile": combo[1],
                "searched": searched, "queries": queries,
                "violations": [{"query_index": q, "state_id": s} for q, s in violations]}

    def test_two_questions(self):
        records = [  # question 0: equal within 8, apart after; question 1: apart within 8; question 2: not searched
            self.record("S3", 0, 12, [(3, "a"), (10, "b")]), self.record("S4", 0, 20, [(3, "a"), (11, "c")]),
            self.record("S3", 1, 9, [(7, "d")]), self.record("S4", 1, 9, [(7, "e")]),
            self.record("S3", 2, 0, [], searched=False), self.record("S1", 0, 8, [(1, "f")]),
            self.record("S3", 3, 5, [], combo=("R1", "P-base"))]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "searches.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf8")
            found = review_fixes.directed_records(path, ("R2|P-wide",))
        s3, s4 = found["S3"]["R2|P-wide"], found["S4"]["R2|P-wide"]
        self.assertEqual(sorted(s3), [0, 1])
        self.assertTrue(review_fixes.same_at(s3[0], s4[0], 8))
        self.assertFalse(review_fixes.same_at(s3[0], s4[0], 16))   # 12 against 16 queries, other violations after 8
        self.assertFalse(review_fixes.same_at(s3[1], s4[1], 8))    # the same query index, another state
        self.assertTrue(review_fixes.same_at(s3[1], s4[1], 8, states=False))
        layers = {0: [10, 30, 0, 0], 1: [5, 20, 0, 0]}  # |S(1)| 10 and 5: room at 8 is 0 and 3
        counts = review_fixes.budget_counts(s3, s4, layers, (8, 16, 32))
        self.assertEqual(counts["8"], {"over_budget": 2, "s3_equals_s4": 1, "s3_equals_s4_share": 0.5,
                                       "s3_equals_s4_by_query_index": 2, "room_mean": 1.5, "room_zero": 1,
                                       "room_zero_share": 0.5})
        self.assertEqual((counts["16"]["over_budget"], counts["16"]["room_mean"]), (2, 8.5))
        self.assertEqual(counts["32"]["over_budget"], 1)  # 40 and 25 states: only question 0 exceeds 32


class AgainstFormerRunTest(unittest.TestCase):
    """Задача 21: the outputs of the equivalence run against the run of Задача 6 — equal bytes, equal with CRLF for LF
    (the appended JSONL of Задача 4), or different; the stages whose code changed."""

    def test_bytes_line_endings_and_differences(self):
        with tempfile.TemporaryDirectory() as temp:
            ours, theirs = Path(temp) / "ours", Path(temp) / "theirs"
            files = {"same.json": (b'{"a": 1}\n', b'{"a": 1}\n'), "lines.jsonl": (b"x\ny\n", b"x\r\ny\r\n"),
                     "other.jsonl": (b"x\n", b"z\n")}
            for stage in review_fixes.EQUIVALENCE_STAGES:
                for root, side in ((ours, 0), (theirs, 1)):
                    (root / stage).mkdir(parents=True)
                    outputs = {}
                    for name, data in files.items():
                        path = f"{stage}/{name}"
                        (root / path).write_bytes(data[side])
                        outputs[path] = digest(data[side])
                    code = {"nir3/chain.py": "new" if side == 0 and stage == "search" else "old"}
                    (root / stage / "stage.json").write_text(json.dumps({"outputs": outputs, "code": code}),
                                                             encoding="utf8")
            outputs, code = review_fixes.against_former_run(ours, theirs)
        self.assertEqual(outputs["search"], {"search/lines.jsonl": "line_endings", "search/other.jsonl": "differs",
                                             "search/same.json": "bytes"})
        self.assertEqual(code, {"generate": [], "test": [], "search": ["nir3/chain.py"], "minimize": []})


class AgainstPreReviewTest(unittest.TestCase):
    """Задача 21 (decision of the user 08.10.2026): the run of the corrected code against the run of the code before
    the review — equal outputs; only the CRLF of searches/minimizations of the former code and the hashes of them, and
    the code hashes, cache_directory and times of stage.json may differ."""

    def runs(self, temp, crlf_old=True, other_change=False):
        new, old = Path(temp) / "new", Path(temp) / "old"
        lines = b'{"q": 1}\n{"q": 2}\n'
        for root, is_old in ((new, False), (old, True)):
            files = {"search/searches.jsonl": lines.replace(b"\n", b"\r\n") if is_old and crlf_old else lines,
                     "search/states.jsonl": b'{"s": 1}\n' + (b'{"x": 1}\n' if is_old and other_change else b""),
                     "minimize/minimizations.jsonl": b'{"m": 1}\n', "generate/run.jsonl": b"{}\n",
                     "test/suite.jsonl": b"{}\n"}
            files["search/search_run.json"] = json.dumps({"searches_sha256": digest(files["search/searches.jsonl"])})\
                .encode("utf8")
            for path, data in files.items():
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_bytes(data)
            for stage in review_fixes.EQUIVALENCE_STAGES:
                outputs = {f"outputs/run/{p}": digest(d) for p, d in files.items() if p.startswith(stage + "/")}
                document = {"outputs": outputs, "status": "complete", "code": {"a.py": "old" if is_old else "new"},
                            "seconds": 1.0 if is_old else 2.0}
                if not is_old and stage == "search":
                    document["cache_directory"] = "outputs/nir4/cache/x/y"
                (root / stage / "stage.json").write_text(json.dumps(document), encoding="utf8")
        return new, old

    def test_equal_but_for_the_allowed_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            result = review_fixes.against_pre_review(*self.runs(temp))
        self.assertTrue(result["equal"], result)
        self.assertEqual(result["outputs"]["search"]["search/searches.jsonl"], "line_endings")
        self.assertEqual(result["outputs"]["search"]["search/search_run.json"], "hash_of_line_endings")

    def test_another_difference_is_not_equal(self):
        with tempfile.TemporaryDirectory() as temp:
            result = review_fixes.against_pre_review(*self.runs(temp, other_change=True))
        self.assertFalse(result["equal"])
        self.assertEqual(result["outputs"]["search"]["search/states.jsonl"], "differs")


class CaseCodesStrictTest(unittest.TestCase):
    """Задача 24: the strict criterion «only the codes of the case rule» on synthetic generator records — a recased
    candidate passes, a candidate that gains another code does not; a decision that collects the unchanged codes of a
    rejected candidate is listed apart."""

    @staticmethod
    def candidate(status, codes, context="Он жил в Твери.", occurrences=1):
        return {"context": context, "answer": {"text": "Твери"}, "mapped_answers": [{"text": "Твери",
                "exact_occurrences": occurrences}], "decision": {"status": status, "reason_codes": codes},
                "pre_quality_decision": {"status": status, "reason_codes": codes}}

    def test_strict_criterion(self):
        from unittest import mock
        from scripts import nir4_equivalence as eq
        old = [{"input_index": 0, "decision": {"status": "ALLOW", "reason_codes": []},
                "candidates": [self.candidate("ALLOW", []), self.candidate("REJECT", ["different_clause"])]},
               {"input_index": 1, "decision": {"status": "DEFER", "reason_codes": ["capitalization_conflict"]},
                "candidates": [self.candidate("DEFER", ["capitalization_conflict"])]},
               {"input_index": 2, "decision": {"status": "ALLOW", "reason_codes": []},
                "candidates": [self.candidate("ALLOW", [])]}]
        new = [{"input_index": 0, "decision": {"status": "DEFER", "reason_codes": ["uncertain_capital",
                                                                                 "different_clause"]},
                "candidates": [self.candidate("DEFER", ["uncertain_capital"], "он жил в твери.", 0),
                               self.candidate("REJECT", ["different_clause", "uncertain_capital"])]},
               {"input_index": 1, "decision": {"status": "DEFER", "reason_codes": ["uncertain_lowercase"]},
                "candidates": [self.candidate("DEFER", ["uncertain_lowercase"])]},
               {"input_index": 2, "decision": {"status": "DEFER", "reason_codes": ["crossed_boundary"]},
                "candidates": [self.candidate("DEFER", ["crossed_boundary"])]}]
        with tempfile.TemporaryDirectory() as temp:
            ours, theirs = Path(temp) / "run", Path(temp) / "nir2"
            for root, records in ((ours / "generate", new), (theirs, old)):
                root.mkdir(parents=True)
                (root / "run.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                                                encoding="utf8")
            with mock.patch.dict(eq.NIR2, {"generator": theirs}):
                document = review_fixes.case_codes_strict(ours)
        rows = {r["input_index"]: r for r in document["records"]}
        self.assertEqual(document["totals"]["differing_records"], 3)
        self.assertTrue(rows[0]["candidates_only_case_codes"])  # recased text and codes; the REJECT keeps its code
        self.assertFalse(rows[0]["record_only_case_codes"])     # the decision collects different_clause
        self.assertEqual(rows[0]["candidates"][1]["kept"], ["different_clause"])
        self.assertTrue(rows[1]["candidates_only_case_codes"] and rows[1]["record_only_case_codes"])
        self.assertFalse(rows[2]["candidates_only_case_codes"])  # another code than those of the case rule
        self.assertEqual(document["totals"]["record_exceptions"], [0, 2])


class CacheLegacyPlanTest(unittest.TestCase):
    """Задача 5: the plan of cache-legacy on a copy of a part of the cache tree in a temporary root."""

    def test_plan_on_a_copy(self):
        import shutil
        sources = ["outputs/nir3/cache/xlmr_large_sberquad/2ddc82556bed99b3",
                   "outputs/nir3/cache/xlmr_large_sberquad/e40d4799afa9698b"]
        needs.require(*sources)
        with tempfile.TemporaryDirectory() as temp:
            for source in sources:
                shutil.copytree(ROOT / source, Path(temp) / source)  # copy2: the dates of the chunks are kept
            new = Path(temp) / sources[0] / "ffa3f402"
            new.mkdir()
            (new / "chunk-000000.jsonl").write_text("{}\n", encoding="utf-8")  # the new layout: not legacy
            plan = review_fixes.cache_legacy(Path(temp))
            self.assertEqual(plan["unknown"], [])
            rows = {Path(e["path"]).name: e for e in plan["plan"]}
            self.assertEqual(sorted(rows), ["2ddc82556bed99b3", "e40d4799afa9698b"])
            runner_row, oracle_row = rows["2ddc82556bed99b3"], rows["e40d4799afa9698b"]
            self.assertEqual((runner_row["cache"], runner_row["reader"], oracle_row["cache"]), ("runner", "nir3", "oracle"))
            self.assertEqual([(w["adapter_sha256"][:8], w["chunks"]) for w in runner_row["written_by"]],
                             [("9732267f", 18)])
            self.assertFalse(runner_row["same_as_current"])
            self.assertTrue(oracle_row["same_as_current"])
            self.assertEqual(sum(1 for _ in (Path(temp) / sources[0]).glob("chunk-*.jsonl")), 18)  # nothing moved


class ScanR1CaseTest(unittest.TestCase):
    """Задача 3: the sign of the defect of the window of R1 on the synthetic move of Задача 2 (tests/test_nir3_chain.py)
    and on its control, where the sentence begins with a capital letter and the case does not change."""

    @classmethod
    def setUpClass(cls):
        from tests.test_nir3_chain import LOWER, lower_case_move
        cls.source, cls.move = LOWER, lower_case_move()
        from nir1.generator import compact_mapping
        from scripts import audit_sberquad as engine
        text = LOWER["context"].replace(". он", ". Он")
        context, positions, case = engine.move_with_map(text, 27, 35, 19, 16,
                                                        [{"text": "Он", "pos": "PRON", "start": 16, "end": 18}])
        cls.control_source = {**LOWER, "context": text}
        cls.control = {**cls.move, "context": context, "character_map": compact_mapping(positions),
                       "capitalization_changes": case}

    def former_record(self, move):
        """A move record as the former code wrote it: the window by the map only, the step of the source."""
        return {"move_id": move["move_id"], "family": move["family"], "step": 1, "window": [19, 36],
                "step_certificate": {"character_map": move["character_map"],
                                     "capitalization_changes": move["capitalization_changes"]}}

    def test_moves(self):
        self.assertEqual(review_fixes.former_window(self.move, self.source["context"]), (19, 36))
        self.assertTrue(review_fixes.move_affected(self.move, self.source["context"]))
        self.assertEqual(self.control["capitalization_changes"], [])
        self.assertFalse(review_fixes.move_affected(self.control, self.control_source["context"]))

    def test_records(self):
        self.assertEqual(review_fixes.record_affected(self.former_record(self.move)), (True, 19))
        self.assertEqual(review_fixes.record_affected(self.former_record(self.control)), (False, 19))
        without = {k: v for k, v in self.former_record(self.move).items() if k != "window"}
        self.assertEqual(review_fixes.record_affected(without), (True, 19))

    def test_a_synthetic_space_and_state_file(self):
        import pickle
        from types import SimpleNamespace
        import zlib
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / "synthetic"
            directory.mkdir()
            spaces_ = {key: SimpleNamespace(mode=key[:2], source=self.source, source_moves=[self.move, self.control])
                       for key in ("R1|P-base", "R1|P-wide", "R2|P-base")}
            (directory / "0.pkl.z").write_bytes(zlib.compress(pickle.dumps(spaces_)))
            found = review_fixes.scan_spaces("synthetic", directory=folder)
            self.assertEqual((found["questions"], found["distinct_moves"], found["affected_distinct_moves"]), (1, 1, 1))
            self.assertEqual(found["affected_by_combo"], {"R1|P-base": 1, "R1|P-wide": 1})
            states = Path(folder) / "states.jsonl"
            lines = [{"chain": {"mode": "R1", "moves": [self.former_record(m)]}} for m in (self.move, self.control)]
            lines.append({"chain": {"mode": "R2", "moves": [self.former_record(self.move)]}})
            states.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
            self.assertEqual(review_fixes.scan_states(states),
                             {"states": 2, "move_records": 2, "records_without_window": 0, "affected_records": 1,
                              "affected_states": 1,
                              "first_steps_checked": 2, "first_steps_start_mismatch": 0})


if __name__ == "__main__":
    unittest.main()
