"""Spaces on the evaluation corpora and the forecast (PLAN_NIR3.md, Задача 17; scripts/nir3_eval.py,
research/nir3_protocol.md §4, §7).

The record of a question equals the spaces of nir3.search built directly (dev questions), the checker sample, the
summary; the sample rule; the forecast with the corpus factors and the reduction rule on synthetic numbers; the saved
files (counts only, no texts).
"""
import importlib.util
import itertools
import json
import unittest
from unittest import mock

from nir3 import search
from scripts import nir3_eval as ev
from scripts.audit_sberquad import digest
from tests import needs

HAS_NATASHA = importlib.util.find_spec("natasha") is not None


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
@needs.udpipe
class QuestionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ev.init_worker()
        cls.rows = ev.rows_of("sberquad_val_dev")[:10]
        with mock.patch.object(ev, "CHECKER_SHARE", 1.0):  # every question in the checker sample
            cls.records = [ev.question(("sberquad_val_dev", i, row)) for i, row in enumerate(cls.rows)]

    def test_record_equals_the_spaces_of_the_search(self):
        parse, second = ev.WORKER["parse"], ev.WORKER["second"]
        for record, row in zip(self.records, self.rows):
            self.assertEqual(set(record), {"corpus", "input_index", "id", "context_cluster", "eligible",
                                           "checker_sample", "combos"})  # counts only, no texts
            self.assertEqual(record["context_cluster"], digest(row["context"]))
            for mode, profile in ev.COMBOS:
                item = record["combos"][f"{mode}|{profile}"]
                space = search.Space(row, "sberquad_val_dev", record["input_index"], mode, profile, parse,
                                     [search.sentence_moves(profile, second)])
                self.assertEqual(item["layers"], space.layers(ev.DEPTH))
                self.assertIsNone(item["depth_capped"])
                self.assertEqual(item["sequences"], space.sequences(ev.DEPTH))
                self.assertEqual(item["counts"]["children"] - item["counts"]["merged"], sum(item["layers"]))
                self.assertEqual(item["checker_sample"], {"passed": sum(item["layers"]), "failed": 0})
                self.assertEqual(item["admitted_source_moves"], len(space.admitted_source_moves))
                if mode == "R1":
                    self.assertLessEqual(item["admitted_sequences"], item["naive_sequences"])
                elif record["eligible"]:
                    self.assertLessEqual(item["admitted_candidates"], item["candidates_with_answers"])
                    expanded = 1 + sum(item["layers"][:ev.DEPTH - 1])
                    self.assertEqual(item["expansions"], expanded)

    def test_built_again_equals_the_first_pass(self):
        for record, row in zip(self.records[:5], self.rows):
            again = ev.warm_question(("sberquad_val_dev", record["input_index"], row))
            for key, item in again["combos"].items():
                self.assertEqual(item["layers"], record["combos"][key]["layers"])
                self.assertEqual(len(item["seconds"]), ev.DEPTH)

    def test_summary(self):
        summary = ev.summarize("sberquad_val_dev", self.records)
        self.assertEqual(summary["questions"], len(self.records))
        self.assertEqual(summary["eligible"], sum(r["eligible"] for r in self.records))
        for key, part in summary["combos"].items():
            items = [r["combos"][key] for r in self.records]
            self.assertEqual(part["chain_questions"], sum(i["layers"][1] > 0 for i in items))
            self.assertEqual(part["by_depth"]["4"]["states"]["total"], sum(sum(i["layers"]) for i in items))
            self.assertEqual(part["checker_sample"]["failed"], 0)
            self.assertEqual(part["checker_sample"]["questions"], len(items))
            self.assertEqual(part["depth_capped"], {})


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class RunsTest(unittest.TestCase):
    @needs.udpipe
    def test_stored_spaces_give_the_runs_of_built_spaces(self):
        from collections import Counter
        from pathlib import Path
        import tempfile
        from scripts.audit_sberquad import canonical
        from tests.test_nir3_search import FakeReader, fake_oracle
        ev.init_worker()
        parse, second = ev.WORKER["parse"], ev.WORKER["second"]
        rows = ev.rows_of("sberquad_val_dev")[:6]
        first = {i: ev.question(("sberquad_val_dev", i, row)) for i, row in enumerate(rows)}
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(ev, "STORED", Path(directory)):
            (Path(directory) / "sberquad_val_dev").mkdir()
            for i, row in enumerate(rows):
                ev.build_question(("sberquad_val_dev", i, row, first[i]["combos"]))
            model = fake_oracle(directory, FakeReader({row["context"] for row in rows}))
            counts = Counter()
            for i, row in enumerate(rows):
                stored = ev.load_spaces("sberquad_val_dev", i)
                self.assertTrue(all(s.parse is None for s in stored.values()))
                lines, _ = ev.question_runs(stored, model, False, True, counts)
                self.assertEqual(len(lines), len(ev.COMBOS) * len(ev.STRATEGIES))
                fresh = []
                for mode, profile in ev.COMBOS:
                    space = search.Space(row, "sberquad_val_dev", i, mode, profile, parse,
                                         [search.sentence_moves(profile, second)], cap=ev.CAP)
                    for strategy in ev.STRATEGIES:
                        record, _, _ = search.run(space, model, strategy, ev.params_of(strategy), ev.RUN_BUDGET)
                        fresh.append(canonical(record))
                self.assertEqual(lines, fresh)
                self.assertTrue(all(json.loads(l)["space"]["depth_capped"] is None for l in lines
                                    if json.loads(l)["searched"]))
            self.assertEqual(counts["segments_checked"], len(rows) * len(lines) * len(ev.SEGMENT_BUDGETS))
            changed = dict(first[0]["combos"])
            changed["R1|P-base"] = {**changed["R1|P-base"], "layers": [99, 0, 0, 0]}
            with self.assertRaises(RuntimeError):  # a space unlike Задача 17 stops the build
                ev.build_question(("sberquad_val_dev", 0, rows[0], changed))

    @needs.udpipe
    def test_minimization_of_a_question(self):
        from collections import Counter
        from pathlib import Path
        import tempfile
        from nir3 import minimize
        from tests.test_nir3_search import FakeReader, fake_oracle
        ev.init_worker()
        parse, second = ev.WORKER["parse"], ev.WORKER["second"]
        rows = ev.rows_of("sberquad_val_dev")[:40]
        checked = 0
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(ev, "STORED", Path(directory)):
            (Path(directory) / "sberquad_val_dev").mkdir()
            model = fake_oracle(directory, FakeReader({row["context"] for row in rows}))
            for i, row in enumerate(rows):
                first = ev.question(("sberquad_val_dev", i, row))
                ev.build_question(("sberquad_val_dev", i, row, first["combos"]))
                lines, _ = ev.question_runs(ev.load_spaces("sberquad_val_dev", i), model, False, False, Counter())
                records = [json.loads(l) for l in lines]
                if not any(r["violations"] for r in records):
                    continue
                out, exports = ev.minimize_question("sberquad_val_dev", "fake", i, records, model, parse, second, False)
                items = [json.loads(l) for l in out]
                self.assertEqual(items[-1], {"type": "done", "input_index": i})
                mins = {(m["combo"], m["violation_state_id"]): m for m in items if m["type"] == "min"}
                self.assertTrue(all(m["recertified"] for m in mins.values()))
                self.assertEqual(len(exports), len({(k[0], m["minimal"]["state_id"]) for k, m in mins.items()}))
                qmins = {(q["combo"], q["strategy"]): q for q in items if q["type"] == "qmin"}
                self.assertTrue(all(q["record_same"] for q in qmins.values()))
                fresh = ev.load_spaces("sberquad_val_dev", i)
                for record in records:
                    if not record["violations"]:
                        continue
                    key = f"{record['mode']}|{record['profile']}"
                    space = ev.restore(fresh[key], record["profile"], parse, second)
                    _, _, order = search.run(space, model, record["strategy"], ev.params_of(record["strategy"]),
                                             ev.RUN_BUDGET)
                    found, _, asked = minimize.minimize_search(space, model, record, order, ev.SETTINGS["k_int"])
                    for f in found:  # the same minimal chain as the minimization of Задача 14
                        self.assertEqual(mins[(key, f["violation_state_id"])]["minimal"], f["minimal"])
                    q_min = qmins[(key, record["strategy"])]["q_min"]
                    self.assertEqual(q_min["64"], len(asked))
                    self.assertTrue(all(q_min[str(a)] >= 0 for a in ev.BUDGETS))
                    checked += 1
        self.assertGreater(checked, 5)

    def test_complete_questions(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "searches.jsonl"
            lines = [json.dumps({"input_index": i}) for i in (0, 0, 1, 1, 2)] + ['{"input_ind']
            path.write_text("\n".join(lines) + "\n", encoding="utf8")
            self.assertEqual(ev.complete_questions(path, 2), {0, 1})
            self.assertEqual(len(path.read_text(encoding="utf8").splitlines()), 4)
            self.assertEqual(ev.complete_questions(Path(directory) / "none.jsonl", 2), set())

    def test_excluded_contexts(self):
        self.assertEqual(len(ev.excluded_contexts("sberquad_val_eval", "mbert_tydiqa")), 1)
        self.assertEqual(len(ev.excluded_contexts("sberquad_train_free", "mbert_tydiqa")), 2)
        self.assertEqual(ev.excluded_contexts("xquad_ru", "mbert_squad1"), set())
        self.assertEqual(ev.params_of("S4"), {"depth": 4, "seed": 0, "beam": 4})


class RuleTest(unittest.TestCase):
    def test_sample(self):
        self.assertTrue(ev.in_sample("любой контекст"))
        contexts = [f"контекст {i}" for i in range(2000)]
        half = [c for c in contexts if ev.in_sample(c, 0.5)]
        self.assertTrue(800 < len(half) < 1200)
        self.assertEqual(half, [c for c in contexts if ev.in_sample(c, 0.5)])
        self.assertTrue(set(c for c in contexts if ev.in_sample(c, 0.25)) <= set(half))

    def test_loads_and_builds(self):
        def record(layers_by_combo, seconds):
            return {"combos": {f"{m}|{p}": {"layers": layers_by_combo, "seconds": seconds} for m, p in ev.COMBOS}}
        records = [record([10, 30, 40, 50], [0.1, 0.2, 0.3, 0.4]), record([1, 0, 0, 0], [0.1, 0.1, 0.1, 0.1])]
        self.assertEqual(ev.capped_load(records, 4), (6 * 64 + 6 * 1) / 2)
        self.assertEqual(ev.capped_load(records, 3), (6 * 64 + 6 * 1) / 2)
        self.assertEqual(ev.capped_load(records, 2), (6 * 40 + 6 * 1) / 2)
        self.assertAlmostEqual(ev.build_seconds(records, 4), (6 * 0.4 + 6 * 0.1) / 2)

    def test_projection(self):
        g = {(d, b, x): 5.0 for d in (2, 3, 4) for b in ev.BUDGETS for x in (2, 3, 4)}
        measure = {"g": {m: dict(g) for m in ("mbert_squad1", "xlmr_large_squad2", "mdeberta_squad2", "mbert_tydiqa")},
                   "t": {m: 0.01 for m in ("mbert_squad1", "xlmr_large_squad2", "mdeberta_squad2", "mbert_tydiqa")},
                   "s": {m: {(d, x): 0.1 for d in (2, 3, 4) for x in (2, 3, 4)}
                         for m in ("mbert_squad1", "xlmr_large_squad2", "mdeberta_squad2", "mbert_tydiqa")}}
        loads = {c: {3: 10.0, 4: 20.0} for c in ev.ORDER}
        loads["sberquad_train_free"] = {3: 20.0, 4: 40.0}  # twice the dev load
        builds = {c: {3: 1.0, 4: 2.0} for c in ev.ORDER}
        result = ev.projected(measure, loads, builds, 4)
        e_a = result["corpora"]["sberquad_train_free"]
        self.assertEqual(e_a["r"], 2.0)
        self.assertAlmostEqual(e_a["models"], 10428 * 5 * 5.0 * 2.0 * 0.01)
        self.assertAlmostEqual(e_a["overhead"], 10428 * 5 * 0.1 * 2.0)
        self.assertAlmostEqual(e_a["spaces"], 10428 * 2.0 / 6)
        self.assertEqual(result["corpora"]["xquad_ru"]["r"], 1.0)
        half = ev.projected(measure, loads, builds, 4, 0.5)
        self.assertAlmostEqual(half["hours"], result["hours"] / 2)

    def test_reduction_rule(self):
        self.assertEqual(ev.decide(lambda d, f: 5.0), {"depth": 4, "fraction": 1.0, "reduced": False})
        self.assertEqual(ev.decide(lambda d, f: 20.0 if d == 4 else 11.0), {"depth": 3, "fraction": 1.0,
                                                                              "reduced": True})
        self.assertEqual(ev.decide(lambda d, f: 40.0 * f if d == 3 else 99.0),
                         {"depth": 3, "fraction": 0.25, "reduced": True})
        self.assertTrue(ev.decide(lambda d, f: 99.0)["over_budget"])


SAVED = ev.OUTPUT / "spaces"


@unittest.skipUnless(all((SAVED / f"{c}.json").exists() for c in ev.ORDER), "run scripts/nir3_eval.py spaces")
class SavedTest(unittest.TestCase):
    @needs.need(needs.EXTENSION_SOURCES_A)
    def test_saved_spaces(self):
        for corpus in ev.ORDER:
            summary = json.loads((SAVED / f"{corpus}.json").read_text(encoding="utf8"))
            path = SAVED / f"{corpus}.jsonl"
            if path.exists():
                self.assertEqual(digest(path.read_text(encoding="utf8")), summary["records_sha256"])
            self.assertEqual(summary["questions"], len(ev.rows_of(corpus)))
            for part in summary["combos"].values():
                self.assertEqual(part["expansion_counts"].get("checker_failures", 0), 0)
                self.assertEqual(part["checker_sample"]["failed"], 0)
                self.assertGreater(part["checker_sample"]["passed"], 0)


if __name__ == "__main__":
    unittest.main()
