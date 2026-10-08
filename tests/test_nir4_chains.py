"""Stages search, minimize, packet and read of the pipeline (PLAN_NIR4.md, Задача 4; nir4/pipeline.py, nir4/review.py,
nir4/reading.py).

On the demonstration corpus with the stub, without the GPU: the search records are those of nir3/search.py with the
parameters in the form of the NIR-3 protocol, smaller budgets are prefixes of the run; the minimal states are
recertified and the repeated searches give their records; the packet hides the model, strategy, mode, profile, corpus
and generator decisions and its spans point at the answers and the moved groups; labels are checked, the key opens only
after all of them and the reading is computed again with the false alarms; stopped stages continue to the same records;
the kind single_step skips search and minimize and reviews the violating tests.
"""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from nir3 import search
from nir4 import pipeline, review, registry, settings
from scripts import check_qa_export
from scripts.audit_sberquad import canonical, digest
from tests import needs

HAS_NATASHA = importlib.util.find_spec("natasha") is not None
HAS_UDPIPE = importlib.util.find_spec("ufal") is not None
BASE = json.loads((registry.ROOT / "nir4/data/demo_settings.json").read_text(encoding="utf8"))
CHAINS = settings.normalize({**BASE, "budgets": [4, 16]})
HIDDEN = ("model", "strategy", "mode", "profile", "corpus", "status", "generator_status", "decision", "found")


@unittest.skipUnless(HAS_NATASHA and HAS_UDPIPE, "natasha or ufal.udpipe not installed")
@needs.udpipe
class ChainStagesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.manifests = pipeline.run_stages(CHAINS, "read", root=cls.root / "a")
        cls.chains_run = pipeline.Run(CHAINS, cls.root / "a")
        cls.dir = cls.chains_run.dir
        cls.first_reading = json.loads((cls.dir / "read/reading.json").read_text(encoding="utf8"))  # before labels

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def records(self, path):
        return pipeline.records_of(self.dir / path)

    def test_search_records(self):
        records = self.records("search/searches.jsonl")
        self.assertEqual(len(records), 11)
        for record in records:
            self.assertEqual((record["schema"], record["budget"], record["mode"], record["profile"]),
                             ("nir3_search", 16, "R1", "P-strict"))
            self.assertEqual(record["params"], {"depth": 4, "seed": 0, "tries": 32})
        self.assertEqual({r["skip_reason"] for r in records}, {None, "no_moves"})
        states = self.records("search/states.jsonl")
        self.assertEqual(len(states), sum(len(r["violations"]) for r in records))
        for export in states:
            check_qa_export.validate(export)
        spaces = self.records("search/spaces.jsonl")
        self.assertEqual(sorted(r["input_index"] for r in spaces), list(range(11)))
        run_manifest = json.loads((self.dir / "search/search_run.json").read_text(encoding="utf8"))
        self.assertEqual(run_manifest["searches_sha256"], digest((self.dir / "search/searches.jsonl").read_bytes()))
        self.assertEqual(run_manifest["model"], registry.oracle_identity("stub"))

    def test_records_equal_nir3_and_smaller_budgets_are_prefixes(self):
        from nir3 import moves as mv, profiles
        parse, second = mv.parser(), profiles.SecondParser()
        model_oracle = registry.oracle("stub", "cpu", self.chains_run.cache, registry.rows_of("demo"))
        rows = registry.rows_of("demo")
        for record in self.records("search/searches.jsonl"):
            index = record["input_index"]
            space = search.Space(rows[index], "demo", index, "R1", "P-strict", parse,
                                 [search.sentence_moves("P-strict", second)], cap=1000)
            again, _, order = search.run(space, model_oracle, "S1", record["params"], 16)
            self.assertEqual(canonical(again), canonical(record))
            small, _, part = search.run(space, model_oracle, "S1", record["params"], 4)
            self.assertEqual(part, order[:4])
            self.assertEqual([v["state_id"] for v in small["violations"]],
                             [v["state_id"] for v in record["violations"] if v["query_index"] <= 4])

    def test_minimal_chains(self):
        lines = self.records("minimize/minimizations.jsonl")
        mins = [l for l in lines if l["type"] == "min"]
        self.assertEqual(len(mins), 4)
        self.assertTrue(all(m["recertified"] for m in mins))
        self.assertEqual(sorted(m["class"] for m in mins), ["interaction", "interaction", "single_step", "single_step"])
        # the minimizer of Задача 14 (nir4/minimize.py): in R1 the same chains, no inapplicable subchain
        self.assertTrue(all(m["rederivation"] == "current_state" and m["inapplicable_subchains"] == [] for m in mins))
        self.assertTrue(all(q["record_same"] for q in lines if q["type"] == "qmin"))
        violating = {r["input_index"] for r in self.records("search/searches.jsonl") if r["violations"]}
        self.assertEqual({l["input_index"] for l in lines if l["type"] == "done"}, violating)
        for export in self.records("minimize/minimal_states.jsonl"):
            check_qa_export.validate(export)
        self.assertEqual({e["chain"]["state_id"] for e in self.records("minimize/minimal_states.jsonl")},
                         {m["minimal"]["state_id"] for m in mins})

    def test_packet_hides_the_key_and_points_at_the_spans(self):
        packet = self.records("packet/packet.jsonl")
        key = json.loads((self.dir / "packet/key.json").read_text(encoding="utf8"))
        self.assertEqual([p["item"] for p in packet], [f"N{n:04d}" for n in range(1, 5)])
        self.assertEqual((key["model"], key["corpus"], key["mode"], key["profile"]), ("stub", "demo", "R1", "P-strict"))
        self.assertEqual(key["packet_sha256"], digest((self.dir / "packet/packet.jsonl").read_text(encoding="utf8")))
        for item in packet:
            self.assertFalse(set(item) & set(HIDDEN))
            self.assertNotIn("stub", json.dumps(item))
            for (a, b), gold in zip(item["answers_before"], item["gold_before"]):
                self.assertEqual(item["context_before"][a:b], gold)
            for (a, b), gold in zip(item["answers_after"], item["gold_after"]):
                self.assertEqual(item["context_after"][a:b], gold)
            self.assertTrue(item["moved_after"] and item["moved_before"])
            self.assertTrue(all(0 <= a < b <= len(item["context_after"]) for a, b in item["moved_after"]))
        lengths = {i["review_item"]: i["length"] for i in key["items"]}
        self.assertEqual(sorted(len(p["steps"]) for p in packet), sorted(lengths.values()))
        template = self.records("packet/labels.template.jsonl")
        self.assertEqual(set(template[0]), {"item", "label", "move", "note", "reviewer", "independent",
                                            "packet_sha256"})
        self.assertEqual(set(key["groups"]), {"demo|1|no_defer", "demo|2|no_defer"})

    def test_reading_without_labels(self):
        reading = self.first_reading
        self.assertIsNone(reading["verdicts"])
        review_part = {k: v for k, v in reading["review"].items() if k not in ("reveals", "agreement")}
        self.assertEqual(review_part, {"status": "labels_incomplete", "labelled": 0, "missing": 4})
        # Задача 18: the openings of texts before labels and the agreement of reviewers, in every state of the review
        self.assertEqual((reading["review"]["reveals"]["reveals"], reading["review"]["reveals"]["journal_kept"]),
                         (0, False))
        self.assertEqual(reading["review"]["agreement"], {"files": {}, "pairs": []})
        records = [r for r in self.records("search/searches.jsonl") if r["searched"]]
        s1 = reading["chains"]["S1"]
        self.assertEqual((s1["questions"], s1["searched"], s1["skipped"]), (11, 6, {"no_moves": 5}))
        for b in ("4", "16"):
            part = s1["by_budget"][b]
            hits = [r for r in records if any(v["query_index"] <= int(b) for v in r["violations"])]
            self.assertEqual(part["questions_with_violation"], len(hits))
            self.assertEqual(part["success_share"]["value"], round(len(hits) / len(records), 4))
            states = sum(v["query_index"] <= int(b) for r in records for v in r["violations"])
            queries = sum(min(r["queries"], int(b)) for r in records)
            self.assertEqual(part["violating_states_per_100_queries"]["value"], round(100 * states / queries, 4))
            self.assertEqual(sum(part["ends"].values()), len(records))
        self.assertEqual(reading["minimal_chains"]["distinct"], 4)
        self.assertEqual(reading["single_step"]["layers"]["B"]["violations"], 7)

    def test_labels_key_and_reading_again(self):
        directory = self.dir / "packet"
        key = json.loads((directory / "key.json").read_text(encoding="utf8"))
        packet = self.records("packet/packet.jsonl")
        labels = [{"item": p["item"], "label": "sound", "move": None, "note": "", "reviewer": "assistant",
                   "independent": False, "packet_sha256": key["packet_sha256"]} for p in packet]
        labels[0] = {**labels[0], "label": "defective_move", "move": 1}
        write = lambda rows: (directory / "labels.jsonl").write_text(  # noqa: E731
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        write(labels[:2])
        with self.assertRaisesRegex(review.ReviewError, "нет меток у 2"):
            review.open_key(directory)
        for bad, message in (({"item": "N9999"}, "неизвестный элемент"), ({"label": "ok"}, "допустимо: sound"),
                             ({"label": "defective_move", "move": 9}, "номер шага"),
                             ({"independent": True}, "independent: false"), ({"reviewer": ""}, "оценщик"),
                             ({"packet_sha256": "0"}, "другому пакету")):
            write([{**labels[1], **bad}])
            with self.assertRaisesRegex(review.ReviewError, message):
                review.read_labels(directory)
        write(labels[:1] + labels[:1])
        with self.assertRaisesRegex(review.ReviewError, "повторная метка"):
            review.read_labels(directory)
        write(labels)
        before = json.loads((self.dir / "test/stage.json").read_text(encoding="utf8"))
        again = pipeline.run_stages(CHAINS, "read", root=self.root / "a")
        self.assertEqual(again["test"], before)
        self.assertEqual(json.loads((self.dir / "read/reading.json").read_text(encoding="utf8"))["review"]["status"],
                         "key_not_opened")
        marker = review.open_key(directory)
        self.assertEqual(marker["reviewers"], {"assistant": 4})
        pipeline.run_stages(CHAINS, "read", root=self.root / "a")
        result = json.loads((self.dir / "read/reading.json").read_text(encoding="utf8"))["review"]
        self.assertEqual((result["status"], result["labelled"], result["independent"]), ("complete", 4, [False]))
        self.assertEqual(result["all"]["lower"]["value"], 0.25)
        self.assertEqual(result["all"]["labels"], {"defective_move": 1, "sound": 3})
        self.assertEqual(result["by_length"]["1"]["observations"] + result["by_length"]["2+"]["observations"], 4)


class SelectionTest(unittest.TestCase):
    def test_cap_and_inclusion(self):
        items = {digest(str(i)): {"corpus": "c", "length": 1 + i % 3, "generator_statuses": ["ALLOW"] * (1 + i % 3)}
                 for i in range(30)}
        cap, groups, chosen = review.selection(items, {"cap_per_group": 100, "new_labels_limit": 12,
                                                       "order_seed": "s"})
        self.assertEqual(cap, 4)
        self.assertEqual({g: len(k) for g, k in groups.items()}, {"c|1|no_defer": 10, "c|2|no_defer": 10,
                                                                 "c|3+|no_defer": 10})
        for g, keys in chosen.items():
            self.assertEqual(keys, sorted(groups[g], key=lambda k: digest("s\n" + k))[:4])
        cap, _, _ = review.selection(items, {"cap_per_group": 3, "new_labels_limit": 600, "order_seed": "s"})
        self.assertEqual(cap, 3)
        self.assertEqual(review.step_class(["ALLOW", "DEFER"]), "defer")
        self.assertEqual(review.step_class(["REJECT"]), "reject")
        self.assertEqual(review.spans([5, 3, 4, 9]), [[3, 6], [9, 10]])


@unittest.skipUnless(HAS_NATASHA and HAS_UDPIPE, "natasha or ufal.udpipe not installed")
@needs.udpipe
class ContinuationTest(unittest.TestCase):
    def test_stopped_search_and_minimize_continue(self):
        with tempfile.TemporaryDirectory() as temp:
            reference = pipeline.run_stages(CHAINS, "minimize", root=Path(temp) / "a")
            run = pipeline.Run(CHAINS, Path(temp) / "b").open()
            pipeline.generate(run)
            pipeline.test(run)
            built = pipeline.build_space
            calls = {"n": 0}

            def flaky(*args):
                calls["n"] += 1
                if calls["n"] == 4:
                    raise RuntimeError("остановка процесса")
                return built(*args)

            with mock.patch.object(pipeline, "build_space", flaky):
                with self.assertRaisesRegex(RuntimeError, "остановка"):
                    pipeline.search_stage(run)
            partial = pipeline.Stage(run, "search").manifest
            self.assertEqual((partial["status"], partial["progress"]["done"]), ("partial", 3))
            self.assertEqual(pipeline.search_stage(run)["outputs"], reference["search"]["outputs"])
            original = pipeline.minimize_question
            calls["n"] = 0

            def flaky_minimize(*args):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise RuntimeError("остановка процесса")
                return original(*args)

            with mock.patch.object(pipeline, "minimize_question", flaky_minimize):
                with self.assertRaisesRegex(RuntimeError, "остановка"):
                    pipeline.minimize_stage(run)
            self.assertEqual(pipeline.minimize_stage(run)["outputs"], reference["minimize"]["outputs"])

    def test_line_feeds_after_a_cut_line(self):
        """PLAN_REVIEW_FIXES.md, Задача 4 (REVIEW.md, finding 6): the appended JSONL of search and minimize are written
        with LF (research/NIR4.md §4.1); a run stopped after its first question with a cut last line, its prefix
        rewritten on continuation, gives the bytes of the run without a stop."""
        names = {"search": ("searches.jsonl", "states.jsonl", "spaces.jsonl"),
                 "minimize": ("minimizations.jsonl", "minimal_states.jsonl")}
        with tempfile.TemporaryDirectory() as temp:
            pipeline.run_stages(CHAINS, "minimize", root=Path(temp) / "a")
            whole = pipeline.Run(CHAINS, Path(temp) / "a").dir
            run = pipeline.Run(CHAINS, Path(temp) / "b").open()
            pipeline.generate(run)
            pipeline.test(run)

            def stopped(stage_function, target, cut):
                original, calls = getattr(pipeline, target), {"n": 0}

                def once(*args):
                    calls["n"] += 1
                    if calls["n"] == 2:
                        raise RuntimeError("остановка процесса")
                    return original(*args)
                with mock.patch.object(pipeline, target, once):
                    with self.assertRaisesRegex(RuntimeError, "остановка"):
                        stage_function(run)
                with open(run.dir / cut, "ab") as stream:  # the process died in the middle of a line
                    stream.write(b'{"input_index": 99, "cut')
                stage_function(run)

            stopped(pipeline.search_stage, "build_space", "search/searches.jsonl")
            stopped(pipeline.minimize_stage, "minimize_question", "minimize/minimizations.jsonl")
            for stage, files in names.items():
                for name in files:
                    ours, theirs = (run.dir / stage / name).read_bytes(), (whole / stage / name).read_bytes()
                    self.assertEqual(ours.splitlines(), theirs.splitlines(), f"{name}: other records")
                    self.assertTrue(ours == theirs, f"{name}: the same records, other bytes")
                    self.assertEqual((ours.count(b"\r\n"), theirs.count(b"\r\n")), (0, 0), name)

    def test_excluded_context_is_skipped(self):
        rows = registry.rows_of("demo")
        excluded = {digest(rows[0]["context"])}
        with tempfile.TemporaryDirectory() as temp, \
                mock.patch.object(registry, "excluded_contexts", lambda model, corpus: excluded):
            s = settings.normalize({**BASE, "sample": {"limit": 2}})
            pipeline.run_stages(s, "search", root=temp)
            records = pipeline.records_of(Path(temp) / s["output"] / "search/searches.jsonl")
            self.assertEqual(records[0]["skip_reason"], "excluded_context")
            self.assertEqual(records[0]["queries"], 0)


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class SingleStepTest(unittest.TestCase):
    def test_single_step_reviews_the_tests(self):
        s = settings.normalize({**BASE, "name": "single", "kind": "single_step"})
        with tempfile.TemporaryDirectory() as temp:
            done = pipeline.run_stages(s, "read", root=temp)
            self.assertEqual((done["search"]["status"], done["minimize"]["status"]), ("skipped", "skipped"))
            directory = Path(temp) / s["output"]
            packet = pipeline.records_of(directory / "packet/packet.jsonl")
            key = json.loads((directory / "packet/key.json").read_text(encoding="utf8"))
            self.assertEqual(len(packet), done["test"]["counts"]["violations"]["B"])
            self.assertEqual({i["kind"] for i in key["items"]}, {"test"})
            tests = {t["test_id"]: t for t in pipeline.records_of(directory / "test/suite.jsonl")}
            by_item = {i["review_item"]: i for i in key["items"]}
            for item in packet:
                test = tests[by_item[item["item"]]["state_id"]]
                group = test["primary"]["group"]
                self.assertEqual(item["moved_before"], [[group["start"], group["end"]]])
                (a, b), = item["moved_after"]
                self.assertEqual(item["context_after"][a:b].lower(), group["text"].lower())
                self.assertEqual(len(item["steps"]), 1)
            reading = json.loads((directory / "read/reading.json").read_text(encoding="utf8"))
            self.assertIsNone(reading["chains"])
            self.assertEqual(reading["review"]["missing"], len(packet))
            again = pipeline.run_stages(s, "read", root=temp)
            self.assertEqual(again["search"], done["search"])


if __name__ == "__main__":
    unittest.main()
