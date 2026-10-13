"""Tests against the mutations that survived the suites (second review, finding 13; PLAN_SECOND_REVIEW.md, Задача 18).

One test (or a pair) per mutation of SECOND_REVIEW.md §13: S1–S4 (nir3/search.py), D1–D3 (detectors A and B), J1–J3
(the queue), P1, P2, P4 (the pipeline). Each passes on the code and fails on its mutation; scripts/review2.py
mutations applies every mutation to a copy of its module (sys.modules) and runs the tests of this module named in
MUTATIONS there -> outputs/nir4/review2/mutations.json. The synthetic objects stand for the space, the search, the
parses and the queue; S2 alone runs the real search on the first dev questions with the fake model of NIR-3.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from nir3 import search
from nir4 import jobs, pipeline, settings
from nir4.detectors import group_integrity, predicate_attachment

ROOT = pipeline.ROOT
HAS_NATASHA = importlib.util.find_spec("natasha") is not None
DEMO = json.loads((ROOT / "nir4/data/demo_settings.json").read_text(encoding="utf-8"))


class State:
    def __init__(self, state_id, depth=0):
        self.state_id, self.depth = state_id, depth

    def __repr__(self):
        return self.state_id


class FakeSearch:
    """The search of nir3/search.py as the strategies see it: a tree of states, nothing queried before."""

    def __init__(self, tree, unasked=True):
        self.states = {}
        self.tree = tree
        self.space = mock.Mock()
        self.space.root = self.state("r")
        self.space.unasked_exists = lambda depth, planned: unasked
        self.expanded, self.asked = [], []

    def state(self, name):
        return self.states.setdefault(name, State(name))

    def expand(self, state):
        self.expanded.append(state.state_id)
        return [self.state(k) for k in self.tree.get(state.state_id, [])]

    def fresh(self, states):
        return list(states)

    def ask(self, states):
        self.asked.append([s.state_id for s in states])
        return list(states)

    def rank(self, seed):
        return lambda s: s.state_id


class SearchMutantsTest(unittest.TestCase):
    def test_s1_stops_after_exactly_tries_misses(self):
        """S1: a walk that finds nothing new is a miss; the search stops when misses reach `tries` (not one later)."""
        fake = FakeSearch({"r": ["a"]})
        plan, stop = search.plan_s1(fake, {"depth": 1, "seed": 0, "tries": 2}, None)
        self.assertEqual(([s.state_id for s in plan], stop), (["a"], "tries"))
        self.assertEqual(fake.expanded.count("r"), 3)  # one walk that found «a», then two misses

    def test_s3_hash_order_depends_on_the_seed(self):
        states = [State(f"s{i}") for i in range(12)]
        orders = {tuple(s.state_id for s in search.ordered(states, seed)) for seed in range(4)}
        self.assertEqual(len(orders), 4)

    def test_s4_beam_candidates_without_repeats(self):
        """S4: a state reached from two states of the beam is a candidate once."""
        fake = FakeSearch({"r": ["a", "b"], "a": ["c", "d"], "b": ["c", "e"]})
        self.assertEqual(search.run_s4(fake, {"depth": 2, "beam": 2, "seed": 0}), "strategy")
        self.assertEqual(len(fake.asked), 2)
        self.assertEqual(sorted(fake.asked[1]), ["c", "d", "e"])

    @unittest.skipUnless(HAS_NATASHA, "natasha not installed")
    def test_s2_s1_records_tries_as_its_stop(self):
        """S1 stopped by `tries` before the budget writes stopped_by = tries, not budget (first dev questions)."""
        from nir3 import moves as mv
        from scripts import nir3_search as cli
        from tests.test_nir3_search import FakeReader, fake_oracle, make_spaces
        rows = cli.rows_of(cli.DEV)[:20]
        spaces = make_spaces(rows, "R1", mv.parser())
        with tempfile.TemporaryDirectory() as temp:
            oracle = fake_oracle(temp, FakeReader({r["context"] for r in rows}))
            records = [search.run(space, oracle, "S1", {"depth": 4, "seed": 0, "tries": 1}, 64)[0] for space in spaces]
        stopped = [r for r in records if r["stopped_by"] == "tries"]
        self.assertTrue(stopped)
        self.assertTrue(all(r["queries"] < 64 and not r["space"]["complete"] for r in stopped))
        self.assertFalse([r for r in records if r["stopped_by"] == "budget"])  # 64 is never reached here


class Context:
    """The parse of a sentence as detectors A and B read it: the neighbours of a token."""

    def __init__(self, tokens):
        self.tokens = tokens

    def previous(self, token):
        index = self.tokens.index(token)
        return self.tokens[index - 1] if index > 0 else None

    def following(self, token):
        index = self.tokens.index(token)
        return self.tokens[index + 1] if index + 1 < len(self.tokens) else None


def token(text, pos="NOUN", **feats):
    return {"text": text, "pos": pos, "feats": feats}


class DetectorMutantsTest(unittest.TestCase):
    def test_d1_a_three_letter_word_before_a_dot_is_no_sentence_end(self):
        """Detector A (method.md §18.3): a full stop after a word of more than 3 letters before a capital ends a
        sentence; after a word of 3 letters («тыс.», «руб.» without the dot counted) it does not."""
        short = [token("тыс"), token("."), token("Рублей")]
        self.assertFalse(predicate_attachment.sentence_end(Context(short), short[1:2]))
        long = [token("года"), token("."), token("Потом")]
        self.assertTrue(predicate_attachment.sentence_end(Context(long), long[1:2]))

    def test_d2_number_agrees_when_one_side_has_no_number(self):
        """Detector B, point 1: case equal, and number equal only when both tokens have it."""
        self.assertTrue(group_integrity.agreement(token("новый", "ADJ", Case="Nom"),
                                                  token("дом", Case="Nom", Number="Sing")))
        self.assertFalse(group_integrity.agreement(token("новые", "ADJ", Case="Nom", Number="Plur"),
                                                   token("дом", Case="Nom", Number="Sing")))

    def test_d3_a_range_needs_a_number_after_its_word(self):
        """Detector B, point 6: «1990 — 1995» is a range; «1990 до войны» is not."""
        ranged = [token("1990", "NUM"), token("—", "PUNCT"), token("1995", "NUM")]
        self.assertTrue(group_integrity.range_pair(Context(ranged), ranged[0], ranged[1]))
        not_ranged = [token("1990", "NUM"), token("до", "ADP"), token("войны")]
        self.assertFalse(group_integrity.range_pair(Context(not_ranged), not_ranged[0], not_ranged[1]))


class FakeProcess:
    pid = 4_200_000

    def poll(self):
        return None


class QueueMutantsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.launched = []
        free = {"gpu": "fake", "memory_used_mib": 0, "memory_total_mib": 12000, "memory_free_mib": 12000,
                "utilization_percent": 0, "driver": "0", "processes": 0}
        self.queue = jobs.Queue(root=self.root, gpu_probe=lambda: free, disk_probe=lambda path: 100.0,
                                launcher=lambda command, log, env: self.launched.append(command) or FakeProcess(),
                                killer=lambda pid, created: None)

    def tearDown(self):
        self.temp.cleanup()

    def gpu(self, name):
        return {"schema": "nir4_settings", "name": name, "model": "mbert_squad1", "corpus": "demo", "device": "cuda"}

    def test_j1_a_job_finished_while_the_server_was_down_is_complete(self):
        job = self.queue.submit(DEMO, until="generate")
        self.queue.update(job["id"], expect="queued", state="running", pid=None, pid_created=None)
        stage = pipeline.Run(job["settings"], self.root).stage("generate")
        stage.dir.mkdir(parents=True)
        stage.path.write_text(json.dumps({"status": "complete", "progress": {}}), encoding="utf-8")
        self.queue.refresh(self.queue.get(job["id"]))  # no process object, no live process: the server was down
        self.assertEqual(self.queue.get(job["id"])["state"], "complete")

    def test_j2_a_starting_job_holds_the_slot_of_its_device(self):
        first = self.queue.submit(self.gpu("first"))
        second = self.queue.submit(self.gpu("second"))
        self.queue.update(first["id"], expect="queued", state="starting", updated_utc=jobs.now())
        self.queue.tick()
        self.assertEqual(self.launched, [])
        self.assertEqual(self.queue.get(second["id"])["state"], "queued")

    def test_j3_a_starting_or_stopping_job_holds_its_directory(self):
        for state in ("starting", "stopping"):
            with self.subTest(state=state):
                job = self.queue.submit({**DEMO, "name": f"dir-{state}"})
                self.queue.update(job["id"], expect="queued", state=state, updated_utc=jobs.now())
                with self.assertRaisesRegex(jobs.JobError, "занят задачей"):
                    self.queue.submit({**DEMO, "name": f"dir-{state}"})


class PipelineMutantsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_p1_a_derived_stage_refuses_changed_code(self):
        """A derived stage (read, report) is computed again when only its inputs changed; changed code refuses."""
        run = pipeline.Run(settings.normalize(DEMO), self.root).open()
        stage = run.stage("read")
        self.assertFalse(stage.begin({"x": "1"}, {"code": "1"}, derived=True))
        stage.finish([], {})
        again = run.stage("read")
        self.assertFalse(again.begin({"x": "2"}, {"code": "1"}, derived=True))  # computed again
        again.finish([], {})
        with self.assertRaisesRegex(pipeline.PipelineError, "изменились code"):
            run.stage("read").begin({"x": "2"}, {"code": "2"}, derived=True)

    def minimize_inputs(self):
        s = settings.normalize({**DEMO, "budgets": [4, 8]})
        records = [{"strategy": "S0", "context_cluster": "c", "violations": [{"state_id": "v", "query_index": 4}]}]
        space = mock.Mock()
        space.representative = {"v": "state v"}

        class Minimizer:
            def __init__(self, *args):
                self.asked = ["m1", "m2", "o1"]

            def minimize(self, state):
                return {"minimal": {"state_id": "v", "length": 1}}, {"id": "v"}
        return s, records, space, Minimizer

    def test_p2_q_min_counts_the_violation_found_at_the_budget(self):
        """Q_min at budget b counts the queries of the minimizations of the violations found at query_index <= b that
        the search did not ask in its first b queries."""
        s, records, space, minimizer = self.minimize_inputs()
        order = ["o1", "o2", "o3", "v", "o5", "o6", "o7", "o8"]
        with mock.patch("nir4.minimize.Minimizer", minimizer), \
                mock.patch.object(search, "run", lambda *args, **kwargs: (records[0], {}, order)):
            lines, _ = pipeline.minimize_question(s, space, 0, records, None, False)
        qmin = [json.loads(l) for l in lines if json.loads(l)["type"] == "qmin"][0]
        self.assertEqual(qmin["q_min"], {"4": 2, "8": 2})  # m1, m2 (o1 was asked by the search)

    def test_p4_a_search_repeated_from_the_cache_must_give_its_record(self):
        s = settings.normalize({**DEMO, "profile": "P-base"})
        run = pipeline.Run(s, self.root).open()
        searched = run.stage("search")
        searched.begin({}, {}, total=1)
        path = searched.dir / "searches.jsonl"
        path.write_text(json.dumps({"input_index": 0, "strategy": "S1", "violations": [{"state_id": "v"}]}) + "\n",
                        encoding="utf-8")
        searched.finish([path], {})
        lines = [json.dumps({"type": "qmin", "input_index": 0, "combo": "x", "strategy": "S1", "q_min": {},
                             "record_same": False}), json.dumps({"type": "done", "input_index": 0})]
        with mock.patch.object(pipeline, "minimize_question", lambda *args: (lines, [])), \
                mock.patch.object(pipeline, "build_space", lambda *args: None), \
                mock.patch.object(pipeline, "engines", lambda s: (None, None)):
            with self.assertRaisesRegex(pipeline.PipelineError, "разошёлся с его записью"):
                pipeline.minimize_stage(run)


if __name__ == "__main__":
    unittest.main()
