"""Review selection of the main experiment (research/main_experiment_protocol.md, frozen in З16)."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts import audit_sberquad as audit
from scripts import review_selection as rs

PACKET_FIELDS = {"item", "context", "question", "answers", "new_context", "new_answers"}


def setUpModule():
    # the temporary directories of these tests live in .cache/, which a clone does not have
    # (REVIEW.md, finding 13; PLAN_REVIEW_FIXES.md, Задача 17)
    (audit.ROOT / ".cache").mkdir(exist_ok=True)


def summary(status, family="time_group_move", cluster="c0"):
    return {"status": status, "derivations": 1, "reason_codes": [], "family": family, "position": "sentence_start",
            "context_cluster": cluster, "source_id": 1, "input_index": 0,
            "item": {"context": "a", "question": "q", "answers": [], "new_context": "b", "new_answers": []}}


def synthetic_runs():
    """400 allowed tests nested M0 ⊂ M1 ⊂ M2+S ⊂ M2 ⊂ M2+L; 100 DEFER-only and 100 REJECT-only tests."""
    runs = {m: {} for m in rs.METHODS}
    allowed_up_to = {"M0": 100, "M1": 200, "M2+S": 300, "M2": 350, "M2+L": 400}
    for i in range(400):
        family = "place_group_move" if i >= 320 else ("time_group_move" if i % 2 else "argument_group_move")
        for m in rs.METHODS:
            if m in ("M0", "M1") and family not in rs.HISTORICAL_FAMILIES:
                continue
            runs[m][f"k{i}"] = summary("ALLOW" if i < allowed_up_to[m] else "DEFER", family, f"c{i % 97}")
    for i in range(100):
        for m in rs.METHODS:
            runs[m][f"d{i}"] = summary("DEFER" if m == "M2" else "REJECT", cluster=f"c{i % 40}")
            runs[m][f"r{i}"] = summary("REJECT", cluster=f"c{i % 40}")
    return runs


class SelectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = synthetic_runs()
        cls.selection, cls.packet = rs.select(cls.runs)

    def test_main_sample_is_the_hash_order_of_the_union(self):
        union = {f"k{i}" for i in range(400)}
        expected = sorted(union, key=lambda k: rs.order("main", k))[:rs.MAIN_SIZE]
        self.assertEqual(self.selection["samples"]["main"], sorted(expected))
        self.assertEqual(self.selection["inclusion_probabilities"]["main"], 150 / 400)
        self.assertEqual(self.selection["sizes"]["union_allowed"], 400)

    def test_strata_follow_their_definitions_and_caps(self):
        samples, sizes = self.selection["samples"], self.selection["sizes"]
        self.assertEqual((sizes["stratum_lexicon"], sizes["stratum_new_families"], sizes["stratum_subtree"]), (50, 80, 50))
        self.assertEqual(len(samples["lexicon"]), 30)
        self.assertTrue(all(350 <= int(k[1:]) < 400 for k in samples["lexicon"]))
        self.assertEqual(len(samples["new_families"]), 15)
        self.assertTrue(all(int(k[1:]) >= 320 for k in samples["new_families"]))
        self.assertEqual(len(samples["subtree"]), 15)
        self.assertTrue(all(300 <= int(k[1:]) < 350 for k in samples["subtree"]))

    def test_controls_are_never_allowed_and_one_per_context(self):
        items = {it["key"]: it for it in self.selection["items"]}
        defer, reject = self.selection["samples"]["controls_defer"], self.selection["samples"]["controls_reject"]
        # 40 contexts only: 25 DEFER controls, the REJECT pool can use the 15 remaining contexts.
        self.assertEqual((len(defer), len(reject)), (25, 15))
        self.assertTrue(all(k.startswith("d") for k in defer) and all(k.startswith("r") for k in reject))
        clusters = [items[k]["context_cluster"] for k in defer + reject]
        self.assertEqual(len(clusters), len(set(clusters)))
        for k in defer + reject:
            self.assertNotIn("ALLOW", items[k]["methods"].values())

    def test_short_pool_is_filled_from_the_other(self):
        runs = synthetic_runs()
        for m in rs.METHODS:
            for i in range(100):
                runs[m][f"d{i}"]["context_cluster"] = f"d{i}"
                if i >= 5:
                    del runs[m][f"r{i}"]
        selection, _ = rs.select(runs)
        self.assertEqual(len(selection["samples"]["controls_reject"]), 5)
        self.assertEqual(len(selection["samples"]["controls_defer"]), 45)

    def test_packet_hides_methods_families_and_decisions(self):
        self.assertTrue(all(set(p) == PACKET_FIELDS for p in self.packet))
        keys = [it["key"] for it in self.selection["items"]]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual([it["item"] for it in self.selection["items"]], [p["item"] for p in self.packet])
        self.assertEqual(keys, sorted(keys, key=lambda k: rs.order("order", k)))
        chosen = set().union(*map(set, self.selection["samples"].values()))
        self.assertEqual(chosen, set(keys))

    def test_selection_is_deterministic_and_small_unions_are_taken_whole(self):
        self.assertEqual(rs.select(synthetic_runs()), (self.selection, self.packet))
        runs = synthetic_runs()
        for m in rs.METHODS:
            for i in range(100, 400):
                runs[m].pop(f"k{i}", None)
        selection, _ = rs.select(runs)
        self.assertEqual(len(selection["samples"]["main"]), 100)
        self.assertEqual(selection["inclusion_probabilities"]["main"], 1.0)

    def test_all_five_methods_are_required(self):
        runs = synthetic_runs()
        del runs["M2+L"]
        with self.assertRaises(ValueError):
            rs.select(runs)


class ReadRunTest(unittest.TestCase):
    def test_two_derivations_of_one_test_are_one_test(self):
        def candidate(status, family, sha="t1"):
            return {"decision": {"status": status, "reason_codes": []}, "family": family, "position": "p",
                    "context_sha256": sha, "context": "new", "mapped_answers": [{"text": "x", "start": 3}]}
        record = {"source_sha256": "s", "input_index": 0,
                  "source": {"id": 7, "context": "old", "question": "q", "answers": {"text": ["x"], "answer_start": [2]}},
                  "candidates": [candidate("REJECT", "place_group_move"), candidate("ALLOW", "time_group_move"),
                                 candidate("DEFER", "argument_group_move", "t2")]}
        with tempfile.TemporaryDirectory(dir=audit.ROOT / ".cache") as name:
            path = Path(name) / "run.jsonl"
            path.write_text(json.dumps(record) + "\n", encoding="utf8")
            tests = rs.read_run(path)
        self.assertEqual(len(tests), 2)
        merged = tests["s:t1:3"]
        self.assertEqual((merged["status"], merged["family"], merged["derivations"]), ("ALLOW", "time_group_move", 2))
        self.assertEqual(merged["item"]["answers"], [{"text": "x", "start": 2}])


class RubricTest(unittest.TestCase):
    def test_statuses(self):
        good = {"source": "OK", "meaning": "SAME", "answer": "CORRECT", "grammar": "OK"}
        self.assertEqual(rs.statuses(good), ("PLAUSIBLE", "PLAUSIBLE"))
        self.assertEqual(rs.statuses(dict(good, grammar="UNSURE")), ("REVIEW", "REVIEW"))
        self.assertEqual(rs.statuses(dict(good, meaning="UNSURE", answer="WRONG")), ("REJECT", "REJECT"))
        self.assertEqual(rs.statuses(dict(good, source="QUESTIONABLE")), ("PLAUSIBLE", "REVIEW"))
        self.assertEqual(rs.statuses(dict(good, source="DEFECT")), ("PLAUSIBLE", "REJECT"))
        with self.assertRaises(ValueError):
            rs.statuses(dict(good, grammar="MARKED"))


if __name__ == "__main__":
    unittest.main()
