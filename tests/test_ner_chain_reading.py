"""Reading of the chains of the NER experiment (PLAN_NER.md, задачи 10 и 11; nir_ner/chain_reading.py)."""
import unittest

from nir_ner import chain_reading as c, reading


def search(window, strategy, budget, queries, violations, model="m", searched=True):
    """violations: [(depth, query_index)]."""
    return {"window": window, "model": model, "strategy": strategy, "budget": budget, "searched": searched,
            "queries": queries, "violations": [{"depth": d, "query_index": q} for d, q in violations]}


class NC1Test(unittest.TestCase):
    def test_s1_is_cut_to_the_spend_of_s0(self):
        rows = [search("a", "S0", 16, 3, []), search("a", "S1", 16, 9, [(2, 5)]),       # found by S1 after 3: no win
                search("b", "S0", 16, 4, []), search("b", "S1", 16, 9, [(1, 4)]),       # found within 4: a win
                search("c", "S0", 16, 2, [(1, 1)]), search("c", "S1", 16, 6, [(1, 3)]),  # S1 too late: a loss
                search("d", "S0", 16, 2, [(1, 2)]), search("d", "S1", 16, 6, [(1, 1)]),  # both
                search("e", "S0", 16, 0, [], searched=False), search("e", "S1", 16, 0, [], searched=False)]
        result = c.nc1(rows, "m")
        self.assertEqual((result["windows"], result["wins"], result["losses"], result["both"], result["neither"]),
                         (4, 1, 1, 1, 1))
        self.assertEqual(result["reading"], reading.LOW_DATA)
        self.assertEqual((result["share_s0"], result["share_s1_equal_spend"], result["share_s1_full"]), (0.5, 0.5, 1.0))

    def test_shown_and_not_shown(self):
        wins = []
        for i in range(7):
            wins += [search(f"w{i}", "S0", 16, 2, []), search(f"w{i}", "S1", 16, 4, [(1, 2)])]
        self.assertEqual(c.nc1(wins, "m")["reading"], reading.SHOWN)
        losses = []
        for i in range(7):
            losses += [search(f"w{i}", "S0", 16, 2, [(1, 1)]), search(f"w{i}", "S1", 16, 4, [])]
        self.assertEqual(c.nc1(losses, "m")["reading"], reading.NOT_SHOWN)


class DescriptiveTest(unittest.TestCase):
    def test_only_deep_and_costs(self):
        rows = [search("a", "S2", 64, 10, [(2, 6), (3, 9)]), search("b", "S2", 64, 5, [(1, 1), (2, 4)]),
                search("c", "S2", 64, 3, []), search("a", "S0", 16, 4, []), search("b", "S0", 16, 2, [(1, 1)])]
        deep = c.only_deep(rows, "m")
        self.assertEqual((deep["windows"], deep["with_violation"], deep["only_depth_2_or_more"]), (3, 2, 1))
        self.assertEqual(deep["window_ids"], ["a"])
        cost = c.costs(rows, "m")
        self.assertEqual((cost["S2|64"]["queries"], cost["S2|64"]["mean_queries"]), (18, 6.0))
        self.assertEqual(cost["S0|16"]["queries_to_first_violation"], {1: 1})

    def test_nc2_distinct_long_chains(self):
        def m(model, strategy, length, state, klass, budget=16):
            return {"model": model, "strategy": strategy, "budget": budget, "window": "w", "class": klass,
                    "fully_checked": length > 1 or None, "minimal": {"length": length, "state_id": state, "move_ids": []}}
        result = c.nc2([m("a", "S1", 2, "x", "interaction"), m("a", "S2", 2, "x", "interaction"),
                        m("b", "S2", 1, "y", "single_step"), m("b", "S2", 2, "z", "interaction", budget=64)])
        self.assertEqual(result["by_model_strategy"]["a|S1"], {"chains": 1, "fully_checked": 1, "interaction": 1,
                                                              "length_2": 1})
        # every budget enters the list of the states to review; the table is that of the main budget
        self.assertEqual([e["state_id"] for e in result["distinct_long_minimal_states"]], ["x", "z"])
        self.assertEqual(result["distinct_long_minimal_states"][0]["strategies"], ["S1", "S2"])
        self.assertEqual(result["distinct_long_minimal_states"][1]["budgets"], [64])
        self.assertNotIn("b|S2", {k for k, v in result["by_model_strategy"].items() if "length_2" in v})


class EvalChainReadingTest(unittest.TestCase):
    """The reading of the chains of eval (in git) is repeated from the records (outside git) byte for byte."""

    def test_repeat_gives_the_same_bytes(self):
        import json
        from scripts import ner_eval
        from tests import needs
        needs.require("outputs/ner/eval/chains/searches.jsonl", "outputs/ner/eval/chains/minimizations.jsonl",
                      "outputs/ner/eval/chains/spaces.jsonl")
        document = ner_eval.read_chains("eval", write=False)
        self.assertEqual(json.dumps(document, ensure_ascii=False, indent=1) + "\n",
                         (needs.ROOT / "outputs/ner/eval/chains/reading.json").read_text(encoding="utf8"))
        self.assertEqual(document["nc1"]["verdict"], reading.verdict(document["nc1"]["readings"]))
        long = document["nc2"]["distinct_long_minimal_states"]
        self.assertEqual(len(document["nc2"]["labels"]), len(long))  # every minimal state of length >= 2 is labelled


if __name__ == "__main__":
    unittest.main()
