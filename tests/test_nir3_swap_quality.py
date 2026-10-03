"""Quality of sentence_swap (PLAN_NIR3.md, Задача 14в; scripts/nir3_swap_quality.py, research/NIR3.md §22).

The statuses equal those of NIR-1 when coherence is OK and coherence is a field of the transformation; the decision
rule and its thresholds; the saved samples (parity of the context hash, one swap per context, limits, no decisions
in the packet, labels written against the packet) and the saved results recomputed from the labels.
"""
import itertools
import json
import tempfile
import unittest
from pathlib import Path

from scripts import nir3_swap_quality as quality
from scripts.audit_sberquad import digest
from scripts.review_selection import FIELDS, statuses as nir1_statuses


class RuleTest(unittest.TestCase):
    def test_statuses_extend_nir1(self):
        for values in itertools.product(*FIELDS.values()):
            label = dict(zip(FIELDS, values))
            self.assertEqual(quality.statuses({**label, "coherence": "OK"}), nir1_statuses(label))
            transformation, overall = quality.statuses({**label, "coherence": "BROKEN"})
            self.assertEqual(transformation, "REJECT")
            if nir1_statuses(label)[0] == "PLAUSIBLE":
                self.assertEqual(quality.statuses({**label, "coherence": "UNSURE"})[0], "REVIEW")

    def test_decision_thresholds(self):
        self.assertEqual(quality.decide(0.80), "allow_in_all_profiles")
        self.assertEqual(quality.decide(0.7999), "allow_in_p_wide_only")
        self.assertEqual(quality.decide(0.60), "allow_in_p_wide_only")
        self.assertEqual(quality.decide(0.5999), "not_in_experiment")
        self.assertEqual(quality.decide(None), "no_allow_items")


def saved(parity):
    return quality.OUTPUT / parity


class SavedTest(unittest.TestCase):
    def check(self, parity, digits):
        directory = saved(parity)
        selection = json.loads((directory / "selection.json").read_text(encoding="utf8"))
        packet_text = (directory / "packet.jsonl").read_text(encoding="utf8")
        packet = [json.loads(line) for line in packet_text.splitlines()]
        self.assertEqual(selection["packet_sha256"], digest(packet_text))
        items = selection["items"]
        self.assertTrue(all(i["context_sha256"][-1] in digits for i in items))
        self.assertEqual(len({i["context_sha256"] for i in items}), len(items))  # one swap per context
        for pool, limit in quality.LIMITS.items():
            self.assertLessEqual(sum(i["pool"] == pool for i in items), limit)
            self.assertTrue(all(i["decision"] == i["pool"] for i in items))
        hidden = {"pool", "decision", "reason_codes", "move_id", "sentence_index", "input_index"}
        self.assertTrue(all(not hidden & set(p) for p in packet))
        labels = [json.loads(line) for line in (directory / "labels.jsonl").read_text(encoding="utf8").splitlines()]
        self.assertTrue(all(l["packet_sha256"] == selection["packet_sha256"] and l["independent"] is False
                            for l in labels))
        with tempfile.TemporaryDirectory() as temp:  # the saved result is recomputed from the labels
            copy = Path(temp) / parity
            copy.mkdir()
            for name in ("packet.jsonl", "selection.json", "labels.jsonl"):
                (copy / name).write_bytes((directory / name).read_bytes())
            again = quality.score(parity, Path(temp))
        result = json.loads((directory / "result.json").read_text(encoding="utf8"))
        self.assertEqual(again, result)
        return result

    @unittest.skipUnless((saved("even") / "result.json").exists(), "the first evaluation is not scored")
    def test_first_evaluation(self):
        result = self.check("even", quality.EVEN)
        self.assertEqual(result["pools"]["ALLOW"]["items"], 80)
        self.assertEqual(result["decision"], quality.decide(result["pools"]["ALLOW"]["plausible"]))

    @unittest.skipUnless((saved("odd") / "result.json").exists(), "the second evaluation is not scored")
    def test_second_evaluation(self):
        result = self.check("odd", quality.ODD)
        self.assertEqual(result["decision"], quality.decide(result["pools"]["ALLOW"]["plausible"]))


if __name__ == "__main__":
    unittest.main()
