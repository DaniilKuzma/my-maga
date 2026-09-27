"""Demonstrations of PLAN.md, З12: the default behaviour is pinned to the saved historical demo,
and the extended demo (all families and modes) is consistent and reproducible.

The historical outputs/generator/demo.* must never be regenerated. extended_demo.* is not historical
evidence: if a later task deliberately changes a non-default family, regenerate it with the command
in GENERATOR.md and say so in research/PROGRESS_REPORT.md.
"""
from collections import Counter
import json
import unittest

from nir1.generator import Generator
from nir1.inputs import read_sources
from scripts import audit_sberquad as audit
from scripts.check_qa_export import consume
from scripts.generate_qa import load_reviews

ROOT = audit.ROOT
FAMILIES = ("time_group_move", "argument_group_move", "source_group_move", "place_group_move", "adverbial_clause_swap")
REVIEWS = [ROOT / "research/sberquad_reviews.json", ROOT / "research/admissibility_reviews.json"]


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]


def strip(record):
    return {k: v for k, v in record.items() if k not in {"run_sha256", "record_sha256"}}


class DefaultBehaviourPinnedTest(unittest.TestCase):
    def test_default_settings_reproduce_the_historical_demo(self):
        saved = load(ROOT / "outputs/generator/demo.jsonl")
        generator = Generator(source_reviews=load_reviews(REVIEWS))
        sources = read_sources(ROOT / "data/generator_demo.jsonl", "auto")
        fresh = [dict(generator.generate(source), input_index=i) for i, source in enumerate(sources)]
        self.assertEqual([strip(r) for r in saved], fresh)


class ExtendedDemoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = ROOT / "outputs/generator/extended_demo"
        cls.records = load(cls.base.with_suffix(".jsonl"))
        cls.summary = json.loads(cls.base.with_suffix(".summary.json").read_text(encoding="utf8"))
        cls.manifest = json.loads(cls.base.with_suffix(".manifest.json").read_text(encoding="utf8"))

    def test_saved_demo_is_consistent_and_checkable(self):
        sources = read_sources(ROOT / "data/extended_demo.jsonl", "auto")
        self.assertEqual([r["source"] for r in self.records], sources)
        self.assertEqual(self.manifest["families"], list(FAMILIES))
        self.assertEqual((self.manifest["candidates"], self.manifest["positions"]), ("all", "clause"))
        states = Counter(c["decision"]["status"] for r in self.records for c in r["candidates"])
        self.assertEqual(dict(states), self.summary["candidate_states"])
        for family in FAMILIES:
            self.assertGreater(self.summary["family_candidate_states"][family].get("ALLOW", 0), 0, family)
        report = consume(self.base.with_suffix(".allowed.jsonl"))
        self.assertEqual(report["records"], states["ALLOW"])

    def test_fresh_run_reproduces_the_saved_extended_demo(self):
        generator = Generator(source_reviews=load_reviews(REVIEWS), candidates="all", positions="clause", families=FAMILIES)
        sources = read_sources(ROOT / "data/extended_demo.jsonl", "auto")
        fresh = [dict(generator.generate(source), input_index=i) for i, source in enumerate(sources)]
        self.assertEqual([strip(r) for r in self.records], fresh)


if __name__ == "__main__":
    unittest.main()
