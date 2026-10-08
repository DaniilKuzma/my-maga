import json
import unittest

from nir1.placement import PlacementGenerator, clause_owners, predicate_members
from scripts import audit_sberquad as audit
from tests import needs

AUDIT_PARQUET = audit.ROOT / needs.SBERQUAD


class ClauseTests(unittest.TestCase):
    def token(self, key, head, rel, pos="VERB", text="слово"):
        return {"id": key, "head_id": head, "rel": rel, "pos": pos, "text": text}

    def test_cycles_missing_heads_and_multiple_roots_are_not_certified(self):
        root = self.token("r", "0", "root")
        for extra in [[self.token("s", "0", "root")], [self.token("s", "missing", "obj")],
                      [self.token("a", "b", "obj"), self.token("b", "a", "obj")]]:
            self.assertIsNone(clause_owners([root] + extra))

    def test_embedded_finite_clause_and_infinitive_have_separate_owners(self):
        ts = [self.token("r", "0", "root"), self.token("c", "r", "ccomp"),
              self.token("s", "c", "nsubj", "NOUN"), self.token("i", "r", "xcomp"), self.token("o", "i", "obj", "NOUN")]
        self.assertEqual(clause_owners(ts), {"r": "r", "c": "c", "s": "c", "i": "i", "o": "i"})

    def test_predicate_collects_auxiliary_and_negation_but_not_subject(self):
        ts = [self.token("r", "0", "root"), self.token("a", "r", "aux:pass", "AUX"),
              self.token("n", "a", "advmod", "PART", "не"), self.token("s", "r", "nsubj", "NOUN")]
        self.assertEqual({t["id"] for t in predicate_members(ts, "r")}, {"r", "a", "n"})


class RealPlacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = {r["id"]: r for r in [json.loads(s) for s in (audit.ROOT / "data/sberquad_holdout.jsonl").read_text(encoding="utf8").splitlines()]}
        cls.generator = PlacementGenerator()

    def test_date_never_inserted_between_passive_auxiliary_and_participle(self):
        result = self.generator.generate(self.sources[5845])
        candidate = next(c for c in result["candidates"] if c["family"] == "time_group_move")
        self.assertIn("Была создана 2 декабря 1941 года", candidate["context"])
        self.assertEqual(candidate["decision"]["status"], "ALLOW")
        a = candidate["answer"]
        self.assertEqual(candidate["context"][a["start"]:a["end"]], "Центральная касса Свободной Франции")
        self.assertTrue(any("predicate_block" in x["decision"]["reason_codes"] for x in candidate["position_attempts"]))

    def test_scope_change_is_not_automatically_allowed(self):
        r = self.generator.generate(self.sources[19080])
        c = next(c for c in r["candidates"] if c["family"] == "time_group_move")
        self.assertNotEqual(c["decision"]["status"], "ALLOW")
        self.assertIn("scope_marker", c["decision"]["reason_codes"])

    def test_infinitive_object_stays_with_its_own_predicate(self):
        r = self.generator.generate(self.sources[1774])
        c = next(c for c in r["candidates"] if c["family"] == "argument_group_move")
        self.assertIn("предлагал типы общества различать", c["context"])
        self.assertEqual(c["decision"]["status"], "DEFER")
        self.assertIn("parser_disagreement", c["decision"]["reason_codes"])
        self.assertEqual(c["answer"]["text"], "Социолог")
        self.assertNotIn("decisions", c)


class PlacementComparisonIntegrity(unittest.TestCase):
    @needs.sberquad
    def test_fresh_sample_and_same_groups_with_exact_annotation_transfer(self):
        import pyarrow.parquet as pq
        root = audit.ROOT
        path = root / "outputs/placement/comparison.jsonl"
        records = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]
        source_rows = pq.read_table(AUDIT_PARQUET).to_pylist()
        selected, _ = audit.select_rows(source_rows, 200)
        self.assertEqual([r["source"] for r in records], selected[150:200])
        manifest = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf8"))
        for name, expected in manifest["placement_code"].items():
            self.assertEqual(len(expected), 64)
            self.assertTrue((root / name).exists())
        for r in records:
            self.assertEqual(r["experiment_sha256"], audit.digest(audit.canonical(manifest)))
            baseline = {c["family"]: c for c in r["baseline_candidates"]}
            for c in r["candidates"]:
                self.assertEqual(c["group"], baseline[c["family"]]["group"])
                if c["decision"]["status"] == "ALLOW":
                    a = c["answer"]
                    self.assertEqual(c["context"][a["start"]:a["end"]], a["text"])
                    self.assertEqual(c["output_check"]["status"], "ELIGIBLE")

    def test_all_accepted_texts_have_preliminary_reviews_without_claim_of_independence(self):
        directory = audit.ROOT / "outputs/placement"
        records = [json.loads(s) for s in (directory / "comparison.jsonl").read_text(encoding="utf8").splitlines()]
        reviews = json.loads((directory / "reviews.json").read_text(encoding="utf8"))
        self.assertFalse(reviews["independent"])
        allowed = {c["context_sha256"] for r in records for k in ["candidates", "baseline_candidates"] for c in r[k] if c["decision"]["status"] == "ALLOW"}
        self.assertEqual(set(reviews["reviews"]), allowed)
        for r in records:
            for k in ["candidates", "baseline_candidates"]:
                for c in r[k]:
                    if c["decision"]["status"] == "ALLOW":
                        self.assertEqual(reviews["reviews"][c["context_sha256"]]["source_sha256"], r["source_sha256"])


if __name__ == "__main__":
    unittest.main()
