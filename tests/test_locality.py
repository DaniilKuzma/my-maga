"""Locality condition --locality boundary (PLAN.md, З28; method.md §13)."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from nir1.ext.locality import CODE, LocalityGenerator, agreement_chains, locality_check
from nir1.generator import Generator
from scripts import audit_sberquad as audit
from scripts.check_qa_export import validate
from tests import needs

ROOT = audit.ROOT
FIVE = ("time_group_move", "argument_group_move", "source_group_move", "place_group_move", "adverbial_clause_swap")


def token(ident, text, head, rel, start, pos="NOUN", **feats):
    return {"id": ident, "text": text, "head_id": head, "rel": rel, "start": start, "stop": start + len(text),
            "pos": pos, "feats": feats}


def sentence(*rows):
    """Tokens from (text, head, rel, pos, feats) rows separated by single spaces; ids 1..n, root head 0."""
    tokens, offset = [], 0
    for ident, (text, head, rel, pos, feats) in enumerate(rows, 1):
        tokens.append(token(ident, text, head, rel, offset, pos, **feats))
        offset += len(text) + 1
    return tokens


def export(record, candidate):
    return {"schema": "qa_handoff", "id": "t", "input_index": 0, "source": record["source"],
            "source_sha256": record["source_sha256"], "context": candidate["context"],
            "question": record["source"]["question"], "answers": candidate["answers"],
            "mapped_answers": candidate["mapped_answers"], "character_map": candidate["character_map"],
            "capitalization_changes": candidate["capitalization_changes"],
            "status": "AUTOMATIC_ALLOW_NOT_SEMANTICALLY_VERIFIED"}


ACC = {"Case": "Acc", "Number": "Sing", "Gender": "Fem"}
# «Завод выпускал новую дорогу в 1990 году»: group «в 1990 году» (ids 5-7) of predicate 2.
TREE = sentence(("Завод", 2, "nsubj", "NOUN", {"Case": "Nom"}), ("выпускал", 0, "root", "VERB", {}),
                ("новую", 4, "amod", "ADJ", ACC), ("дорогу", 2, "obj", "NOUN", ACC),
                ("в", 7, "case", "ADP", {}), ("1990", 7, "amod", "ADJ", {}), ("году", 2, "obl", "NOUN", {"Case": "Loc"}))


class ConditionTest(unittest.TestCase):
    def start(self, ident):
        return TREE[ident - 1]["start"]

    def test_inside_a_foreign_subtree_is_a_violation(self):
        result = locality_check(TREE, [5, 6, 7], 2, self.start(4))  # «новую | дорогу»
        self.assertEqual(result["hard_reasons"], [CODE])
        self.assertEqual({(v["constituent"], v["text"]) for v in result["violations"]},
                         {("subtree", "дорогу"), ("agreement", "новую дорогу")})

    def test_constituent_boundaries_are_allowed(self):
        for ident in (1, 2, 3):  # sentence start, before the predicate, before the object group
            self.assertEqual(locality_check(TREE, [5, 6, 7], 2, self.start(ident))["violations"], [], ident)

    def test_predicate_and_its_ancestors_are_exempt(self):
        # Group «новую» (id 3) of predicate «дорогу» (id 4): the root and «дорогу» contain the predicate.
        result = locality_check(TREE, [3], 4, self.start(5))
        self.assertEqual([v["text"] for v in result["violations"] if v["constituent"] == "subtree"], [])
        self.assertEqual(result["exempt_token_ids"], [2, 4])

    def test_agreement_chain_needs_agreement_and_ignores_the_tree(self):
        broken = [dict(t, head_id=2) for t in TREE]  # every token attached to the root: no NP subtree
        result = locality_check(broken, [5, 6, 7], 2, self.start(4))
        self.assertEqual([v["constituent"] for v in result["violations"]], ["agreement"])
        # «новой» has no accusative reading in the tagger or in pymorphy3.
        other_case = [dict(t, text="новой", feats={"Case": "Gen", "Number": "Sing", "Gender": "Fem"})
                      if t["id"] == 3 else t for t in broken]
        self.assertEqual(agreement_chains([t for t in other_case if t["id"] not in {5, 6, 7}]), [])

    def test_noncontiguous_subtrees_are_skipped_and_cycles_terminate(self):
        cyclic = [dict(t, head_id=3) if t["id"] == 4 else dict(t, head_id=4) if t["id"] == 3 else t for t in TREE]
        result = locality_check(cyclic, [5, 6, 7], 2, self.start(2))
        self.assertIsInstance(result["violations"], list)
        gapped = [dict(t, head_id=1) if t["id"] == 4 else t for t in TREE]  # «Завод … дорогу» with a gap
        self.assertGreaterEqual(locality_check(gapped, [5, 6, 7], 2, self.start(2))["noncontiguous_subtrees"], 1)


def diagnostic_cases():
    document = json.loads((ROOT / "data/diagnostic_cases.json").read_text(encoding="utf8"))
    return [c for c in document["cases"] if c["family"] == "locality_boundary"]


class DiagnosticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generator = LocalityGenerator(candidates="all", positions="clause", families=FIVE, locality="boundary")
        cls.frozen = Generator(candidates="all", positions="clause", families=FIVE)

    def source(self, case):
        state = case["states"][0]
        return {"context": state["text"], "question": case["question"],
                "answers": {"text": [state["answer"]["text"]], "answer_start": [state["answer"]["start"]]}}

    def test_cases_match_recorded_expectations(self):
        cases = diagnostic_cases()
        self.assertEqual([c["id"] for c in cases], [f"D{i}" for i in range(43, 51)])
        for case in cases:
            expected = case["locality_expectation"]
            record = self.generator.generate(self.source(case))
            candidate = next(c for c in record["candidates"] if c["context"] == expected["candidate_context"])
            self.assertEqual(candidate["family"], case["rule_family"], case["id"])
            self.assertEqual(candidate["pre_locality_decision"]["status"], expected["pre_locality_status"], case["id"])
            self.assertEqual(candidate["decision"]["status"], expected["status"], case["id"])
            check = candidate["locality_check"]
            self.assertEqual(check.get("applicable", True), expected["applicable"], case["id"])
            found = [f"{v['constituent']}:{v['text']}" for v in check.get("violations", [])]
            self.assertEqual(found, expected["constituents"], case["id"])
            self.assertEqual(CODE in candidate["decision"]["reason_codes"], bool(found), case["id"])
            if candidate["answers"] is not None:
                validate(export(record, candidate))

    def test_boundary_only_adds_the_code_and_none_is_the_frozen_generator(self):
        plain = LocalityGenerator(candidates="all", positions="clause", families=FIVE)
        for case in diagnostic_cases():
            frozen = self.frozen.generate(self.source(case))
            self.assertEqual(plain.generate(self.source(case)), frozen, case["id"])
            bounded = self.generator.generate(self.source(case))
            for before, after in zip(frozen["candidates"], bounded["candidates"]):
                self.assertEqual(after["pre_locality_decision"], before["decision"])
                self.assertEqual({k: v for k, v in after.items()
                                  if k not in {"decision", "pre_locality_decision", "locality_check"}},
                                 {k: v for k, v in before.items() if k != "decision"})
                if CODE not in after["decision"]["reason_codes"]:
                    self.assertEqual(after["decision"], before["decision"])

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            LocalityGenerator(locality="strict")


class CliTest(unittest.TestCase):
    def run_cli(self, script, output, *extra):
        subprocess.run([sys.executable, str(ROOT / script), str(ROOT / "data/generator_demo.jsonl"),
                        "--output", str(output), *extra], check=True, capture_output=True)

    def test_none_equals_generate_qa_and_boundary_changes_the_identity(self):
        with tempfile.TemporaryDirectory() as name:
            base, ext, bounded = (Path(name) / d / "run.jsonl" for d in ("base", "ext", "bounded"))
            self.run_cli("scripts/generate_qa.py", base, "--candidates", "all")
            self.run_cli("scripts/generate_ext.py", ext, "--candidates", "all", "--locality", "none")
            for suffix in (".jsonl", ".allowed.jsonl", ".manifest.json", ".summary.json"):
                self.assertEqual(base.with_suffix(suffix).read_bytes(), ext.with_suffix(suffix).read_bytes(), suffix)
            self.run_cli("scripts/generate_ext.py", bounded, "--candidates", "all", "--locality", "boundary")
            manifest = json.loads(bounded.with_suffix(".manifest.json").read_text(encoding="utf8"))
            self.assertEqual(manifest["locality"], "boundary")
            self.assertIn("nir1/ext/locality.py", manifest["code_sha256"])
            result = subprocess.run([sys.executable, str(ROOT / "scripts/generate_ext.py"),
                                     str(ROOT / "data/generator_demo.jsonl"), "--output", str(bounded),
                                     "--candidates", "all", "--resume"], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)  # resuming a boundary run without the option is refused
            subprocess.run([sys.executable, str(ROOT / "scripts/check_qa_export.py"),
                            str(bounded.with_suffix(".allowed.jsonl"))], check=True, capture_output=True)


class DevelopmentSummaryTest(unittest.TestCase):
    def test_development_summary(self):
        path = ROOT / "outputs/locality/development.json"
        summary = json.loads(path.read_text(encoding="utf8"))
        self.assertTrue(summary["cli_equals_condition_on_reference_run"])
        self.assertEqual(summary["code_sha256"]["nir1/ext/locality.py"],
                         audit.digest((ROOT / "nir1/ext/locality.py").read_bytes()))
        self.assertEqual(summary["M2"]["allow"] - summary["M2+B"]["allow"], len(summary["removed_allow"]))
        self.assertTrue(all(item["verdict"] in {"defect", "acceptable"} and item["independent"] is False
                            for item in summary["development_view"]["items"]))


if __name__ == "__main__":
    unittest.main()


@needs.need("outputs/locality/fresh/M2/run.jsonl", "outputs/locality/fresh/M2_B/run.jsonl")
class FreshCheckTest(unittest.TestCase):
    """З29: registered data, runs, selection, reviews and the part (б) summary are reproducible."""

    @classmethod
    def setUpClass(cls):
        from scripts import locality_experiment as experiment
        cls.experiment = experiment
        cls.fresh = ROOT / "outputs/locality/fresh"

    def load(self, name):
        return json.loads((self.fresh / name).read_text(encoding="utf8"))

    def test_data_and_runs_match_their_registration(self):
        data = self.load("data.json")
        self.assertEqual(audit.digest((ROOT / data["path"]).read_bytes()), data["sha256"])
        self.assertIn(data["sha256"], (ROOT / "research/locality_protocol.md").read_text(encoding="utf8"))
        self.assertEqual(data["contexts_shared_with_ranks_1_1500"], 0)
        runs = self.load("runs.json")
        self.assertTrue(runs["cli_equals_condition_on_M2_run"])
        for run in runs["runs"].values():
            self.assertEqual(audit.digest((ROOT / run["path"]).read_bytes()), run["sha256"])
            self.assertEqual(run["checker"]["violations"], 0)
            self.assertEqual(run["checker"]["cli_exit_code"], 0)

    def test_selection_and_packet_are_reproduced(self):
        document, packet = self.experiment.fresh_selection()
        self.assertEqual(document, self.load("selection.json"))
        saved = [json.loads(line) for line in (self.fresh / "packet.jsonl").read_text(encoding="utf8").splitlines()]
        self.assertEqual(packet, saved)
        self.assertTrue(all(set(p) == {"item", "context", "question", "answers", "new_context", "new_answers"}
                            for p in saved))  # the packet does not show removed/kept

    def test_reviews_belong_to_the_packet_and_statuses_are_derived(self):
        items, _, document = self.experiment.fresh_reviews()
        self.assertFalse(document["independent"])
        self.assertEqual(len(items), len(self.load("selection.json")["items"]))

    def test_summary_part_b_is_reproduced(self):
        summary = json.loads((ROOT / "outputs/locality/summary.json").read_text(encoding="utf8"))
        part = self.experiment.part_b()
        part["readings"].update(self.experiment.decide(summary["part_a_balance_pooled"], part["readings"]))
        self.assertEqual(json.loads(json.dumps(part)), summary["part_b"])
        self.assertEqual(summary["code_sha256"]["nir1/ext/locality.py"],
                         audit.digest((ROOT / "nir1/ext/locality.py").read_bytes()))
