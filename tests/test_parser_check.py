import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from nir1.generator import Generator
from scripts import audit_sberquad as audit
from scripts.generate_qa import fingerprint
from tests import needs


def setUpModule():
    # the temporary directories of these tests live in .cache/, which a clone does not have
    # (REVIEW.md, finding 13; PLAN_REVIEW_FIXES.md, Задача 17)
    (audit.ROOT / ".cache").mkdir(exist_ok=True)


def saved_records():
    return [json.loads(line) for line in (audit.ROOT / "outputs/confirmation/run.jsonl").read_text(encoding="utf8").splitlines()]


class ParserCheckTests(unittest.TestCase):
    @needs.need("outputs/confirmation/run.jsonl")
    def test_filter_replays_every_saved_candidate_without_mutating_text_or_mapping(self):
        count = 0
        for record in saved_records():
            baseline = record["natasha"]
            if not baseline["candidates"]:
                continue
            tokens = baseline["comparison_tokens"]
            parsed = {"tokens": tokens["natasha"], "sentences": [{"token_ids": [t["id"] for t in tokens["natasha"]]}]}
            secondary = Mock()
            secondary.parse.return_value = {"tokens": tokens["udpipe"]}
            generator = Generator(parser_check="subtree", second_parser=secondary)
            candidates = copy.deepcopy(baseline["candidates"])
            generator.check_subtrees(record["source"], parsed, {"sentence_index": 0}, candidates)
            secondary.parse.assert_called_once_with(record["source"]["context"])
            for original, current in zip(baseline["candidates"], candidates):
                count += 1
                self.assertEqual(current["pre_parser_decision"], original["decision"])
                self.assertEqual(current["decision"]["status"], original["agreement_decisions"]["subtree"]["status"])
                for key in ["context", "answer", "character_map", "output_check"]:
                    self.assertEqual(current[key], original[key])
                if original["decision"]["status"] != "ALLOW":
                    self.assertEqual(current["decision"], original["decision"])
        self.assertEqual(count, 134)

    def test_segmentation_mismatch_is_a_technical_failure_not_an_allow(self):
        secondary = Mock()
        secondary.parse.return_value = {"tokens": []}
        generator = Generator(parser_check="subtree", second_parser=secondary)
        with self.assertRaisesRegex(ValueError, "segmentation"):
            generator.check_subtrees({"context": "А"}, {"tokens": [{"id": "1_1", "start": 0, "stop": 1, "text": "А"}]}, {}, [{}])

    def test_disabled_check_does_not_call_second_parser(self):
        secondary = Mock()
        Generator(second_parser=secondary).check_subtrees({}, {}, {}, [{}])
        secondary.parse.assert_not_called()
        with self.assertRaises(ValueError):
            Generator(parser_check="attachment")

    # the fingerprint of the checked mode hashes the UDPipe model of .cache/udpipe, which a clone does not have
    @needs.udpipe
    def test_optional_model_is_fingerprinted_and_required_only_when_selected(self):
        source = audit.ROOT / "data/generator_demo.jsonl"
        baseline = fingerprint(source, [])
        checked = fingerprint(source, [], "subtree")
        self.assertNotIn("ufal.udpipe", baseline["packages"])
        self.assertIn("ufal.udpipe", checked["packages"])
        self.assertIn("nir1/second_parser.py", checked["code_sha256"])
        with patch("nir1.second_parser.DEFAULT_MODEL", audit.ROOT / ".cache/nonexistent-test-model"):
            with self.assertRaisesRegex(ValueError, "model missing"):
                fingerprint(source, [], "subtree")

    @needs.need("outputs/confirmation/run.jsonl")
    def test_real_parser_integration_matches_frozen_cases(self):
        generator = Generator(parser_check="subtree")
        for record in saved_records():
            if record["source"]["id"] not in {18754, 12871, 6935}:
                continue
            actual = generator.generate(record["source"])
            before = record["natasha"]
            self.assertEqual(len(actual["candidates"]), len(before["candidates"]))
            for old, new in zip(before["candidates"], actual["candidates"]):
                self.assertEqual(new["decision"]["status"], old["agreement_decisions"]["subtree"]["status"])
                self.assertEqual(new["pre_parser_decision"], old["decision"])
                self.assertEqual(new["parser_check"]["extra_tokens"], old["parser_comparison"]["extra_tokens"])
                for field in ["context", "answer", "character_map"]:
                    self.assertEqual(new[field], old[field])

    @needs.need("outputs/confirmation/run.jsonl")
    def test_cli_resume_export_and_mode_change(self):
        records = saved_records()
        rejected = next(r["source"] for r in records if r["source"]["id"] == 18754)
        accepted = next(r["source"] for r in records if any(c["agreement_decisions"]["subtree"]["status"] == "ALLOW" for c in r["natasha"]["candidates"]))
        with tempfile.TemporaryDirectory(dir=audit.ROOT / ".cache") as name:
            directory = Path(name)
            self.assertEqual(directory.resolve().parent, (audit.ROOT / ".cache").resolve())
            source = directory / "input.jsonl"
            source.write_text("".join(audit.canonical(s) + "\n" for s in [rejected, accepted]), encoding="utf8")
            output = directory / "resumed.jsonl"
            full = directory / "full.jsonl"
            def run(out, *args):
                return subprocess.run([sys.executable, str(audit.ROOT / "scripts/generate_qa.py"), str(source), "--output", str(out), *args], cwd=audit.ROOT, capture_output=True, text=True, encoding="utf8")
            first = run(output, "--parser-check", "subtree", "--max-records", "1")
            self.assertEqual(first.returncode, 0, first.stderr)
            prefix = output.read_bytes()
            refused = run(output, "--resume")
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("changed", refused.stderr)
            self.assertEqual(output.read_bytes(), prefix)
            for result in [run(output, "--parser-check", "subtree", "--resume"), run(full, "--parser-check", "subtree")]:
                self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(output.read_bytes(), full.read_bytes())
            summary = json.loads(output.with_suffix(".summary.json").read_text(encoding="utf8"))
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["parser_check"]["newly_deferred"], 1)
            exported = [json.loads(l) for l in output.with_suffix(".allowed.jsonl").read_text(encoding="utf8").splitlines()]
            self.assertTrue(exported)
            for row in exported:
                self.assertEqual(row["parser_check"], "subtree")
                answer = row["answers"]["text"][0]
                start = row["answers"]["answer_start"][0]
                self.assertEqual(row["context"][start:start + len(answer)], answer)
                self.assertIn("NOT_SEMANTICALLY_VERIFIED", row["status"])
