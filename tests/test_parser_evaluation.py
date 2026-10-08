import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from nir1.generator import Generator
from nir1.second_parser import DEFAULT_MODEL, compare_group
from nir1.udpipe_adapter import UDPipeParser
from scripts import audit_sberquad as audit
from scripts.evaluate_parsers import filtered_decision, load_prefix, method_candidates, review_key
from tests import needs


class AgreementTests(unittest.TestCase):
    def test_filters_only_defer_existing_allow_and_never_change_candidate(self):
        for status in ["ALLOW", "DEFER", "REJECT"]:
            candidate = {"context": "Пример.", "decision": {"status": status},
                         "parser_comparison": {"subtree_agrees": True, "attachment_agrees": False}}
            original = copy.deepcopy(candidate)
            self.assertEqual(filtered_decision(candidate, ["subtree_agrees"])["status"], status)
            self.assertEqual(filtered_decision(candidate, ["subtree_agrees", "attachment_agrees"])["status"],
                             "DEFER" if status == "ALLOW" else status)
            self.assertEqual(candidate, original)


@needs.udpipe
class AdapterTests(unittest.TestCase):
    def test_uses_no_natasha_morphology_or_dependencies_and_preserves_boundaries(self):
        with patch("natasha.NewsMorphTagger", side_effect=AssertionError("Natasha morphology used")), \
                patch("natasha.NewsSyntaxParser", side_effect=AssertionError("Natasha syntax used")):
            parser = UDPipeParser()
            text = "Кот спит. Кот играет."
            result = parser.parse(text)
            self.assertEqual([s["token_ids"] for s in result["sentences"]],
                             [["1_1", "1_2", "1_3"], ["2_1", "2_2", "2_3"]])
            for token in result["tokens"]:
                self.assertEqual(text[token["start"]:token["stop"]], token["text"])
            source = {"id": "repeat", "context": text, "question": "Кто играет?",
                      "answers": {"text": ["Кот"], "answer_start": [10]}}
            record = Generator(parser=parser).generate(source)
            self.assertEqual(record["input_check"]["status"], "ELIGIBLE")
            self.assertEqual(record["input_check"]["sentence_index"], 1)


@needs.need("outputs/parser_evaluation/run.jsonl")
class FreshCorpusEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = audit.ROOT / "outputs/parser_evaluation"
        cls.records = [json.loads(line) for line in (cls.directory / "run.jsonl").read_text(encoding="utf8").splitlines()]
        cls.manifest = json.loads((cls.directory / "manifest.json").read_text(encoding="utf8"))
        cls.sources = [json.loads(line) for line in (cls.directory / "input.jsonl").read_text(encoding="utf8").splitlines()]

    def test_exact_ranks_fifty_including_invalid_annotations(self):
        import pyarrow.parquet as pq
        rows = pq.read_table(audit.ROOT / f".cache/sberquad-audit/train-{audit.REVISION}.parquet").to_pylist()
        selected, _ = audit.select_rows(rows, 300)
        self.assertEqual(self.sources, selected[250:300])
        self.assertEqual([r["rank"] for r in self.records], list(range(251, 301)))
        self.assertEqual([r["source"] for r in self.records], self.sources)
        for r in self.records:
            for method in ["natasha", "udpipe"]:
                self.assertEqual(r[method]["source"], r["source"])
                if r[method]["input_check"]["status"] == "DEFER":
                    self.assertFalse(r[method]["candidates"])

    def test_saved_prefix_is_resumable_but_corruption_is_rejected(self):
        self.assertEqual(load_prefix(self.directory / "run.jsonl", self.manifest, self.sources), self.records)
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "prefix.jsonl"
            p.write_text("".join(audit.canonical(r) + "\n" for r in self.records[:3]), encoding="utf8")
            self.assertEqual(load_prefix(p, self.manifest, self.sources), self.records[:3])
            changed = copy.deepcopy(self.records[0])
            changed["rank"] = 999
            p.write_text(audit.canonical(changed) + "\n", encoding="utf8")
            with self.assertRaises(ValueError):
                load_prefix(p, self.manifest, self.sources)

    def test_comparisons_and_answers_are_recomputable(self):
        self.assertEqual(self.manifest["identity"]["input_sha256"], audit.digest((self.directory / "input.jsonl").read_bytes()))
        for r in self.records:
            for c in r["natasha"]["candidates"]:
                tokens = r["natasha"]["comparison_tokens"]
                self.assertEqual(c["parser_comparison"], compare_group(c, tokens["natasha"], tokens["udpipe"]))
            for method in ["natasha", "udpipe"]:
                for c in r[method]["candidates"]:
                    self.assertEqual(c["context_sha256"], audit.digest(c["context"]))
                    if c["answer"]["status"] == "MAPPED":
                        a = c["answer"]
                        self.assertEqual(c["context"][a["start"]:a["end"]], a["text"])

    def test_every_allowed_text_reviewed_and_source_error_separate(self):
        from collections import Counter
        document = json.loads((self.directory / "reviews.json").read_text(encoding="utf8"))
        summary = json.loads((self.directory / "summary.json").read_text(encoding="utf8"))
        self.assertFalse(document["independent"])
        self.assertFalse(document["blind"])
        needed = set()
        for method in ["natasha", "subtree", "subtree_and_attachment", "udpipe"]:
            verdicts = []
            for r in self.records:
                for c, status in method_candidates(r, method):
                    if status != "ALLOW":
                        continue
                    key = review_key(r, c)
                    needed.add(key)
                    review = document["reviews"][key]
                    self.assertEqual(review["transformed_answer"], c["answer"])
                    verdicts.append(review["status"])
            self.assertEqual(dict(Counter(verdicts)), summary["methods"][method]["accepted_judgments"])
        self.assertEqual(needed, set(document["reviews"]))
        source_issue = next(v for v in document["reviews"].values() if v["qa_id"] == 8716)
        self.assertEqual(source_issue["source_status"], "REVIEW")
        self.assertEqual(source_issue["transformation_status"], "PLAUSIBLE")
