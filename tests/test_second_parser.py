import gc
import json
import unittest
from pathlib import Path

from nir1.second_parser import SecondParser, decode_conllu, tree_valid, compare_group, DEFAULT_MODEL
from scripts import audit_sberquad as audit


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.tokens = [{"id": "2_1", "text": "эх", "start": 8, "stop": 10},
                       {"id": "2_2", "text": "эх", "start": 12, "stop": 14}]
        self.conllu = "1\tэх\tэх\tINTJ\t_\t_\t0\troot\t_\t_\n2\tэх\tэх\tINTJ\t_\t_\t1\tdiscourse\t_\t_\n"

    def test_duplicate_forms_keep_distinct_source_offsets(self):
        result = decode_conllu(self.conllu, self.tokens)
        self.assertEqual([t["start"] for t in result], [8, 12])
        self.assertEqual(result[1]["head_id"], "2_1")

    def test_changed_forms_or_segmentation_are_not_silently_aligned(self):
        for invalid in [self.conllu.replace("1\tэх", "1\tах"), self.conllu.splitlines()[0],
                        self.conllu.replace("2\tэх", "2-3\tэх")]:
            with self.assertRaises(ValueError):
                decode_conllu(invalid, self.tokens)

    def test_cycles_and_multiple_roots_fail_closed(self):
        result = decode_conllu(self.conllu, self.tokens)
        result[1]["head_id"] = "2_2"
        self.assertFalse(tree_valid(result))
        result[1].update(head_id="UDPIPE_ROOT", rel="root")
        self.assertFalse(tree_valid(result))
        with self.assertRaises(ValueError):
            decode_conllu(self.conllu.replace("\t1\tdiscourse", "\t3\tdiscourse"), self.tokens)


@unittest.skipUnless(DEFAULT_MODEL.exists(), "Optional UDPipe model is not installed")
class ModelTests(unittest.TestCase):
    def test_repeated_diagnostic_parse_reproduces_every_saved_tree(self):
        parser = SecondParser()
        for line in (audit.ROOT / "outputs/second_parser/diagnostic.jsonl").read_text(encoding="utf8").splitlines():
            record = json.loads(line)
            self.assertEqual(parser.parse_tokens(record["source"]["context"], record["primary_tokens"]), record["secondary_tokens"])

    def test_model_owner_survives_and_unicode_offsets_are_exact(self):
        parser = SecondParser()
        gc.collect()
        text = "😀  Кот спит."
        tokens = [{"id": "1_1", "text": "Кот", "start": 3, "stop": 6},
                  {"id": "1_2", "text": "спит", "start": 7, "stop": 11},
                  {"id": "1_3", "text": ".", "start": 11, "stop": 12}]
        result = parser.parse_tokens(text, tokens)
        self.assertTrue(tree_valid(result))
        self.assertEqual([(t["start"], t["stop"]) for t in result], [(3, 6), (7, 11), (11, 12)])
        tokens[0]["start"] = 2
        with self.assertRaises(ValueError):
            parser.parse_tokens(text, tokens)


class DiagnosticEvidenceTests(unittest.TestCase):
    def test_saved_comparisons_and_judgments_are_consistent(self):
        directory = audit.ROOT / "outputs/second_parser"
        manifest = json.loads((directory / "diagnostic.manifest.json").read_text(encoding="utf8"))
        records = [json.loads(l) for l in (directory / "diagnostic.jsonl").read_text(encoding="utf8").splitlines()]
        reviews = json.loads((directory / "reviews.json").read_text(encoding="utf8"))
        self.assertEqual([r["source"]["id"] for r in records], manifest["ids_fixed_before_execution"])
        self.assertEqual(manifest["input_sha256"], audit.digest((directory / "diagnostic.input.jsonl").read_bytes()))
        self.assertTrue(manifest["development_only"])
        self.assertFalse(reviews["independent"])
        candidates = []
        for record in records:
            self.assertEqual(record["experiment_sha256"], audit.digest(audit.canonical(manifest)))
            self.assertEqual(record["record_sha256"], audit.digest(audit.canonical({k: v for k, v in record.items() if k != "record_sha256"})))
            for c in record["candidates"]:
                candidates.append(c)
                self.assertEqual(c["parser_comparison"], compare_group(c, record["primary_tokens"], record["secondary_tokens"]))
                judgment = reviews["reviews"][c["context_sha256"]]
                self.assertEqual(judgment["source_sha256"], record["source_sha256"])
        self.assertEqual(len(candidates), len(reviews["reviews"]))
        from collections import Counter
        for name, fields in [("ordinary", []), ("subtree", ["subtree_agrees"]),
                             ("subtree_and_attachment", ["subtree_agrees", "attachment_agrees"])]:
            kept = [c for c in candidates if c["decision"]["status"] == "ALLOW"
                    and all(c["parser_comparison"][field] for field in fields)]
            self.assertEqual(dict(Counter(reviews["reviews"][c["context_sha256"]]["status"] for c in kept)), reviews["accepted_judgments"][name])
