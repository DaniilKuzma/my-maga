"""Attachment guards --attachment-guards tree (PLAN_NIR2.md, Задача 8; research/method.md §15).

Diagnostic cases A1-A12 are hand-built dependency trees shaped as the reviewed defects of NIR-1 (sources in the
comments); the CLI tests check that mode none equals the frozen generator and that mode tree equals the guards
applied to a stored record.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from nir1.ext import attachment
from nir2 import suite
from scripts import audit_sberquad as audit
from scripts.check_qa_export import validate

ROOT = audit.ROOT


def sentence(*rows):
    """Tokens from (text, head, rel, pos, feats) rows joined by single spaces; ids 1..n, root head 0."""
    tokens, offset = [], 0
    for ident, (text, head, rel, pos, feats) in enumerate(rows, 1):
        tokens.append({"id": ident, "text": text, "head_id": head, "rel": rel, "start": offset,
                       "stop": offset + len(text), "pos": pos, "feats": feats})
        offset += len(text) + 1
    return tokens


def group(tokens, ids, head, parent):
    members = [t for t in tokens if t["id"] in ids]
    return {"token_ids": ids, "head_id": head, "parent_id": parent, "start": members[0]["start"],
            "end": members[-1]["stop"], "text": " ".join(t["text"] for t in members)}


def fired(tokens, ids, head, parent, destination):
    return attachment.attachment_check(tokens, group(tokens, ids, head, parent), destination,
                                       tuple(attachment.ALL_GUARDS))["hard_reasons"]


GEN = {"Case": "Gen"}


class DiagnosticCaseTest(unittest.TestCase):
    def test_a1_nominal_parent(self):
        # L017: «сообщение о … ранее неизвестного вида» — «ранее» depends on an attributive adjective
        s = sentence(("Появилось", 0, "root", "VERB", {}), ("сообщение", 1, "nsubj", "NOUN", {}),
                     ("о", 5, "case", "ADP", {}), ("ранее", 5 - 1, "advmod", "ADV", {}),
                     ("неизвестного", 6, "amod", "ADJ", GEN), ("вида", 2, "nmod", "NOUN", GEN))
        s[3]["head_id"] = 5
        s[2]["head_id"] = 6
        self.assertIn("nominal_parent", fired(s, [4], 4, 5, 0))

    def test_a2_coordination_split(self):
        # R130: the group starts with «и»: «… первый концерн в мире и прообраз конгломератов»
        s = sentence(("Считается", 0, "root", "VERB", {}), ("создал", 1, "ccomp", "VERB", {}),
                     ("концерн", 2, "obj", "NOUN", {}), ("и", 5, "cc", "CCONJ", {}),
                     ("прообраз", 2, "obj", "NOUN", {}))
        self.assertIn("coordination_split", fired(s, [4, 5], 5, 2, s[1]["start"]))
        # a conjunct of the group stays behind
        t = sentence(("Выиграли", 0, "root", "VERB", {}), ("кубок", 1, "obj", "NOUN", {}),
                     ("и", 4, "cc", "CCONJ", {}), ("медаль", 2, "conj", "NOUN", {}))
        self.assertIn("coordination_split", fired(t, [2], 2, 1, 0))

    def test_a3_relative_word_after_insertion(self):
        # L097: «различия, действию которой подвергаются куколки» -> «куколки действию которой подвергаются»
        s = sentence(("различия", 0, "root", "NOUN", {}), (",", 5, "punct", "PUNCT", {}),
                     ("действию", 5, "iobj", "NOUN", {}), ("которой", 3, "nmod", "PRON", {}),
                     ("подвергаются", 1, "acl:relcl", "VERB", {}), ("куколки", 5, "nsubj", "NOUN", {}))
        self.assertIn("relative_word_after_insertion", fired(s, [6], 6, 5, s[2]["start"]))
        self.assertNotIn("relative_word_after_insertion", fired(s, [6], 6, 5, s[4]["start"]))

    def test_a4_initial_conjunction(self):
        # R245: «Но в 1815 году Ампер сообщил» -> «Ампер но в 1815 году сообщил»
        s = sentence(("Но", 3, "cc", "CCONJ", {}), ("Ампер", 3, "nsubj", "PROPN", {}),
                     ("сообщил", 0, "root", "VERB", {}))
        self.assertIn("initial_conjunction", fired(s, [2], 2, 3, 0))
        t = sentence(("Ампер", 2, "nsubj", "PROPN", {}), ("сообщил", 0, "root", "VERB", {}))
        self.assertNotIn("initial_conjunction", fired(t, [1], 1, 2, 0))

    def test_a5_date_split(self):
        # R166: «с 3 января 1922 года» — «1922 года» stays behind
        s = sentence(("Организована", 0, "root", "VERB", {}), ("с", 3, "case", "ADP", {}),
                     ("3", 1, "obl", "ADJ", {}), ("января", 3, "nmod", "NOUN", GEN),
                     ("1922", 6, "amod", "ADJ", {}), ("года", 1, "obl", "NOUN", GEN))
        self.assertIn("date_split", fired(s, [2, 3, 4], 3, 1, 0))

    def test_a6_genitive_noun_before_group(self):
        # R068: «соединения планет в 1345 году» — the date of the conjunction, not of the accusation
        s = sentence(("Обвинялись", 0, "root", "VERB", {}), ("соединения", 1, "obl", "NOUN", GEN),
                     ("планет", 2, "nmod", "NOUN", GEN), ("в", 5, "case", "ADP", {}),
                     ("1345", 6, "amod", "ADJ", {}), ("году", 1, "obl", "NOUN", {"Case": "Loc"}))
        self.assertIn("genitive_noun_before_group", fired(s, [4, 5, 6], 6, 1, 0))
        # a time noun before the group is not a noun modifier to protect: «в начале века в 1812 году»
        s[2]["text"] = "века"
        self.assertNotIn("genitive_noun_before_group", fired(s, [4, 5, 6], 6, 1, 0))

    def test_a7_modifier_left_behind(self):
        # R189: «трудоёмкость регламентных работ снижается»
        s = sentence(("трудоёмкость", 4, "nsubj", "NOUN", {"Case": "Nom"}), ("регламентных", 3, "amod", "ADJ", GEN),
                     ("работ", 4, "obl", "NOUN", GEN), ("снижается", 0, "root", "VERB", {}))
        self.assertIn("modifier_left_behind", fired(s, [1], 1, 4, 0))
        # R197: «одну из 38 номинаций» with «из …» attached to the verb
        t = sentence(("получил", 0, "root", "VERB", {}), ("одну", 1, "obj", "NUM", {}),
                     ("из", 4, "case", "ADP", {}), ("номинаций", 1, "obl", "NOUN", GEN))
        self.assertIn("modifier_left_behind", fired(t, [2], 2, 1, 0))
        # R187: a PP of time is not a left-behind modifier: «Нидерланды с XVII века»
        u = sentence(("затронула", 0, "root", "VERB", {}), ("Нидерланды", 1, "obj", "PROPN", {}),
                     ("с", 5, "case", "ADP", {}), ("XVII", 5, "amod", "ADJ", {}), ("века", 1, "obl", "NOUN", GEN))
        self.assertNotIn("modifier_left_behind", fired(u, [2], 2, 1, 0))

    def test_a8_inside_fixed_expression(self):
        # L096: «в случае если таковая стала» -> «в таковая случае если стала»
        s = sentence(("в", 5, "mark", "ADP", {}), ("случае", 1, "fixed", "NOUN", {}), ("если", 1, "fixed", "SCONJ", {}),
                     ("таковая", 5, "nsubj", "PRON", {}), ("стала", 0, "root", "VERB", {}))
        self.assertIn("inside_fixed_expression", fired(s, [4], 4, 5, s[1]["start"]))
        self.assertNotIn("inside_fixed_expression", fired(s, [4], 4, 5, 0))

    def test_a9_plain_time_move_fires_nothing(self):
        # «В 1900 году Макс Планк установил …» -> «Макс Планк в 1900 году установил …» (demo.jsonl #0, ALLOW)
        s = sentence(("В", 3, "case", "ADP", {}), ("1900", 3, "amod", "ADJ", {}), ("году", 6, "obl", "NOUN", {}),
                     ("Макс", 6, "nsubj", "PROPN", {"Case": "Nom"}), ("Планк", 4, "flat:name", "PROPN", {}),
                     ("установил", 0, "root", "VERB", {}))
        self.assertEqual([c for c in fired(s, [1, 2, 3], 3, 6, s[5]["start"]) if c in attachment.GUARDS], [])

    def test_a10_evaluated_guards_are_not_in_mode_tree(self):
        self.assertEqual(set(attachment.EVALUATED), {"embedded_parent", "noun_before_group"})
        self.assertFalse(set(attachment.EVALUATED) & set(attachment.GUARDS))
        s = sentence(("Лодка", 0, "root", "NOUN", {}), ("уничтожает", 1, "acl:relcl", "VERB", {}),
                     ("корабли", 2, "obj", "NOUN", {}))
        check = attachment.attachment_check(s, group(s, [3], 3, 2), s[1]["start"])
        self.assertEqual(check["hard_reasons"], [])  # embedded_parent is off in mode tree
        self.assertIn("embedded_parent", fired(s, [3], 3, 2, s[1]["start"]))

    def test_a11_group_not_in_sentence_is_not_applicable(self):
        s = sentence(("Слово", 0, "root", "NOUN", {}))
        self.assertFalse(attachment.attachment_check(s, {"token_ids": [9], "head_id": 9, "parent_id": 1}, 0)["applicable"])

    def test_a12_codes_have_messages(self):
        from nir1.generator import MESSAGES
        for code in attachment.ALL_GUARDS:
            self.assertIn(code, attachment.CODES)
            self.assertEqual(MESSAGES[code], attachment.CODES[code])

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            attachment.AttachmentGenerator(attachment_guards="strict")


class CliTest(unittest.TestCase):
    FIVE = "time_group_move,argument_group_move,source_group_move,place_group_move,adverbial_clause_swap"

    def run_cli(self, script, source, output, *extra, check=True):
        return subprocess.run([sys.executable, str(ROOT / script), str(ROOT / source), "--output", str(output),
                               *extra], check=check, capture_output=True, text=True, encoding="utf-8")

    def test_none_equals_generate_qa_and_tree_equals_guards_on_the_stored_record(self):
        options = ["--candidates", "all", "--positions", "clause", "--families", self.FIVE]
        with tempfile.TemporaryDirectory() as name:
            base, none, tree = (Path(name) / d / "run.jsonl" for d in ("base", "none", "tree"))
            self.run_cli("scripts/generate_qa.py", "data/extended_demo.jsonl", base, *options)
            self.run_cli("scripts/generate_ext.py", "data/extended_demo.jsonl", none, *options,
                         "--attachment-guards", "none")
            for suffix in (".jsonl", ".allowed.jsonl", ".manifest.json", ".summary.json"):
                self.assertEqual(base.with_suffix(suffix).read_bytes(), none.with_suffix(suffix).read_bytes(), suffix)
            self.run_cli("scripts/generate_ext.py", "data/extended_demo.jsonl", tree, *options,
                         "--attachment-guards", "tree")
            manifest = json.loads(tree.with_suffix(".manifest.json").read_text(encoding="utf8"))
            self.assertEqual(manifest["attachment_guards"], "tree")
            self.assertIn("nir1/ext/attachment.py", manifest["code_sha256"])
            self.assertEqual(suite.suite_name(manifest), "S3")
            self.assertEqual(suite.suite_name(json.loads(base.with_suffix(".manifest.json").read_text(encoding="utf8"))),
                             "S2")
            for line in tree.with_suffix(".allowed.jsonl").read_text(encoding="utf8").splitlines():
                validate(json.loads(line))
            from nir1.generator import CachedParser
            parser = CachedParser()
            stored = [json.loads(l) for l in base.read_text(encoding="utf8").splitlines()]
            guarded = [json.loads(l) for l in tree.read_text(encoding="utf8").splitlines()]
            for before, after in zip(stored, guarded):
                if before.get("candidates"):
                    attachment.apply_attachment(before, parser.parse(before["source"]["context"]))
                self.assertEqual(before["decision"], after["decision"])
                self.assertEqual([c["decision"] for c in before.get("candidates") or []],
                                 [c["decision"] for c in after.get("candidates") or []])
            resumed = self.run_cli("scripts/generate_ext.py", "data/extended_demo.jsonl", tree, *options, "--resume",
                                   check=False)
            self.assertNotEqual(resumed.returncode, 0)  # resuming a tree run without the option is refused

    def test_options_are_not_combined(self):
        with tempfile.TemporaryDirectory() as name:
            done = self.run_cli("scripts/generate_ext.py", "data/generator_demo.jsonl", Path(name) / "run.jsonl",
                                "--locality", "boundary", "--attachment-guards", "tree", check=False)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("not combined", done.stderr)


class DevelopmentFilesTest(unittest.TestCase):
    def test_labelled_development_follows_the_selection_rule(self):
        document = json.loads((ROOT / "outputs/nir2/attachment/development.json").read_text(encoding="utf8"))
        self.assertEqual(document["code_sha256"], audit.digest((ROOT / "nir1/ext/attachment.py").read_bytes()))
        for code, entry in document["guards"].items():
            counts = entry["by_overall"]
            removes_more = counts.get("REJECT", 0) > counts.get("PLAUSIBLE", 0)
            self.assertEqual(entry["included"], removes_more, code)
            self.assertEqual(entry["included"], code in attachment.GUARDS)
        total = document["reviewed_allow"]["tests"]
        self.assertEqual(document["mode_tree_removes"]["tests"] + document["mode_tree_keeps"]["tests"], total)

    def test_dev_part(self):
        document = json.loads((ROOT / "outputs/nir2/attachment/dev.json").read_text(encoding="utf8"))
        self.assertTrue(document["s3_equals_guards_applied_to_s2"])
        self.assertEqual(document["code_sha256"], audit.digest((ROOT / "nir1/ext/attachment.py").read_bytes()))
        self.assertEqual(document["allow_S2"] - document["allow_S3"], document["removed_allow"])
        self.assertEqual(len(document["development_view"]["items"]), document["removed_allow"])
        self.assertTrue(all(i["independent"] is False and i["verdict"] for i in document["development_view"]["items"]))


if __name__ == "__main__":
    unittest.main()
