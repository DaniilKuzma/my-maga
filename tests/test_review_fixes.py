"""Fixes of the independent review (REVIEW.md; PLAN_REVIEW_FIXES.md; scripts/review_fixes.py)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from scripts import review_fixes
from scripts.audit_sberquad import digest

ROOT = review_fixes.ROOT
NIR4, NIR2, EXTENSION, NIR3 = review_fixes.MANIFESTS


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class ReviseTest(unittest.TestCase):
    """Задача 1: a revision goes into every manifest that freezes the path; the core of NIR-1 is refused."""

    def test_the_manifests_that_freeze_a_path(self):
        self.assertEqual(review_fixes.freezing("nir2/runner.py"), [NIR4, NIR2, EXTENSION, NIR3])
        self.assertEqual(review_fixes.freezing("scripts/nir2_eval.py"), [NIR4, NIR2, EXTENSION, NIR3])
        self.assertEqual(review_fixes.freezing("scripts/nir3_eval.py"), [NIR4, NIR3])
        self.assertEqual(review_fixes.freezing("nir4/jobs.py"), [NIR4])
        self.assertEqual(review_fixes.freezing("scripts/review_fixes.py"), [NIR4])  # a new file of semester 4
        self.assertEqual(review_fixes.freezing("tests/test_nir3_chain.py"), [])
        self.assertEqual(review_fixes.freezing("nir4/data/demo_reference.json"), [NIR4])  # code for the snapshot

    def test_refused(self):
        for path in ("nir1/generator.py", "nir1/ext/attachment.py", "scripts/audit_sberquad.py",
                     "scripts/check_qa_export.py", "scripts/generate_qa.py", "scripts/review_selection.py"):
            with self.assertRaisesRegex(SystemExit, "core of NIR-1"):
                review_fixes.revise(path, "тест", "тест")
        with self.assertRaisesRegex(SystemExit, "frozen by no manifest"):
            review_fixes.revise("tests/test_nir3_chain.py", "тест", "тест")
        with self.assertRaisesRegex(SystemExit, "no such file"):
            review_fixes.revise("nir3/missing.py", "тест", "тест")

    def test_written_entries(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for path in [*review_fixes.MANIFESTS, review_fixes.NIR1_MANIFEST]:
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_bytes((ROOT / path).read_bytes())
            result = review_fixes.revise("scripts/nir3_eval.py", "тест", "причина", root=root)
            current = digest((ROOT / "scripts/nir3_eval.py").read_bytes())
            self.assertEqual(result["revised_sha256"], current)
            for manifest in review_fixes.MANIFESTS:
                document, before = load(root / manifest), load(ROOT / manifest)
                if manifest in (NIR4, NIR3):
                    entry = document["addenda"][-1]
                    self.assertEqual(len(document["addenda"]), len(before["addenda"]) + 1)
                    self.assertEqual({k: entry[k] for k in ("kind", "task", "path", "frozen_sha256", "revised_sha256",
                                                            "reason")},
                                     {"kind": "code_revision", "task": "тест", "path": "scripts/nir3_eval.py",
                                      "frozen_sha256": before["frozen"]["code_sha256"].get("scripts/nir3_eval.py"),
                                      "revised_sha256": current, "reason": "причина"})
                else:
                    self.assertEqual(document, before)


class ReferenceTest(unittest.TestCase):
    """Задача 2 (decision of the user 08.10.2026): the reference of the demonstration is made again after a change of
    the code of the stages; its outputs must stay the same."""

    def test_the_path_of_the_reference(self):
        from scripts import nir4_install_check
        self.assertEqual(review_fixes.REFERENCE, nir4_install_check.REFERENCE.as_posix())

    def test_compare_references(self):
        old = load(ROOT / review_fixes.REFERENCE)
        self.assertEqual(review_fixes.compare_references(old, old), ({}, {}))
        new = json.loads(json.dumps(old))
        path = sorted(new["stages"]["search"]["code"])[0]
        new["stages"]["search"]["code"][path] = "0" * 64
        output = sorted(new["stages"]["read"]["outputs"])[0]
        new["stages"]["read"]["outputs"][output] = "1" * 64
        self.assertEqual(review_fixes.compare_references(old, new), ({"search": [path]}, {"read": [output]}))
        del new["stages"]["packet"]
        self.assertIn("packet", review_fixes.compare_references(old, new)[1])


if __name__ == "__main__":
    unittest.main()
