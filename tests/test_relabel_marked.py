"""scripts/relabel_marked.py — the variant «marked order is not a defect» (research/method.md §24.20)."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts import relabel, relabel_marked

ROOT = Path(__file__).resolve().parents[1]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")


class MarkedOkTest(unittest.TestCase):
    def test_marked_is_positive_only_inside(self):
        self.assertEqual(relabel.verdict(["SAME", "MARKED"]), relabel.BAD)
        with relabel_marked.marked_ok():
            self.assertEqual(relabel.verdict(["SAME", "MARKED"]), relabel.GOOD)
            self.assertEqual(relabel.verdict(["UNSURE", "MARKED"]), relabel.UNSURE)
            self.assertEqual(relabel.verdict(["CHANGED", "MARKED"]), relabel.BAD)
            self.assertEqual(relabel.verdict(["SAME", "BROKEN"]), relabel.BAD)
        self.assertEqual(relabel.verdict(["SAME", "MARKED"]), relabel.BAD)
        self.assertIn("MARKED", relabel.NEGATIVE)

    def test_fields_of_nir1_write_ok_for_marked(self):
        label = {"fields": {"grammar": "BROKEN", "grammar_r2": "MARKED"}}
        self.assertEqual(relabel_marked.fix_fields(label)["fields"]["grammar"], "OK")
        broken = {"fields": {"grammar": "BROKEN", "grammar_r2": "BROKEN"}}
        self.assertEqual(relabel_marked.fix_fields(broken)["fields"]["grammar"], "BROKEN")
        self.assertIsNone(relabel_marked.fix_fields(None))


class BuildTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        archive = next(iter(name for name, v in relabel.ARCHIVES.items() if v[2] == "ner"))
        write_jsonl(self.dir / "units.jsonl", [{"id": "s1", "type": "ner"}, {"id": "s2", "type": "ner"}])
        write_jsonl(self.dir / "items.jsonl", [{"item": f"{archive}/N1", "archive": archive, "steps": ["s1"], "source": None},
                                               {"item": f"{archive}/N2", "archive": archive, "steps": ["s2"], "source": None}])
        write_jsonl(self.dir / "a1_units.jsonl", [
            {"id": "s1", "type": "ner", "meaning": "SAME", "grammar": "MARKED", "note": "", "verdict": "bad"},
            {"id": "s2", "type": "ner", "meaning": "SAME", "grammar": "BROKEN", "note": "", "verdict": "bad"}])
        write_jsonl(self.dir / "yandex_units.jsonl", [
            {"id": "s1", "type": "ner", "meaning": "SAME", "grammar": "MARKED", "note": "", "verdict": "bad"},
            {"id": "s2", "type": "ner", "meaning": "SAME", "grammar": "MARKED", "note": "", "verdict": "bad"}])

    def test_the_variant_changes_only_marked_units(self):
        strict, units, cons, cons_units = relabel_marked.build(False, self.dir)
        self.assertEqual([r["verdict"] for r in strict], ["bad", "bad"])
        strict, units, cons, cons_units = relabel_marked.build(True, self.dir)
        self.assertEqual([r["label"] for r in strict], ["sound", "defective"])
        self.assertEqual([u["verdict"] for u in units], ["good", "bad"])
        self.assertEqual([u["verdict"] for u in cons_units], ["good", "unsure"])  # A1 bad, A3 good: no two agree
        self.assertTrue(all(r["independent"] is False for r in strict + cons))


@unittest.skipUnless((ROOT / "outputs/relabel/labels_strict.jsonl").exists(), "no relabelling files")
class ReproductionTest(unittest.TestCase):
    def test_without_the_variant_the_recorded_files(self):
        strict, units, cons, cons_units = relabel_marked.build(False)
        out = relabel.OUTPUT
        self.assertEqual(strict, relabel.read_jsonl(out / "labels_strict.jsonl"))
        self.assertEqual(units, relabel.read_jsonl(out / "a1_units.jsonl"))
        self.assertEqual(cons, relabel.read_jsonl(out / "labels_consensus.jsonl"))
        self.assertEqual(cons_units, relabel.read_jsonl(out / "consensus_units.jsonl"))

    def test_the_written_variant(self):
        if not (relabel.OUTPUT / "labels_marked_ok.jsonl").exists():
            self.skipTest("the variant is not built")
        strict, units, cons, cons_units = relabel_marked.build(True)
        self.assertEqual(strict, relabel.read_jsonl(relabel.OUTPUT / "labels_marked_ok.jsonl"))
        self.assertEqual(cons_units, relabel.read_jsonl(relabel.OUTPUT / "consensus_marked_ok_units.jsonl"))


if __name__ == "__main__":
    unittest.main()
