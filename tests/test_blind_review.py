"""Blind review packet (PLAN.md, З24): reproducible, stratified, hiding everything but the texts."""
import json
import unittest

from scripts import prepare_blind_review as blind
from scripts import review_selection as rs
from scripts.audit_sberquad import digest

LEAKS = ["ALLOW", "DEFER", "REJECT", "PLAUSIBLE", "M0", "M1", "M2", "sberquad", "xquad", "group_move", "family"]


class BlindPacketTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packet, cls.key, cls.markdown, cls.meta = blind.build()
        cls.saved = {n: (blind.OUTPUT / n).read_text(encoding="utf8") for n in ("packet.jsonl", "packet.md", "key.json")}

    def test_saved_files_are_the_reproducible_build(self):
        self.assertEqual(digest(self.saved["packet.md"]), digest(self.markdown))
        packet = "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in self.packet)
        self.assertEqual(digest(self.saved["packet.jsonl"]), digest(packet))
        self.assertEqual(json.loads(self.saved["key.json"]), {"meta": self.meta, "items": self.key})

    def test_strata_and_one_item_per_context(self):
        self.assertEqual(len(self.packet), 50)
        for corpus in blind.CORPORA:
            self.assertEqual(self.meta["strata"][corpus], blind.PLAN)
            clusters = [v["context_cluster"] for v in self.key.values() if v["corpus"] == corpus]
            self.assertEqual(len(clusters), 25)
            self.assertEqual(len(set(clusters)), 25)
        for v in self.key.values():
            if v["stratum"].startswith("allow"):
                self.assertIn("ALLOW", v["methods"].values())
            else:
                self.assertNotIn("ALLOW", v["methods"].values())

    def test_form_hides_methods_and_has_four_fields_per_item(self):
        body = self.markdown.split("---", 1)[1]
        for word in LEAKS:
            self.assertNotIn(word, body)
        for field, (label, options) in blind.FORM.items():
            self.assertEqual(self.markdown.count(f"{label} ({' / '.join(options)}): "), 50)
            self.assertEqual(set(options.values()), set(rs.FIELDS[field]))
        self.assertEqual({p["item"] for p in self.packet}, set(self.key))

    def test_key_carries_the_assistant_reviews(self):
        for bid, v in self.key.items():
            reviews = json.loads((blind.ROOT / "outputs/main_experiment" / v["corpus"] / "reviews.json").read_text(encoding="utf8"))
            review = reviews["reviews"][v["packet_item"]]
            for field in ("source", "meaning", "answer", "grammar", "overall_status"):
                self.assertEqual(v["assistant_review"][field], review[field], bid)


if __name__ == "__main__":
    unittest.main()
