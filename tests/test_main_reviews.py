"""Main-experiment selections and reviews (PLAN.md, З21-З22): registered, complete, rubric-consistent."""
import json
import unittest

from scripts import main_experiment as experiment
from scripts import review_selection as rs
from scripts.audit_sberquad import digest

ROOT = experiment.ROOT


class MainReviewsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        addenda = json.loads(experiment.MANIFEST.read_text(encoding="utf8"))["addenda"]
        cls.selections = {a["corpus"]: a for a in addenda if a.get("kind") == "selection"}
        cls.reviews = {a["corpus"]: a for a in addenda if a.get("kind") == "reviews"}

    def test_selections_are_the_registered_files(self):
        for corpus, entry in self.selections.items():
            base = ROOT / "outputs/main_experiment" / corpus
            self.assertEqual(digest((base / "packet.jsonl").read_bytes()), entry["packet_sha256"], corpus)
            self.assertEqual(digest((base / "selection.json").read_bytes()), entry["selection_sha256"], corpus)
            selection = json.loads((base / "selection.json").read_text(encoding="utf8"))
            self.assertEqual(selection["seed"], rs.SEED)
            self.assertEqual(len(selection["samples"]["main"]), min(rs.MAIN_SIZE, selection["sizes"]["union_allowed"]))

    def test_packets_hide_methods(self):
        for corpus in self.selections:
            packet = (ROOT / "outputs/main_experiment" / corpus / "packet.jsonl").read_text(encoding="utf8")
            for line in packet.splitlines():
                self.assertEqual(set(json.loads(line)), {"item", "context", "question", "answers", "new_context", "new_answers"})

    def test_reviews_cover_the_packet_and_follow_the_rubric(self):
        for corpus, entry in self.reviews.items():
            path = ROOT / entry["path"]
            self.assertEqual(digest(path.read_bytes()), entry["sha256"], corpus)
            document = json.loads(path.read_text(encoding="utf8"))
            self.assertIs(document["independent"], False)
            self.assertEqual(document["packet_sha256"], self.selections[corpus]["packet_sha256"])
            packet = (ROOT / "outputs/main_experiment" / corpus / "packet.jsonl").read_text(encoding="utf8").splitlines()
            self.assertEqual(sorted(document["reviews"]), sorted(json.loads(l)["item"] for l in packet))
            for item, review in document["reviews"].items():
                self.assertIs(review["independent"], False)
                self.assertEqual(rs.statuses(review), (review["transformation_status"], review["overall_status"]), item)
                self.assertTrue(set(review["error_types"]) <= set(rs.ERROR_TYPES), item)
                if review["transformation_status"] != "PLAUSIBLE":
                    self.assertTrue(review["error_types"], item)


class ReviewSummaryTest(unittest.TestCase):
    """З23: the join of reviews with methods is reproducible and the criteria follow protocol §9."""

    @classmethod
    def setUpClass(cls):
        cls.saved = experiment.REVIEW_SUMMARY.read_bytes()
        cls.summary = json.loads(cls.saved)

    def test_review_summary_is_reproducible(self):
        rebuilt = json.dumps(experiment.build_review_summary(), ensure_ascii=False, indent=1) + "\n"
        self.assertEqual(digest(rebuilt), digest(self.saved))

    def test_criteria_follow_the_protocol_rules(self):
        s = self.summary
        self.assertIs(s["independent"], False)
        self.assertEqual(s["criteria"]["К1"], "confirmed" if s["checker_violations"] == 0 else "refuted")
        for corpus, data in s["corpora"].items():
            d = data["differences"]
            self.assertEqual(s["criteria"]["К2 M0->M1"][corpus], experiment.noninferiority(d["gained M0->M1 - M0"]["ci95"]))
            self.assertEqual(s["criteria"]["К2 M1->M2"][corpus], experiment.noninferiority(d["gained M1->M2 - M1"]["ci95"]))
            # The union of all ALLOW is ALLOW(M2+L) on both corpora, so every main-sample item is allowed by M2+L.
            self.assertEqual(data["groups"]["M2+L"]["n"], data["main_sample"])
            self.assertEqual(data["groups"]["controls DEFER"]["n"] + data["groups"]["controls REJECT"]["n"], 50)
            for group in data["groups"].values():
                if group["n"]:
                    self.assertLessEqual(group["ci95"][0], group["plausible"])
                    self.assertGreaterEqual(group["ci95"][1], group["plausible"])
        for method, verdict in s["criteria"]["К6"].items():
            self.assertEqual(verdict, experiment.noninferiority(s["transfer"][method]["ci95"]))


if __name__ == "__main__":
    unittest.main()
