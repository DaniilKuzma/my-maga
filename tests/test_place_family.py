"""Family place_group_move (PLAN.md, З10)."""
import json
import unittest

from nir1.families import geographic, place_group
from nir1.generator import Generator
from scripts import audit_sberquad as audit
from scripts.check_qa_export import validate


def diagnostic_cases():
    document = json.loads((audit.ROOT / "data/diagnostic_cases.json").read_text(encoding="utf8"))
    return [c for c in document["cases"] if c["family"] == "place_group_move"]


def export(record, candidate):
    return {"schema": "qa_handoff", "id": "t", "input_index": 0, "source": record["source"],
            "source_sha256": record["source_sha256"], "context": candidate["context"],
            "question": record["source"]["question"], "answers": candidate["answers"],
            "mapped_answers": candidate["mapped_answers"], "character_map": candidate["character_map"],
            "capitalization_changes": candidate["capitalization_changes"],
            "status": "AUTOMATIC_ALLOW_NOT_SEMANTICALLY_VERIFIED"}


def as_source(context, question, answer):
    return {"context": context, "question": question, "answers": {"text": [answer], "answer_start": [context.index(answer)]}}


class PlaceDiagnosticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generator = Generator(families=("place_group_move",))

    def test_cases_match_recorded_expectations_and_certificates_pass(self):
        cases = diagnostic_cases()
        self.assertEqual([c["id"] for c in cases], [f"D{i}" for i in range(25, 34)])
        for case in cases:
            first = case["states"][0]
            record = self.generator.generate({"context": first["text"], "question": case["question"],
                                              "answers": {"text": [first["answer"]["text"]], "answer_start": [first["answer"]["start"]]}})
            expected = case["generator_expectation"]
            if expected["status"] == "NO_CANDIDATE":
                self.assertEqual(record["decision"]["status"], "NO_CANDIDATE", case["id"])
                continue
            candidate = record["candidates"][0]
            self.assertEqual([candidate["decision"]["status"], candidate["decision"]["reason_codes"]],
                             [expected["status"], expected["reason_codes"]], case["id"])
            if len(case["states"]) > 1:
                target = case["states"][1]
                self.assertEqual(candidate["context"], target["text"])
                self.assertEqual(candidate["answers"], {"text": [target["answer"]["text"]], "answer_start": [target["answer"]["start"]]})
            if candidate["answers"] is not None:
                self.assertEqual(validate(export(record, candidate)), 1)

    def test_revised_expectation_is_marked(self):
        revised = [c["id"] for c in diagnostic_cases() if c.get("expectation_revised")]
        self.assertEqual(revised, ["D33"])

    def test_real_apposition_left_behind_is_deferred(self):
        source = next(json.loads(line)["source"] for line in
                      (audit.ROOT / "data/sberquad_validation.jsonl").read_text(encoding="utf8").splitlines()
                      if json.loads(line)["source"]["id"] == 9475)
        candidate = self.generator.generate(source)["candidates"][0]
        self.assertEqual(candidate["group"]["text"], "в Южной Швеции")
        self.assertEqual(candidate["decision"]["status"], "DEFER")
        self.assertIn("place_apposition_left_behind", candidate["decision"]["reason_codes"])

    def test_temporal_group_is_not_a_place(self):
        parsed = self.generator.parser.parse("Карл Линней родился в 1707 году в Южной Швеции.")
        tokens = parsed["tokens"]
        year = next(t for t in tokens if t["text"] == "году")
        sweden = next(t for t in tokens if t["text"] == "Швеции")
        self.assertFalse(place_group(audit.subtree(tokens, year["id"]), year, tokens))
        self.assertTrue(place_group(audit.subtree(tokens, sweden["id"]), sweden, tokens))

    def test_lowercase_geographic_readings_and_animate_heads_are_not_places(self):
        # Found on ranks 1-500 before the З16 freeze: «в мае» read as the river Мая, «сланцев» as the town Сланцы.
        self.assertFalse(geographic({"text": "мае"}))
        self.assertFalse(geographic({"text": "сланцев"}))
        self.assertTrue(geographic({"text": "Москве"}))
        tokens = self.generator.parser.parse("В мае же 1936 года в Москве он выступил.")["tokens"]
        may = next(t for t in tokens if t["text"] == "мае")
        moscow = next(t for t in tokens if t["text"] == "Москве")
        self.assertFalse(place_group(audit.subtree(tokens, may["id"]), may, tokens))
        group = audit.subtree(tokens, moscow["id"])
        self.assertTrue(place_group(group, moscow, tokens))
        animate = dict(moscow, feats=dict(moscow["feats"], Animacy="Anim"))
        self.assertFalse(place_group(group, animate, tokens))
        record = self.generator.generate(as_source("В мае же 1936 года в Москве он выступил.", "Кто выступил?", "он"))
        self.assertEqual({c["group"]["text"] for c in record["candidates"]}, {"в Москве"})


class PlaceIntegrationTest(unittest.TestCase):
    def test_default_generator_ignores_place_family(self):
        source = as_source("Карл Линней родился в 1707 году в Южной Швеции.", "Когда родился Линней?", "в 1707 году")
        record = Generator().generate(source)
        self.assertNotIn("place_group_move", record["opportunities"])
        self.assertTrue(all(c["family"] != "place_group_move" for c in record["candidates"]))

    def test_extra_positions_keep_the_motion_risk(self):
        source = as_source("Под Москвой в 1941 году шли тяжёлые бои.", "Какие шли бои?", "тяжёлые бои")
        record = Generator(families=("place_group_move",), positions="clause").generate(source)
        places = [c for c in record["candidates"] if c["family"] == "place_group_move"]
        self.assertGreater(len(places), 1)
        for candidate in places:
            self.assertIn("motion_verb_argument", candidate["decision"]["reason_codes"])
            if candidate["answers"] is not None:
                self.assertEqual(validate(export(record, candidate)), 1)


if __name__ == "__main__":
    unittest.main()
