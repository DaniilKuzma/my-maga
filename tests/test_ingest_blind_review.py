"""Agreement from a filled blind review form (PLAN.md, З25), checked on artificial fillings."""
import json
import re
import unittest

from scripts import ingest_blind_review as ingest
from scripts import prepare_blind_review as blind

WORD = {field: {code: word for word, code in options.items()} for field, (_, options) in blind.FORM.items()}
OPPOSITE = {"SAME": "CHANGED", "CHANGED": "SAME", "UNSURE": "SAME"}


def fill(template, answers):
    """answers: {item: {field: word}} -> the form with those words written after the colons."""
    blocks = re.split(r"^(### B\d{2}\s*)$", template, flags=re.M)
    out = [blocks[0]]
    for header, block in zip(blocks[1::2], blocks[2::2]):
        bid = header.split()[1]
        for field, word in answers.get(bid, {}).items():
            label = blind.FORM[field][0]
            block = re.sub(rf"^({label} \([^)]*\):)[ \t]*$", lambda m: f"{m.group(1)} {word}", block, count=1, flags=re.M)
        out += [header, block]
    return "".join(out)


class KappaTest(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(ingest.cohen_kappa(list("YYYNN"), list("YYNNN")), 0.32 / 0.52)
        self.assertEqual(ingest.cohen_kappa(list("ABCA"), list("ABCA")), 1.0)
        self.assertIsNone(ingest.cohen_kappa(list("AAA"), list("AAA")))
        self.assertIsNone(ingest.cohen_kappa([], []))


class IngestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.template = (blind.OUTPUT / "packet.md").read_text(encoding="utf8")
        cls.key = json.loads((blind.OUTPUT / "key.json").read_text(encoding="utf8"))["items"]

    def assistant_answers(self):
        return {bid: {f: WORD[f][v["assistant_review"][f]] for f in blind.FORM} for bid, v in self.key.items()}

    def test_the_saved_form_is_not_filled(self):
        result = ingest.compare(ingest.parse_form(self.template), self.key)
        self.assertEqual((result["items_in_form"], result["items_complete"]), (50, 0))

    def test_filling_with_the_assistant_answers_agrees_fully(self):
        result = ingest.compare(ingest.parse_form(fill(self.template, self.assistant_answers())), self.key)
        self.assertEqual(result["items_complete"], 50)
        for name, a in result["agreement"].items():
            self.assertEqual(a["percent_agreement"], 100.0, name)
            self.assertIn(a["cohen_kappa"], (1.0, None), name)
        self.assertEqual(result["disagreements"], [])
        for stratum in result["by_stratum"].values():
            self.assertEqual(stratum["human_plausible_share"], stratum["assistant_plausible_share"])

    def test_disagreements_are_counted(self):
        answers = self.assistant_answers()
        flipped = sorted(answers)[:10]
        for bid in flipped:
            answers[bid]["meaning"] = WORD["meaning"][OPPOSITE[self.key[bid]["assistant_review"]["meaning"]]]
        result = ingest.compare(ingest.parse_form(fill(self.template, answers)), self.key)
        meaning = result["agreement"]["meaning"]
        self.assertEqual(meaning["percent_agreement"], 80.0)
        human = [ingest.parse_form(fill(self.template, answers))[b]["meaning"] for b in sorted(self.key)]
        assistant = [self.key[b]["assistant_review"]["meaning"] for b in sorted(self.key)]
        self.assertEqual(meaning["cohen_kappa"], round(ingest.cohen_kappa(human, assistant), 3))
        self.assertLess(meaning["cohen_kappa"], 1.0)
        self.assertTrue({d["item"] for d in result["disagreements"]} <= set(flipped))

    def test_parser_is_tolerant_but_strict_about_unknown_words(self):
        bid = sorted(self.key)[0]
        form = ingest.parse_form(fill(self.template, {bid: {"source": "Ok", "meaning": "Изменен.", "answer": " не  уверен "}}))
        self.assertEqual({k: form[bid][k] for k in blind.FORM},
                         {"source": "OK", "meaning": "CHANGED", "answer": "UNSURE", "grammar": None})
        form = ingest.parse_form(fill(self.template, {bid: {"source": "ок", "meaning": "тот же", "answer": "верен",
                                                            "grammar": "норма"}}))
        result = ingest.compare(form, self.key)
        self.assertEqual((result["items_complete"], result["items_missing_answers"]), (1, 49))
        self.assertEqual(ingest.parse_form(fill(self.template, {bid: {"source": "ОК"}}))[bid]["source"], "OK")
        for wrong in ({"source": "может быть"}, {"grammar": "ok"}):  # "ok" belongs to the source field only
            with self.assertRaises(ValueError) as error:
                ingest.parse_form(fill(self.template, {bid: wrong}))
            self.assertIn(bid, str(error.exception))


if __name__ == "__main__":
    unittest.main()
