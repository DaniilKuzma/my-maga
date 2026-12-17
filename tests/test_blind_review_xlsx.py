"""The Excel form of the blind review for one person (scripts/blind_review_xlsx.py), checked on artificial fillings."""
import json
from pathlib import Path
import tempfile
import unittest
from xml.sax.saxutils import escape
import zipfile

from scripts import blind_review_xlsx as form
from scripts import prepare_blind_review as blind

WORD = {field: {code: word for word, code in options.items()} for field, (_, options) in blind.FORM.items()}


def saved_by_a_spreadsheet(source, target, answers):
    """The workbook as Excel saves it: the same sheets, strings in sharedStrings.xml, answers written in."""
    rows = form.read_rows(source)
    # the answer columns by position after the texts, not by header: a header repeated by mistake must not hide itself
    header = rows[0]
    first_input = 1 + len(form.TEXTS)
    for row in rows[1:]:
        row += [""] * (len(header) - len(row))
        for k, field in enumerate(form.FIELDS):
            row[first_input + k] = answers.get(row[0], {}).get(field, "")
    strings, xml_rows = [], []
    for i, row in enumerate(rows, 1):
        cells = []
        for j, value in enumerate(row):
            if value:
                strings.append(value)
                cells.append(f'<c r="{form.column(j)}{i}" t="s"><v>{len(strings) - 1}</v></c>')
        xml_rows.append(f'<row r="{i}">{"".join(cells)}</row>')
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(target, "w") as out:
        for name in original.namelist():
            data = original.read(name)
            if name == "xl/worksheets/sheet2.xml":
                data = (f'<worksheet xmlns="{form.MAIN}"><sheetData>{"".join(xml_rows)}</sheetData></worksheet>').encode("utf8")
            out.writestr(name, data)
        out.writestr("xl/sharedStrings.xml", f'<sst xmlns="{form.MAIN}">' + "".join(
            f"<si><t>{escape(s)}</t></si>" for s in strings) + "</sst>")


class FormTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = json.loads(form.KEY.read_text(encoding="utf8"))["items"]
        cls.items = form.read_packet()
        cls.dir = tempfile.TemporaryDirectory()
        cls.workbook = Path(cls.dir.name) / "form.xlsx"
        form.write_workbook(cls.workbook, cls.items)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_every_item_of_the_packet_once_with_its_texts(self):
        self.assertEqual([bid for bid, _ in self.items], sorted(self.key))
        rows = form.read_rows(self.workbook)
        self.assertEqual(tuple(rows[0]), form.HEADER)
        self.assertEqual(len(set(rows[0])), len(rows[0]), "headers must be unique")
        self.assertEqual([r[0] for r in rows[1:]], sorted(self.key))
        for row, (bid, fields) in zip(rows[1:], self.items):
            for j, label in enumerate(form.TEXTS, 1):
                self.assertEqual(row[j] if j < len(row) else "", fields.get(label, ""), (bid, label))

    def test_nothing_of_the_key_in_the_workbook(self):
        with zipfile.ZipFile(self.workbook) as archive:
            text = "".join(archive.read(n).decode("utf8") for n in archive.namelist())
        for item in self.key.values():
            for secret in [item["corpus"], item["stratum"], item["family"], item["key"], *item["methods"].values()]:
                if secret:
                    self.assertNotIn(secret, text)
        for code in ("PLAUSIBLE", "ALLOW", "DEFER", "REJECT"):
            self.assertNotIn(code, text)

    def test_drop_down_lists_are_the_words_of_the_form(self):
        with zipfile.ZipFile(self.workbook) as archive:
            sheet = archive.read("xl/worksheets/sheet2.xml").decode("utf8")
        for field in form.FIELDS:
            self.assertIn(f'"{",".join(blind.FORM[field][1])}"', sheet)

    def test_the_assistant_answers_agree_fully(self):
        answers = {bid: {f: WORD[f][item["assistant_review"][f]] for f in form.FIELDS} for bid, item in self.key.items()}
        filled = Path(self.dir.name) / "filled.xlsx"
        saved_by_a_spreadsheet(self.workbook, filled, answers)
        out = Path(self.dir.name) / "out"
        result = form.collect(filled, output=out)
        self.assertEqual(result["items_complete"], 50)
        self.assertEqual(result["agreement"]["overall_status"]["percent_agreement"], 100.0)
        self.assertEqual(result["disagreements"], [])
        self.assertTrue((out / "agreement.md").read_text(encoding="utf8").startswith("# Слепая проверка"))

    def test_a_language_model_annotator_is_not_independent(self):
        """research/method.md §23.6: the form of 17.12.2026 was filled by ChatGPT, not by a person."""
        answers = {bid: {f: WORD[f][item["assistant_review"][f]] for f in form.FIELDS} for bid, item in self.key.items()}
        filled = Path(self.dir.name) / "model.xlsx"
        saved_by_a_spreadsheet(self.workbook, filled, answers)
        out = Path(self.dir.name) / "model"
        result = form.collect(filled, output=out)
        self.assertIs(result["independent"], False)
        self.assertEqual(result["reviewer_kind"], "language_model")
        self.assertIn("ChatGPT", result["reviewer"])
        stored = json.loads((out / "agreement.json").read_text(encoding="utf8"))
        self.assertIs(stored["independent"], False)
        text = (out / "agreement.md").read_text(encoding="utf8")
        self.assertIn("ChatGPT", text)
        self.assertNotIn("человек", text)
        self.assertNotIn("author of the thesis", json.dumps(stored))

    def test_a_partly_filled_form_counts_only_complete_items(self):
        answers = {bid: {f: WORD[f][item["assistant_review"][f]] for f in form.FIELDS}
                   for bid, item in sorted(self.key.items())[:10]}
        answers["B11"] = {"source": "ок"}
        filled = Path(self.dir.name) / "partly.xlsx"
        saved_by_a_spreadsheet(self.workbook, filled, answers)
        result = form.collect(filled, output=Path(self.dir.name) / "partly")
        self.assertEqual((result["items_complete"], result["items_missing_answers"]), (10, 40))

    def test_an_unknown_word_names_its_item(self):
        filled = Path(self.dir.name) / "bad.xlsx"
        saved_by_a_spreadsheet(self.workbook, filled, {"B03": {"meaning": "почти"}})
        with self.assertRaisesRegex(ValueError, "B03"):
            form.collect(filled, output=Path(self.dir.name) / "bad")


if __name__ == "__main__":
    unittest.main()
