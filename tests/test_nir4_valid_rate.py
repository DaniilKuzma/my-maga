"""The error rate on the valid tests in the program (PLAN_VALIDITY.md, Задача 8; nir4/valid_rate.py; research/validity.md §19).

Задача 5 again: the function of the program gets the stored answers of one model on SberQuAD eval, the weights of the groups
and the labels of the experiment turned into the labels of the program by §19.2, and must give the numbers of
outputs/validity/models/result.json in the three readings — no model runs. The settings: without the field nothing changes,
the refusals. The packet of two samples: the groups, the probabilities, what the pages show, the order of the words in the
labels. The demonstration nir4/data/demo_validity_settings.json with its example labels, from the run to the passport.
"""
import contextlib
import io
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

import validity
from nir4 import jobs, pipeline, registry, report, reveals, review, settings, valid_rate
from nir4.web import create_app, review as web_review
from scripts import nir4 as cli
from scripts.audit_sberquad import canonical
from validity import estimate as e

ROOT = pipeline.ROOT
DEMO = ROOT / "nir4/data/demo_validity_settings.json"
LABELS = ROOT / "nir4/data/demo_validity_labels.jsonl"
SINGLE = {"schema": "nir4_settings", "name": "single", "model": "stub", "corpus": "demo", "device": "cpu", "kind": "single_step"}
SIZES = {"violations": [200, 200, 400], "others": [20, 20, 40]}
HX = {"HX-Request": "true"}


def label_of(fields):
    """The label of the program for the fields of the rubric R2 (research/validity.md §19.2)."""
    if fields["grammar"] == "BROKEN" or fields["meaning"] == "CHANGED" or fields["answer"] == "WRONG":
        return {"label": "defective_move", "word_order": None}
    if fields["source"] == "DEFECT":
        return {"label": "source_defect", "word_order": None}
    if "UNSURE" in fields.values() or fields["source"] == "QUESTIONABLE":
        return {"label": "ambiguous", "word_order": None}
    return {"label": "sound", "word_order": "marked" if fields["grammar"] == "MARKED" else "usual"}


class Task5Test(unittest.TestCase):
    CORPUS = "sberquad_val_eval"

    def test_the_numbers_of_task_5(self):
        """§19.6: five models, θ of all layers and of ALLOW, three readings: values to 1e-9, refusals the same, the bounds
        within 0.3 percentage points (other random resamples of the same method)."""
        from scripts import validity_models_plan as plan, validity_models_result as task5
        from validity import models as v
        key = json.loads((task5.REVIEW / "key.json").read_text(encoding="utf-8"))
        fields = v.fields_of_tests(key, task5.labels_of_a1())[self.CORPUS]
        labels, weights = {t: label_of(x) for t, x in fields.items()}, v.weights(key["corpora"][self.CORPUS])
        for reading in valid_rate.READINGS:  # the translation itself: the same valid tests in every reading
            self.assertEqual({t: valid_rate.valid(x, reading) for t, x in labels.items()}, v.valid(fields, reading))
        table = json.loads((plan.OUT / "result.json").read_text(encoding="utf-8"))["table"]
        pairs, compared, refused = plan.pairs_of(self.CORPUS), 0, 0
        for model in sorted({m for m, _ in pairs} - {plan.LLM}):
            mine = valid_rate.rates({k: x for k, x in pairs.items() if k[0] == model}, weights, labels)["sets"]
            for reading in valid_rate.READINGS:
                for s in e.SETS:
                    theirs = table[reading][self.CORPUS][model][s]
                    self.assertEqual((mine[s]["pairs"], mine[s]["violations"], mine[s]["labelled"]["violations"]),
                                     (theirs["pairs"], theirs["violations"], theirs["labelled_violations"]))
                    ours = mine[s]["theta"][reading]
                    with self.subTest(model=model, reading=reading, set=s):
                        if theirs["theta"] is None:
                            self.assertIsNone(ours["value"])
                            self.assertTrue(ours["refused"])
                            refused += 1
                            continue
                        self.assertAlmostEqual(ours["value"], theirs["theta"][0], delta=1e-9)
                        for a, b in zip(ours["ci95"], theirs["theta"][1:]):
                            self.assertAlmostEqual(a, b, delta=.003)
                        compared += 1
        self.assertEqual(compared + refused, 30)
        self.assertGreater(compared, 20)


class RatesTest(unittest.TestCase):
    def test_the_example_of_the_document(self):
        """research/validity.md §4: the ten tests, all labelled; the shares of §4, «мало данных» in place of every rate."""
        rows = [("ALLOW", 0, 1), ("ALLOW", 1, 1), ("ALLOW", 0, 1), ("ALLOW", 1, 0), ("DEFER", 0, 1), ("DEFER", 1, 0),
                ("REJECT", 1, 0), ("REJECT", 1, 0), ("REJECT", 0, 1)]
        pairs = {("m", str(n)): (f"c{n}", g, bool(v)) for n, (g, v, _) in enumerate(rows)}
        labels = {str(n): {"label": "sound" if good else "defective_move", "word_order": "usual" if good else None}
                  for n, (*_, good) in enumerate(rows)}
        numbers = valid_rate.rates(pairs, {t: 1 for t in labels}, labels, resamples=200)
        self.assertEqual({s: (x["pairs"], x["violations"], x["valid"]) for s, x in numbers["sets"].items()},
                         {"ALLOW": (4, 2, {"violations": 1, "others": 2}), "all": (9, 5, {"violations": 1, "others": 4})})
        self.assertTrue(all(x["value"] is None for part in numbers["sets"].values() for x in part["theta"].values()))
        counts = e.count(pairs, {p: 1 for p, x in pairs.items() if x[2]}, {p: 1 for p, x in pairs.items() if not x[2]},
                         {t: x["label"] == "sound" for t, x in labels.items()})
        shares = e.layer_shares(sum(b.sum(0) for b in counts.blocks))
        self.assertEqual([[round(float(x), 4) for x in shares[k]] for k in "ab"], [[.5, 0, 0], [.75, .5, .3333]])

    def test_the_readings(self):
        self.assertEqual([[valid_rate.valid({"label": label, "word_order": order}, r) for r in ("main", "second", "check")]
                          for label, order in (("sound", "usual"), ("sound", "marked"), ("ambiguous", None),
                                               ("defective_move", None), ("source_defect", None))],
                         [[True, True, True], [True, False, True], [False, False, True], [False] * 3, [False] * 3])
        self.assertEqual(settings.VALIDITY_LAYERS, validity.LAYERS)


class SettingsTest(unittest.TestCase):
    def test_without_the_field_nothing_changes(self):
        plain = settings.normalize(SINGLE)
        self.assertNotIn("validity", plain)
        self.assertEqual(settings.settings_sha256(settings.normalize({**SINGLE, "validity": None})), settings.settings_sha256(plain))
        stored = json.loads((ROOT / "nir4/data/demo_reference.json").read_text(encoding="utf-8"))
        demo = settings.load(ROOT / "nir4/data/demo_settings.json")
        self.assertEqual(settings.settings_sha256(demo), stored["settings_sha256"])

    def test_the_field(self):
        value = settings.normalize({**SINGLE, "validity": SIZES})
        self.assertEqual(value["validity"], SIZES)
        self.assertEqual(settings.normalize(value), value)
        self.assertIn("validity", settings.deviations(value))

    def test_refusals(self):
        ner = {"schema": "nir4_settings", "name": "x", "task": "ner", "model": "stub_ner", "corpus": "demo_ner", "device": "cpu"}
        for changed, part in (({**SINGLE, "kind": "chains", "validity": SIZES}, "single_step"), ({**ner, "validity": SIZES}, "ner"),
                              ({**SINGLE, "validity": 5}, "нужен объект"), ({**SINGLE, "validity": {**SIZES, "other": 1}}, "`validity.other`"),
                              ({**SINGLE, "validity": {"violations": [1, 1, 1]}}, "`validity.others`"),
                              ({**SINGLE, "validity": {**SIZES, "others": [0, 1, 1]}}, "`validity.others`"),
                              ({**SINGLE, "validity": {**SIZES, "others": [1, True, 1]}}, "`validity.others`"),
                              ({**SINGLE, "validity": SIZES, "review": {"cap_per_group": 5}}, "`review.cap_per_group`")):
            with self.subTest(part=part), self.assertRaisesRegex(settings.SettingsError, re.escape(part)):
                settings.normalize(changed)

    def test_the_form_keeps_the_field(self):
        """A settings file with the field comes back from the form of «Прогоны» as it is; empty fields leave it out."""
        from nir4.web import runs

        class Form(dict):
            def getlist(self, name):
                return self.get(name, [])

        for value in ({**SINGLE, "validity": SIZES}, SINGLE):
            groups = runs.layout(value)
            form = Form({f["path"]: f["value"] for group in groups.values() for item in group for f in item["fields"]})
            self.assertEqual(settings.normalize(runs.parse(form)), settings.normalize(value))


class RunTest(unittest.TestCase):
    """The demonstration of the new estimate on the stub: the settings and the example labels of nir4/data."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.settings = {**settings.load(DEMO), "min_free_disk_gb": 0}
        pipeline.run_stages(cls.settings, root=cls.root)
        cls.run_ = pipeline.Run(cls.settings, cls.root)
        cls.packet = cls.run_.stage("packet").dir
        cls.queue = jobs.Queue(root=cls.root, gpu_probe=lambda: None, disk_probe=lambda path: 50.0)
        cls.client = TestClient(create_app(cls.queue, run_scheduler=False), base_url="http://127.0.0.1")

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.temp.cleanup()

    def setUp(self):
        for path in self.packet.glob("labels*.jsonl"):
            if path.name != "labels.template.jsonl":
                path.unlink()
        (self.packet / "key_opened.json").unlink(missing_ok=True)
        self.client.cookies.clear()
        self.key = json.loads((self.packet / "key.json").read_text(encoding="utf-8"))
        self.id = web_review.packet_id(self.run_, self.key["packet_sha256"])
        self.item = {(i["sample"], i["layer"]): i["review_item"] for i in self.key["items"] if i["selected"]}

    def read(self):
        pipeline.run_stages(self.settings, root=self.root)
        return json.loads((self.run_.dir / "report.json").read_text(encoding="utf-8")), \
            (self.run_.dir / "report.md").read_text(encoding="utf-8")

    def command(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main([*arguments, "--root", str(self.root)])
        return code, out.getvalue(), err.getvalue()

    def test_the_packet(self):
        """Every cell — the first tests of its group in the hash order, with the probability; the tests with a correct source."""
        predictions = {r["test_id"]: r for r in pipeline.records_of(self.run_.stage("test").dir / "run/predictions.jsonl")}
        expected = {t for t, r in predictions.items() if r["source_correct"]}
        self.assertEqual({i["state_id"] for i in self.key["items"]}, expected)
        self.assertEqual(self.key["validity"], self.settings["validity"])
        for item in self.key["items"]:
            record = predictions[item["state_id"]]
            self.assertEqual((item["sample"], item["layer"]), ("violations" if record["violation"] else "others", record["status"]))
        for sample, sizes in self.settings["validity"].items():
            for layer, n in zip(validity.LAYERS, sizes):
                group, name = [i for i in self.key["items"] if (i["sample"], i["layer"]) == (sample, layer)], f"{sample}/{layer}"
                order = sorted(group, key=lambda i: review.digest(self.settings["review"]["order_seed"] + "\n" + i["state_id"]))
                self.assertEqual({i["state_id"] for i in group if i["selected"]}, {i["state_id"] for i in order[:n]})
                self.assertEqual((self.key["groups"][name]["items"], self.key["groups"][name]["selected"]), (len(group), min(n, len(group))))
        self.assertTrue(any(v["inclusion_probability"] < 1 for v in self.key["groups"].values()))

    def test_the_pages_are_blind(self):
        """No layer, outcome, sample or model on the pages of the packet, nor the items opened on «Результаты» until the key is."""
        shown = {tuple(sorted(json.loads(line))) for line in (self.packet / "packet.jsonl").read_text(encoding="utf-8").splitlines()}
        self.assertEqual(len(shown), 1)
        opened = self.item["violations", "REJECT"]
        state = next(i["state_id"] for i in self.key["items"] if i["review_item"] == opened)
        reveals.record(self.run_.dir, state, 0, "chain")
        self.addCleanup((self.run_.dir / reveals.JOURNAL).unlink)
        pages = [self.client.get("/review/item", params={"packet": self.id, "item": item}).text for item in self.item.values()]
        main = self.client.get("/review/packet", params={"packet": self.id}).text
        for page in pages:
            for hidden in ("ALLOW", "DEFER", "REJECT", "stub", "demo-validity", "violations", "others", "нарушени", "раскрывались"):
                self.assertNotIn(hidden, page)
            for value, name, digit, meaning in web_review.RUBRIC_TWO:
                self.assertIn(f'value="{value}" data-key="{digit}"', page)
                self.assertIn(f"<strong>{name}</strong> — {meaning}", page)
            self.assertNotIn('name="move"', page)
        self.assertIn("Раскрыты до записи своей метки: 1", main)
        self.assertNotIn(f"({opened}", main)

    def test_the_word_order_is_a_choice(self):
        item = self.item["others", "ALLOW"]
        with self.assertRaisesRegex(review.ReviewError, "порядок слов"):
            review.write_label(self.packet, item, "sound", None, "", "анна")
        with self.assertRaisesRegex(review.ReviewError, "только у метки sound"):
            review.write_label(self.packet, item, "ambiguous", None, "", "анна", "usual")
        for value, record in (("sound:usual", ("sound", None, "usual")), ("sound:marked", ("sound", None, "marked")),
                              ("defective_move", ("defective_move", 1, None)), ("source_defect", ("source_defect", None, None)),
                              ("ambiguous", ("ambiguous", None, None))):
            answer = self.client.post("/review/label", data={"packet": self.id, "item": item, "label": value, "reviewer": "assistant"}, headers=HX)
            self.assertIn("метка записана", answer.text)
            label = review.read_labels(self.packet)[0][item]
            self.assertEqual((label["label"], label["move"], label["word_order"], label["independent"]), (*record, False))
            page = self.client.get("/review/item", params={"packet": self.id, "item": item}).text
            self.assertRegex(page, f'value="{value}"[^>]* checked')
        refused = self.client.post("/review/label", data={"packet": self.id, "item": item, "label": "sound", "reviewer": "assistant"}, headers=HX)
        self.assertIn("нужен порядок слов", refused.text)
        path = self.packet / review.MAIN
        broken = {**label, "label": "sound"}
        broken.pop("word_order")
        path.write_text(canonical(broken) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(review.ReviewError, "порядок слов"):
            review.read_labels(self.packet)

    def test_from_the_labels_to_the_passport(self):
        document, text = self.read()
        self.assertEqual(document["validity"]["status"], "labels_incomplete")
        self.assertIn("Пока не посчитана: меток записано 0", text)
        self.assertEqual(self.command("passport", str(self.run_.dir))[0], 1)
        shutil.copy(LABELS, self.packet / review.MAIN)  # refused if the packet is not the one of the example
        self.assertEqual(self.read()[0]["validity"]["status"], "key_not_opened")
        self.assertEqual(self.command("passport", str(self.run_.dir))[0], 1)
        review.open_key(self.packet)
        document, text = self.read()
        numbers = document["validity"]
        self.assertEqual((numbers["status"], numbers["example"]), ("complete", True))
        self.assertEqual(numbers["annotators"], [{"independent": False, "labels": self.key["new_labels"], "reviewer": review.EXAMPLE}])
        for s, layer in (("all", "B"), ("ALLOW", "ALLOW")):  # the counts of the usual rate next to it
            usual = document["single_step"]["layers"][layer]
            self.assertEqual((numbers["sets"][s]["pairs"], numbers["sets"][s]["violations"]), (usual["source_correct"], usual["violations"]))
        theta = numbers["sets"]["all"]["theta"]["main"]
        self.assertTrue(theta["ci95"][0] < theta["value"] < theta["ci95"][1])
        self.assertAlmostEqual(theta["value"], self.by_hand(), places=5)
        self.assertIsNone(numbers["sets"]["ALLOW"]["theta"]["main"]["value"])
        for part in ("## Доля ошибок на пригодных тестах", report.EXAMPLE_NOTE, "labels-example (пример, не разметка)", "мало данных",
                     f"**{report.rate(theta)}**", "непривычный порядок слов — брак", "### Паспорт генератора"):
            self.assertIn(part, text)
        self.assertEqual(report.render_file(self.run_), text)
        page = self.client.get("/results/run", params={"run": "runs/demo-validity"}).text
        for part in ("Доля ошибок на пригодных тестах", f"<strong>{report.rate(theta)}</strong>", "labels-example", report.EXAMPLE_NOTE, "мало данных", "Паспорт генератора"):
            self.assertIn(part, page)
        code, out, _ = self.command("passport", str(self.run_.dir))
        self.assertEqual(code, 0)
        section = text.split("## Доля ошибок на пригодных тестах")[1].split("\n## ")[0].strip()
        self.assertIn(section, out)
        opened = self.client.get("/review/packet", params={"packet": self.id}).text
        self.assertIn("исправна, порядок слов непривычный", opened)
        self.assertEqual(self.command("verify", str(self.run_.dir))[0], 0)
        self.assertEqual(document["review"]["all"]["observations"], numbers["sets"]["all"]["labelled"]["violations"])

    def by_hand(self):
        """θ of all layers without validity/: Σ V·a / Σ (V·a + the other tests · c) from the key and the labels."""
        good = {x["item"]: x["label"] == "sound" for x in map(json.loads, LABELS.read_text(encoding="utf-8").splitlines())}
        size = {"violations": 0., "others": 0.}
        for name, group in self.key["groups"].items():
            mine = [good[i["review_item"]] for i in self.key["items"] if i["group"] == name and i["selected"]]
            size[name.split("/")[0]] += group["items"] * sum(mine) / len(mine)
        return size["violations"] / sum(size.values())

    def test_a_former_packet_has_no_word_order(self):
        with tempfile.TemporaryDirectory() as temp:
            s = settings.normalize({**SINGLE, "min_free_disk_gb": 0})
            pipeline.run_stages(s, root=temp)
            run = pipeline.Run(s, temp)
            directory = run.stage("packet").dir
            line = json.loads((directory / "packet.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertNotIn("rubric", line)
            written = review.write_label(directory, line["item"], "sound", None, "", "assistant")["label"]
            self.assertNotIn("word_order", written)
            with self.assertRaises(review.ReviewError):
                review.write_label(directory, line["item"], "sound", None, "", "assistant", "usual")
            self.assertNotIn("validity", json.loads((run.dir / "report.json").read_text(encoding="utf-8")))
            self.assertNotIn("пригодных тестах", (run.dir / "report.md").read_text(encoding="utf-8"))
            with self.assertRaisesRegex(pipeline.PipelineError, "нет поля"):
                cli.passport(run)


if __name__ == "__main__":
    unittest.main()
