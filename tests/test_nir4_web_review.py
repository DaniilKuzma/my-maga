"""The page «Разбор» (PLAN_NIR4.md, Задача 18; nir4/web/review.py, nir4/review.py; research/NIR4.md §22).

Runs of the stub on the demonstration corpus (no GPU): chains and single steps. A packet is found by its hash; an item
shows the question, the texts with the answers and the moved groups highlighted and the steps — none of the hidden
fields (model, strategy, mode, profile, corpus, decisions of the generator, run); labels are written in the format of
NIR-3 with reviewer and independent (the assistant false, a person true), labels.jsonl belongs to the first reviewer
and another reviewer gets their own file; the agreement of two reviewers (share and Cohen's kappa) is counted
mechanically; the key opens only after every label, then labels no longer change and the reading is computed again;
the openings of texts on the page «Результаты» before a label was written are reported by the page and by the stage
read. No GPU and no network.
"""
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient
from markupsafe import escape

from nir4 import jobs, pipeline, registry, report, reveals, review, settings
from nir4.web import create_app, results, review as web_review
from tests import needs

BASE = "http://127.0.0.1"
HX = {"HX-Request": "true"}
CHAINS = {"schema": "nir4_settings", "name": "demo-review", "model": "stub", "corpus": "demo", "device": "cpu"}
SINGLE = {**CHAINS, "name": "demo-review-single", "kind": "single_step"}
HIDDEN = ("stub", "demo-review", "<code>demo</code>", "sberquad", "S1", "P-strict", "R1", "ALLOW", "DEFER", "REJECT",
          "time_group_move", "argument_group_move", "place_group_move", "source_group_move", "adverbial_clause_swap")


class FakeProcess:
    pid = 4_200_000

    def poll(self):
        return None


@needs.udpipe
class ReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.runs = {}
        for value in (CHAINS, SINGLE):
            normalized = settings.normalize(value)
            pipeline.run_stages(normalized, root=cls.root)
            cls.runs[value["name"]] = pipeline.Run(normalized, cls.root)
        cls.queue = jobs.Queue(root=cls.root, gpu_probe=lambda: None, disk_probe=lambda path: 50.0,
                               launcher=lambda *a: FakeProcess(), killer=lambda pid, created: None)
        cls.client = TestClient(create_app(cls.queue, run_scheduler=False), base_url=BASE)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.temp.cleanup()

    def setUp(self):
        for run in self.runs.values():  # every test starts from an unlabelled packet with a closed key
            directory = run.stage("packet").dir
            for path in directory.glob("labels*.jsonl"):
                if path.name != "labels.template.jsonl":
                    path.unlink()
            (directory / "key_opened.json").unlink(missing_ok=True)
            (run.dir / reveals.JOURNAL).unlink(missing_ok=True)
        self.client.cookies.clear()

    # ---- helpers -----------------------------------------------------------------------------------------

    def packet(self, name="demo-review"):
        run = self.runs[name]
        key = json.loads((run.stage("packet").dir / "key.json").read_text(encoding="utf-8"))
        items = pipeline.records_of(run.stage("packet").dir / "packet.jsonl")
        return run, web_review.packet_id(run, key["packet_sha256"]), key, items

    def label(self, packet, item, label, reviewer="assistant", move=None, note=""):
        data = {"packet": packet, "item": item, "label": label or "", "move": "" if move is None else str(move),
                "note": note, "reviewer": reviewer}
        return self.client.post("/review/label", data=data, headers=HX)

    def label_all(self, packet, items, reviewer="assistant", choose=None):
        for n, item in enumerate(items):
            label, move = (choose or (lambda n, item: ("sound", None)))(n, item)
            response = self.label(packet, item["item"], label, reviewer, move)
            self.assertEqual(response.status_code, 200)
            self.assertIn("HX-Redirect", response.headers, response.text)

    # ---- pages -------------------------------------------------------------------------------------------

    def test_a_move_that_is_not_a_number(self):
        """PLAN_REVIEW_FIXES.md, Задача 11: «²» or 5000 digits as the number of a move — the message of write_label,
        not an error 500; nothing is written."""
        _, packet, _, items = self.packet()
        labels = self.runs["demo-review"].stage("packet").dir / "labels.jsonl"
        before = labels.read_bytes() if labels.exists() else None
        for move in ("²", "9" * 5000, "٣", "-1"):
            response = self.label(packet, items[0]["item"], "defective_move", move=move)
            self.assertEqual(response.status_code, 200, move[:12])
            self.assertNotIn("HX-Redirect", response.headers)
        self.assertEqual(labels.read_bytes() if labels.exists() else None, before)

    def test_packets_are_listed_by_their_hash(self):
        _, packet, key, items = self.packet()
        found = web_review.packets(self.root, results.discover(self.root))
        self.assertEqual(len(found), 2)  # one id per run, even for equal packets
        self.assertEqual(found[packet][0], "runs/demo-review")
        listing = self.client.get("/review").text
        self.assertIn(f'href="/review/packet?packet={packet}"', listing)
        self.assertIn('<a href="/review" class="current">Разбор</a>', listing)
        page = self.client.get("/review/packet", params={"packet": packet}).text
        self.assertIn(f"0 из {len(items)}", page)
        self.assertIn("Открыть ключ", page)
        self.assertIn("disabled", page)  # not before every label
        for path, params in (("/review/packet", {"packet": "0" * 16}), ("/review/packet", {"packet": "../x"}),
                             ("/review/item", {"packet": packet, "item": "N9999"}),
                             ("/review/item", {"packet": packet, "item": "x"})):
            self.assertEqual(self.client.get(path, params=params).status_code, 404, (path, params))

    def test_an_item_shows_nothing_hidden(self):
        for name in ("demo-review", "demo-review-single"):
            run, packet, key, items = self.packet(name)
            states = [i["state_id"] for i in key["items"]]
            for item in items:
                page = self.client.get("/review/item", params={"packet": packet, "item": item["item"]}).text
                self.assertIn(item["question"], page)
                self.assertIn('<mark class="answer">', page)
                if item["moved_after"]:
                    self.assertIn('<mark class="moved">', page)
                for step in item["steps"]:
                    self.assertIn(str(escape(step["after"]))[:40], page)
                body = page.split("<main>", 1)[1]
                for word in HIDDEN:
                    self.assertNotIn(word, body, (name, item["item"], word))
                for state in states:
                    self.assertNotIn(state[:12], body)
                self.assertIn('accesskey="1"', page)
                self.assertIn('accesskey="s"', page)
                self.assertIn('data-key="1"', page)  # the shortcuts of nir4/web/static/review-keys.js
                self.assertIn('<script src="/static/review-keys.js"></script>', page)

    def test_labels_in_the_format_of_nir3(self):
        run, packet, key, items = self.packet()
        directory = run.stage("packet").dir
        first, second = items[0]["item"], items[1]["item"]
        response = self.label(packet, second, "defective_move", move=1, note="  группа разорвана \r\n")
        self.assertIn(f"item={items[2]['item'] if len(items) > 2 else first}", response.headers["HX-Redirect"])
        self.assertIn("nir4_reviewer=assistant", response.headers["set-cookie"])
        self.label(packet, first, "sound")
        lines = [json.loads(l) for l in (directory / "labels.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([l["item"] for l in lines], [first, second])  # the order of the packet
        self.assertEqual(set(lines[0]), {"item", "label", "move", "note", "reviewer", "independent", "packet_sha256"})
        self.assertEqual((lines[1]["label"], lines[1]["move"], lines[1]["note"], lines[1]["independent"]),
                         ("defective_move", 1, "группа разорвана", False))
        self.assertEqual(lines[0]["packet_sha256"], key["packet_sha256"])
        labels, missing = review.read_labels(directory)
        self.assertEqual(len(labels), 2)
        self.assertEqual(len(missing), len(items) - 2)
        log = review.write_log(directory)
        self.assertEqual([(e["item"], e["file"], e["reviewer"]) for e in log],
                         [(second, "labels.jsonl", "assistant"), (first, "labels.jsonl", "assistant")])
        self.label(packet, first, "sound", move=1)  # a move only goes with a defective move
        self.assertIsNone(review.read_labels(directory)[0][first]["move"])
        self.label(packet, first, "", move=1)  # a move alone means a defective move
        self.assertEqual(review.read_labels(directory)[0][first]["label"], "defective_move")
        for args, message in (((first, "defective_move", "assistant", None), "нужен номер шага"),
                              ((first, "great", "assistant", None), "выберите метку"),
                              ((first, "sound", "", None), "укажите имя оценщика"),
                              (("N9999", "sound", "assistant", None), "неизвестный элемент")):
            response = self.label(packet, args[0], args[1], args[2], args[3])
            self.assertIn(message, response.text, args)
            self.assertNotIn("HX-Redirect", response.headers)
        self.assertEqual(self.client.post("/review/label", data={"packet": packet}).status_code, 403)

    def test_second_reviewer_and_agreement(self):
        run, packet, key, items = self.packet()
        directory = run.stage("packet").dir
        self.label_all(packet, items, "assistant", lambda n, item: ("sound" if n % 2 else "ambiguous", None))
        self.label_all(packet, items, "Anna", lambda n, item: ("sound", None))
        self.label(packet, items[0]["item"], "source_defect", reviewer="Мария")
        self.assertEqual(review.label_files(directory),
                         ["labels.jsonl", "labels.Anna.jsonl", f"labels.{review.slug('Мария')}.jsonl"])
        anna = review.read_labels(directory, "labels.Anna.jsonl")[0]
        self.assertTrue(all(l["independent"] and l["reviewer"] == "Anna" for l in anna.values()))
        self.assertEqual(len(review.read_labels(directory)[0]), len(items))  # labels.jsonl is the assistant's
        result = review.agreement(directory)
        pair = next(p for p in result["pairs"] if p["files"] == ["labels.jsonl", "labels.Anna.jsonl"])
        same = sum(1 for n in range(len(items)) if n % 2)
        self.assertEqual((pair["common"], pair["agreement"]), (len(items), round(same / len(items), 4)))
        main = [("sound" if n % 2 else "ambiguous") for n in range(len(items))]
        self.assertEqual(pair["kappa"], review.kappa(main, ["sound"] * len(items)))
        self.assertNotEqual(review.slug("template"), "template")
        page = self.client.get("/review/packet", params={"packet": packet}).text
        self.assertIn("Согласие оценщиков", page)
        self.assertIn("labels.Anna.jsonl", page)
        self.assertIn(f"<td>{len(items)}</td><td>{report.number(pair['agreement'])}</td>", page)
        pipeline.run_stages(run.settings, until="report", root=self.root)  # the report lists the agreement
        text = (run.dir / "report.md").read_text(encoding="utf-8")
        self.assertIn("Согласие оценщиков", text)
        self.assertIn(f"| `labels.jsonl` и `labels.Anna.jsonl` | assistant и Anna | {len(items)} |", text)

    def test_kappa(self):
        self.assertEqual(review.kappa(["sound", "sound", "ambiguous", "ambiguous"],
                                      ["sound", "sound", "ambiguous", "ambiguous"]), 1.0)
        self.assertEqual(review.kappa(["sound", "ambiguous"], ["ambiguous", "sound"]), -1.0)
        # 0.6 observed, 0.5 by chance -> 0.2
        self.assertEqual(review.kappa(["sound"] * 5 + ["ambiguous"] * 5,
                                      ["sound"] * 3 + ["ambiguous"] * 2 + ["sound"] * 2 + ["ambiguous"] * 3), 0.2)
        self.assertIsNone(review.kappa(["sound"] * 3, ["sound"] * 3))

    def test_key_after_every_label_then_labels_are_frozen(self):
        run, packet, key, items = self.packet()
        directory = run.stage("packet").dir
        self.label(packet, items[0]["item"], "sound")
        refused = self.client.post("/review/open-key", data={"packet": packet}, headers=HX)
        self.assertIn(f"нет меток у {len(items) - 1}", refused.text)
        self.assertFalse((directory / "key_opened.json").exists())
        self.label_all(packet, items)
        opened = self.client.post("/review/open-key", data={"packet": packet}, headers=HX)
        self.assertIn("HX-Redirect", opened.headers)
        self.assertTrue((directory / "key_opened.json").exists())
        page = self.client.get("/review/packet", params={"packet": packet}).text
        self.assertIn("Ключ открыт", page)
        self.assertIn("<code>stub</code>", page)
        self.assertIn("/results/chain?", page)
        frozen = self.label(packet, items[0]["item"], "ambiguous")
        self.assertIn("ключ пакета открыт", frozen.text)
        self.assertIn("метки больше не меняются",
                      self.client.get("/review/item", params={"packet": packet, "item": items[0]["item"]}).text)
        queued = self.client.post("/review/reread", data={"packet": packet}, headers=HX)
        self.assertIn("поставлена", queued.text)
        job = self.queue.jobs()[-1]
        self.assertEqual((job["until"], job["settings"]), ("report", run.settings))
        self.queue.stop(job["id"])
        pipeline.run_stages(run.settings, root=self.root)  # what the job runs: read and report again
        reading = json.loads((run.stage("read").dir / "reading.json").read_text(encoding="utf-8"))
        self.assertEqual(reading["review"]["status"], "complete")
        self.assertEqual(reading["review"]["labelled"], len(items))
        self.assertEqual(reading["review"]["reveals"]["revealed_before_label"], 0)
        self.assertIn("Журнал раскрытий ведётся только для оценочных корпусов", (run.dir / "report.md").read_text(
            encoding="utf-8"))

    def test_openings_before_labels_are_reported(self):
        run, packet, key, items = self.packet()
        directory = run.stage("packet").dir
        state_of = {i["review_item"]: i["state_id"] for i in key["items"] if i["selected"]}
        first, second, third = (i["item"] for i in items[:3])
        with mock.patch.dict(registry.CORPORA["demo"], {"evaluation": True}):
            self.client.post("/results/reveal", params={"run": "runs/demo-review", "state": state_of[first]},
                             headers=HX)
            self.label(packet, first, "sound")  # written after the opening: not blind
            self.label(packet, second, "sound")
            self.client.post("/results/reveal", params={"run": "runs/demo-review", "state": state_of[second]},
                             headers=HX)  # opened after its label: blind
            self.client.post("/results/record", params={"run": "runs/demo-review", "state": state_of[third]},
                             headers=HX)
            check = review.reveal_check(run)
            self.assertEqual(check["reveals"], 3)
            self.assertEqual(check["packet_items_revealed"], 3)
            self.assertEqual(check["items_revealed_before_label"], [first, third])  # third: no label yet
            self.assertEqual(check["label_time_unknown"], 0)
            page = self.client.get("/review/item", params={"packet": packet, "item": first}).text
            self.assertIn("Тексты этого элемента раскрывались на странице «Результаты»", page)
            overview = self.client.get("/review/packet", params={"packet": packet}).text
            self.assertIn(f"Раскрыты до записи своей метки: 2 ({first}, {third})", overview)
            # a label written by hand (not by the page) has no time: it counts as opened before
            with open(directory / "labels.jsonl", "a", encoding="utf-8") as stream:
                stream.write(json.dumps({**review.read_labels(directory)[0][first], "item": third},
                                        ensure_ascii=False, sort_keys=True) + "\n")
            check = review.reveal_check(run)
            self.assertEqual((check["items_revealed_before_label"], check["label_time_unknown"]), ([first, third], 1))
            self.label_all(packet, items[3:])
            pipeline.run_stages(run.settings, until="read", root=self.root)
            reading = json.loads((run.stage("read").dir / "reading.json").read_text(encoding="utf-8"))
            self.assertEqual(reading["review"]["status"], "key_not_opened")
            self.assertEqual(reading["review"]["reveals"]["items_revealed_before_label"], [first, third])
            self.assertNotIn("revealed", reading["review"]["reveals"])


if __name__ == "__main__":
    unittest.main()
