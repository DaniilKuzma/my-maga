"""The page «Результаты» (PLAN_NIR4.md, Задача 17; nir4/web/results.py; research/NIR4.md §21).

Two runs of the stub on the demonstration corpus (no GPU): chains with three strategies and two budgets, and single
steps. The runs are found under outputs/nir4/; the page shows the tables of the stages test and read with their
intervals, the comparison of the strategies (table and SVG charts), the critical chains of the report with filters;
a critical chain is shown with its texts, highlighted by the character map of its certificate — the same spans as the
packet of the review builds through the space of NIR-3 —, its checks and moves; the texts of an evaluation corpus only
after a separate action, every opening written to the journal of the run; the downloads (report.md, report.json, reading.json, the critical chains as CSV and JSON, the
record of one chain) are the files and lists of the run. No GPU and no network.
"""
import csv
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from nir4 import jobs, pipeline, registry, report, reveals, settings
from nir4.web import create_app, results
from nir4.web.views import job_view
from tests import needs

ROOT = jobs.ROOT
BASE = "http://127.0.0.1"
HX = {"HX-Request": "true"}  # an action of the pages (nir4/web/runs.py::from_the_pages)
EXTERNAL = re.compile(r"(https?:)?//[a-z0-9.-]+\.[a-z]{2,}", re.I)
DEMO_ROWS = [json.loads(line) for line in (ROOT / "nir4/data/demo.jsonl").read_text(encoding="utf-8").splitlines()
             if line.strip()]
CHAINS = {"schema": "nir4_settings", "name": "demo-chains", "model": "stub", "corpus": "demo", "device": "cpu",
          "strategies": ["S0", "S1", "S2"], "budgets": [4, 16]}
SINGLE = {"schema": "nir4_settings", "name": "demo-single", "model": "stub", "corpus": "demo", "device": "cpu",
          "kind": "single_step"}


def texts_in(page):
    """The demonstration contexts and questions whose beginning appears in a page."""
    return [row["context"][:40] for row in DEMO_ROWS if row["context"][:40] in page] + \
           [row["question"] for row in DEMO_ROWS if row["question"] in page]


@needs.udpipe
class ResultsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.runs = {}
        for value in (CHAINS, SINGLE):
            normalized = settings.normalize(value)
            pipeline.run_stages(normalized, root=cls.root)
            cls.runs[value["name"]] = pipeline.Run(normalized, cls.root)
        cls.queue = jobs.Queue(root=cls.root, gpu_probe=lambda: None, disk_probe=lambda path: 50.0)
        cls.client = TestClient(create_app(cls.queue, run_scheduler=False), base_url=BASE)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.temp.cleanup()

    def setUp(self):
        (self.runs["demo-chains"].dir / reveals.JOURNAL).unlink(missing_ok=True)

    def get(self, path, **params):
        response = self.client.get(path, params=params)
        self.assertEqual(response.status_code, 200, (path, params, response.text[:500]))
        return response

    def post(self, path, headers=HX, **params):
        """An action of the pages (HTMX marks it); its answer redirects the page (HX-Redirect)."""
        return self.client.post(path, params=params, headers=headers)

    # ---- runs and tables ---------------------------------------------------------------------------------

    def test_runs_are_found_under_outputs(self):
        base = self.root / "outputs/nir4"
        for directory, value in (("cache/x", {**CHAINS, "output": "outputs/nir4/cache/x"}),
                                 ("copied", {**CHAINS, "output": "outputs/nir4/runs/demo-chains"}),
                                 ("foreign", {"schema": "other"})):
            (base / directory).mkdir(parents=True, exist_ok=True)
            (base / directory / "settings.json").write_text(json.dumps(value), encoding="utf-8")
        self.assertEqual(list(results.discover(self.root)), ["runs/demo-chains", "runs/demo-single"])
        listing = self.get("/results").text
        for key in ("runs%2Fdemo-chains", "runs%2Fdemo-single"):
            self.assertIn(f'href="/results/run?run={key}"', listing)
        self.assertIn('<a href="/results" class="current">Результаты</a>', listing)
        self.assertEqual(texts_in(listing), [])

    def test_run_page_tables_and_comparison(self):
        run = self.runs["demo-chains"]
        page = self.get("/results/run", run="runs/demo-chains").text
        reading = json.loads((run.stage("read").dir / "reading.json").read_text(encoding="utf-8"))
        metrics = json.loads((run.stage("test").dir / "metrics.json").read_text(encoding="utf-8"))
        for layer in ("ALLOW", "DEFER", "B"):
            self.assertIn(report.share(metrics["layers"][layer]["violation_rate"]), page)
        self.assertIn("Цепочки: сравнение стратегий", page)
        for strategy in ("S0", "S1", "S2"):
            for budget in ("4", "16"):
                entry = reading["chains"][strategy]["by_budget"][budget]
                self.assertIn(report.share(entry["success_share"]), page)
                self.assertIn(f"<title>{strategy}, бюджет {budget}: ", page)
        self.assertEqual(page.count('<svg class="chart"'), 2)
        self.assertIn('class="line series-1"', page)  # S0 keeps the first colour
        self.assertIn("Доля вопросов с нарушением, 95 % ДИ", page)
        critical = report.critical_chains(run)
        self.assertIn(f"Показано {len(critical)} из {len(critical)}", page)
        for name in ("report.md", "report.json", "reading.json"):
            self.assertIn(f"file={name}", page)
        self.assertEqual(texts_in(page), [])  # no text of the corpus on the page of a run
        self.assertFalse(EXTERNAL.findall(page))

    def test_single_step_run(self):
        run = self.runs["demo-single"]
        page = self.get("/results/run", run="runs/demo-single").text
        self.assertIn("Одношаговые тесты", page)
        self.assertNotIn("Цепочки: сравнение стратегий", page)
        critical = report.critical_chains(run)
        self.assertTrue(critical)
        self.assertIn(f"Показано {len(critical)} из {len(critical)}", page)
        self.assertEqual(texts_in(page), [])

    def test_filters(self):
        run = self.runs["demo-chains"]
        critical = report.critical_chains(run)
        for params, keep in ((dict(length="1"), lambda c: c["length"] == 1),
                             (dict(**{"class": "single_step"}), lambda c: c["class"] == "single_step"),
                             (dict(family=critical[0]["families"][0]), lambda c: critical[0]["families"][0] in
                              c["families"]),
                             (dict(strategy="S2"), lambda c: "S2" in c["found"]),
                             (dict(length="9", family="nothing"), lambda c: True)):  # unknown values are ignored
            fragment = self.get("/results/chains", run="runs/demo-chains", **params).text
            expected = [c for c in critical if keep(c)]
            self.assertIn(f"Показано {len(expected)} из {len(critical)}", fragment, params)
            self.assertEqual(len(re.findall(r'href="/results/chain\?', fragment)), len(expected), params)

    # ---- one chain ---------------------------------------------------------------------------------------

    def packet_items(self, run):
        """{state id: packet item} of the review packet of the run (its spans are built through the space of NIR-3)."""
        key = json.loads((run.stage("packet").dir / "key.json").read_text(encoding="utf-8"))
        packet = {p["item"]: p for p in pipeline.records_of(run.stage("packet").dir / "packet.jsonl")}
        return {i["state_id"]: packet[i["review_item"]] for i in key["items"] if i["selected"]}

    @staticmethod
    def union(marks, name):
        return [list(s) for s in results.spans(p for cls, spans in marks if cls == name for a, b, _ in spans
                                                for p in range(a, b))]

    def check_highlighting(self, run, records):
        items = self.packet_items(run)
        self.assertTrue(items)
        for state_id, item in items.items():
            before, after = records(state_id)
            self.assertEqual(self.union(before, "moved"), item["moved_before"], state_id)
            self.assertEqual(self.union(after, "moved"), item["moved_after"], state_id)
            self.assertEqual(self.union(before, "answer"),
                             [list(s) for s in results.spans(p for a, b in item["answers_before"]
                                                              for p in range(a, b))], state_id)
            self.assertEqual(self.union(after, "answer"),
                             [list(s) for s in results.spans(p for a, b in item["answers_after"]
                                                             for p in range(a, b))], state_id)

    def test_highlighting_is_the_packet_view(self):
        run = self.runs["demo-chains"]
        path = run.stage("minimize").dir / "minimal_states.jsonl"
        self.check_highlighting(run, lambda state: results.chain_marks(
            results.record_of(path, results.CHAIN_LINE.pattern, state)))
        single = self.runs["demo-single"]
        suite = single.stage("test").dir / "suite.jsonl"
        self.check_highlighting(single, lambda state: results.test_marks(
            results.record_of(suite, results.TEST_LINE.pattern, state)))

    def test_chain_page(self):
        run = self.runs["demo-chains"]
        critical = report.critical_chains(run)
        exports = {r["chain"]["state_id"]: r for r in pipeline.records_of(run.stage("minimize").dir /
                                                                         "minimal_states.jsonl")}
        for number, entry in enumerate(critical):
            page = self.get("/results/chain", run="runs/demo-chains", state=entry["state_id"]).text
            record = exports[entry["state_id"]]
            self.assertIn(record["question"], page)
            self.assertIn('<mark class="moved">', page)
            self.assertIn('<sup class="step-tag">1</sup>', page)
            self.assertIn("независимый проверщик экспорта", page)
            for move in record["chain"]["moves"]:
                self.assertIn(f"<code>{move['family']}</code>", page)
                for code in move["reason_codes"]:
                    self.assertIn(f"<code>{code}</code>", page)
            self.assertEqual("предыдущая" in page, number > 0)
            self.assertEqual("следующая</a>" in page, number < len(critical) - 1)
            self.assertFalse(EXTERNAL.findall(page))
        record = self.get("/results/record", run="runs/demo-chains", state=critical[0]["state_id"])
        self.assertEqual(record.json(), exports[critical[0]["state_id"]])
        self.assertIn("attachment", record.headers["content-disposition"])

    def test_single_step_test_page(self):
        run = self.runs["demo-single"]
        tests = {t["test_id"]: t for t in pipeline.records_of(run.stage("test").dir / "suite.jsonl")}
        for entry in report.critical_chains(run):
            page = self.get("/results/chain", run="runs/demo-single", state=entry["state_id"]).text
            test = tests[entry["state_id"]]
            self.assertIn(test["question"], page)
            self.assertIn("сертификат переноса разметки проверен", page)
            self.assertIn(f"<code>{test['primary']['family']}</code>", page)
            for code in test["reason_codes"]:
                self.assertIn(f"<code>{code}</code>", page)

    def test_evaluation_texts_only_on_request(self):
        state = report.critical_chains(self.runs["demo-chains"])[0]["state_id"]
        question = results.chain_page(self.runs["demo-chains"], state)["question"]
        with mock.patch.dict(registry.CORPORA["demo"], {"evaluation": True}):
            hidden = self.get("/results/chain", run="runs/demo-chains", state=state).text
            self.assertIn("Тексты оценочного корпуса скрыты", hidden)
            self.assertNotIn(question, hidden)
            self.assertEqual(texts_in(hidden), [])
            self.assertNotIn("/results/record", hidden)
            self.assertIn('hx-post="/results/reveal?', hidden)
            self.assertNotIn(question, self.get("/results/chain", run="runs/demo-chains", state=state, show="1").text)
            opened = self.post("/results/reveal", run="runs/demo-chains", state=state)
            self.assertEqual(opened.status_code, 204)
            self.assertEqual(opened.headers["HX-Redirect"],
                             results.run_url("runs/demo-chains", "/results/chain", state=state))
            shown = self.get("/results/chain", run="runs/demo-chains", state=state).text
            self.assertIn(question, shown)
            self.assertNotIn("show=", shown)  # the neighbours show the texts only of opened chains
            self.assertIn('hx-post="/results/record?', shown)

    def test_reveals_are_journaled(self):
        run = self.runs["demo-chains"]
        journal = run.dir / reveals.JOURNAL
        critical = report.critical_chains(run)
        first, second = critical[0]["state_id"], critical[1]["state_id"]
        self.get("/results/chain", run="runs/demo-chains", state=first)  # dev and demonstration: shown, no journal
        self.get("/results/record", run="runs/demo-chains", state=first)
        self.assertFalse(journal.exists())
        self.assertNotIn("Журнал раскрытий", self.get("/results/run", run="runs/demo-chains").text)
        with mock.patch.dict(registry.CORPORA["demo"], {"evaluation": True}):
            hidden = self.get("/results/chain", run="runs/demo-chains", state=first).text
            self.assertIn("тексты этой цепочки не раскрывались", hidden)
            # PLAN_REVIEW_FIXES.md, Задача 10 (REVIEW.md, finding 11): no GET writes the journal
            self.get("/results/chain", run="runs/demo-chains", state=first, show="1")
            self.assertEqual(self.client.get("/results/record", params={"run": "runs/demo-chains", "state": first})
                             .status_code, 403)
            self.assertFalse(journal.exists())
            for headers in ({}, {**HX, "Origin": "http://evil.example"}):  # not from the pages of this server
                self.assertEqual(self.post("/results/reveal", headers=headers, run="runs/demo-chains", state=first)
                                 .status_code, 403)
                self.assertEqual(self.post("/results/record", headers=headers, run="runs/demo-chains", state=first)
                                 .status_code, 403)
            self.assertFalse(journal.exists())
            self.assertEqual(self.post("/results/reveal", run="runs/demo-chains", state=first).status_code, 204)
            shown = self.get("/results/chain", run="runs/demo-chains", state=first).text
            self.assertIn("они показаны, потому что раскрытие записано", shown)
            download = self.post("/results/record", run="runs/demo-chains", state=second)
            self.assertEqual((download.status_code, download.headers["HX-Redirect"]),
                             (204, results.run_url("runs/demo-chains", "/results/record", state=second)))
            self.assertEqual(json.loads(self.get("/results/record", run="runs/demo-chains", state=second).content)
                             ["chain"]["state_id"], second)
            entries = reveals.journal(run.dir)
            self.assertEqual([(e["state_id"], e["what"], e["input_index"]) for e in entries],
                             [(first, "chain", critical[0]["input_index"]),
                              (second, "record", critical[1]["input_index"])])
            self.assertLessEqual(reveals.moment(entries[0]["utc"]), reveals.moment(entries[1]["utc"]))
            self.assertIn("тексты этой цепочки раскрывались 1 раз(а)",
                          self.get("/results/chain", run="runs/demo-chains", state=first).text)
            page = self.get("/results/run", run="runs/demo-chains").text
            self.assertIn("Раскрытий: 2, цепочек: 2", page)
            self.assertIn("file=reveals.jsonl", page)
            download = self.get("/results/download", run="runs/demo-chains", file="reveals.jsonl")
            self.assertEqual(download.content, journal.read_bytes())

    def test_marks_and_segments(self):
        parts = results.segments("abcdefgh", [("moved", [(1, 4, 1), (6, 20, 2)]), ("answer", [(3, 7, None)])])
        self.assertEqual([(p["text"], p["classes"], p["tags"]) for p in parts],
                         [("a", [], []), ("bc", ["moved"], [1]), ("d", ["answer", "moved"], []),
                          ("ef", ["answer"], []), ("g", ["answer", "moved"], [2]), ("h", ["moved"], [])])

    def test_charts(self):
        entry = lambda v: {"value": v, "ci95": [max(0, v - 0.1), min(1, v + 0.1)]}  # noqa: E731
        rows = [{"strategy": s, "budget": b, "success_share": entry(v)}
                for s, b, v in (("S2", 4, 0.3), ("S2", 16, 0.5), ("S4", 4, 0.3), ("S4", 16, 0.5))]
        svg = str(results.chart(rows, "success_share", "t"))
        self.assertEqual(svg.count("<polyline"), 2)
        self.assertIn('class="line series-3"', svg)  # S2 keeps its colour without S0 and S1
        self.assertIn('class="line series-5"', svg)
        labels = [float(y) for y in re.findall(r'<text class="direct" x="[\d.]+" y="([\d.]+)"', svg)]
        self.assertEqual(len(labels), 2)
        self.assertGreaterEqual(abs(labels[0] - labels[1]), 13)  # equal ends, labels moved apart
        self.assertIn(">0,2</text>", svg)
        one = str(results.chart([r for r in rows if r["budget"] == 16], "success_share", "t"))
        self.assertNotIn("<polyline", one)
        self.assertIn(">S2</text>", one)
        self.assertIsNone(results.chart(rows, "violating_states_per_100_queries", "t"))

    # ---- downloads and errors ------------------------------------------------------------------------------

    def test_downloads(self):
        run = self.runs["demo-chains"]
        for name, path in (("report.md", "report.md"), ("report.json", "report.json"),
                           ("reading.json", "read/reading.json")):
            response = self.get("/results/download", run="runs/demo-chains", file=name)
            self.assertEqual(response.content, (run.dir / path).read_bytes())
            self.assertIn(f'filename="demo-chains-{name}"', response.headers["content-disposition"])
        critical = report.critical_chains(run)
        data = self.get("/results/download", run="runs/demo-chains", file="chains.csv", length="1").content
        self.assertTrue(data.startswith(b"\xef\xbb\xbf"))
        rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig"))))
        self.assertEqual(tuple(rows[0]), results.CSV_FIELDS)
        self.assertEqual([r[0] for r in rows[1:]], [c["state_id"] for c in critical if c["length"] == 1])
        document = self.get("/results/download", run="runs/demo-chains", file="chains.json").json()
        self.assertEqual(document["chains"], json.loads(json.dumps(critical)))
        self.assertEqual(document["settings_sha256"], run.sha256)

    def test_unknown_things_are_404(self):
        for path, params in (("/results/run", {"run": "runs/nothing"}), ("/results/run", {"run": "../../x"}),
                             ("/results/chain", {"run": "runs/demo-chains", "state": "x" * 64}),
                             ("/results/chain", {"run": "runs/demo-chains", "state": "0" * 64}),
                             ("/results/download", {"run": "runs/demo-chains", "file": "settings.json"}),
                             ("/results/download", {"run": "runs/demo-chains", "file": "../report.md"}),
                             ("/results/record", {"run": "runs/demo-single", "state": "f" * 64})):
            self.assertEqual(self.client.get(path, params=params).status_code, 404, (path, params))

    def test_jobs_link_to_results(self):
        job = self.queue.submit({**CHAINS, "name": "linked"})
        self.assertEqual(job_view(job)["results_url"], "/results/run?run=runs%2Flinked")


if __name__ == "__main__":
    unittest.main()
