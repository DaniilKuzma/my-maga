"""Command line, report and GPU check of the pipeline (PLAN_NIR4.md, Задача 5; scripts/nir4.py, nir4/report.py).

On the demonstration corpus with the stub: run, status, resume, report, verify and open-key; report.json holds the
run, the tables and the critical chains without texts and no verdicts, report.md is its deterministic rendering;
verify finds a changed or missing output; nvidia-smi is parsed and a busy card (less than 4 GiB free) refuses a model
stage on the GPU, while the stub and the CPU need no card.
"""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from nir3 import oracle as nir3_oracle
from nir4 import pipeline, registry, report, settings
from scripts import nir4 as cli
from tests import needs

HAS_ENGINES = importlib.util.find_spec("natasha") is not None and importlib.util.find_spec("ufal") is not None
DEMO = registry.ROOT / "nir4/data/demo_settings.json"


def call(argv, root):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = cli.main(argv, root=root)
    return code, out.getvalue(), err.getvalue()


@unittest.skipUnless(HAS_ENGINES, "natasha or ufal.udpipe not installed")
@needs.udpipe
class CommandLineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name) / "a"
        cls.code, cls.out, cls.err = call(["run", str(DEMO)], cls.root)
        cls.dir = cls.root / "outputs/nir4/runs/demo"

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def copy(self, name):
        target = Path(self.temp.name) / name
        shutil.copytree(self.root, target)
        return target

    def test_run_prints_every_stage(self):
        self.assertEqual(self.code, 0, self.err)
        lines = self.out.splitlines()
        self.assertEqual([l.split(":")[0] for l in lines[:7]], list(pipeline.IMPLEMENTED))
        self.assertTrue(all("завершён" in l for l in lines[:7]))
        self.assertEqual(lines[7], "отчёт: outputs/nir4/runs/demo/report.md")

    def test_status_resume_and_verify(self):
        code, out, _ = call(["status", str(self.dir)], self.root)
        self.assertEqual(code, 0)
        self.assertIn("модель stub, корпус demo", out)
        self.assertIn("search: завершён (11/11", out)
        before = {n: pipeline.Stage(pipeline.Run(settings.load(DEMO), self.root), n).manifest for n in pipeline.IMPLEMENTED}
        code, _, _ = call(["resume", str(self.dir)], self.root)
        self.assertEqual(code, 0)
        after = {n: pipeline.Stage(pipeline.Run(settings.load(DEMO), self.root), n).manifest for n in pipeline.IMPLEMENTED}
        self.assertEqual(after, before)
        self.assertEqual(call(["verify", str(DEMO)], self.root)[:2], (0, "intact\n"))

    def test_verify_finds_changes(self):
        root = self.copy("b")
        directory = root / "outputs/nir4/runs/demo"
        (directory / "read/reading.json").write_text("{}", encoding="utf-8")
        (directory / "search/spaces.jsonl").unlink()
        with (directory / "report.md").open("a", encoding="utf-8") as stream:
            stream.write("\n")
        code, out, _ = call(["verify", str(directory)], root)
        self.assertEqual(code, 1)
        self.assertIn("read: изменён файл outputs/nir4/runs/demo/read/reading.json", out)
        self.assertIn("search: нет файла outputs/nir4/runs/demo/search/spaces.jsonl", out)
        self.assertIn("report.md не совпадает с отрисовкой report.json", out)

    def test_report(self):
        document = json.loads((self.dir / "report.json").read_text(encoding="utf8"))
        self.assertEqual((document["schema"], document["verdicts"]), ("nir4_report", None))
        self.assertEqual(document["model"]["name"], "stub")
        self.assertEqual((document["corpus"]["questions"], document["corpus"]["contexts"]), (11, 10))
        self.assertEqual(document["deviations"], {"device": "cpu"})
        self.assertEqual(document["settings_sha256"], settings.settings_sha256(settings.load(DEMO)))
        self.assertEqual(len(document["critical_chains"]), 4)
        for chain in document["critical_chains"]:
            self.assertEqual(set(chain), {"state_id", "input_index", "length", "class", "fully_checked", "families",
                                          "positions", "found", "budget"})
            self.assertEqual((chain["found"], chain["budget"]), (["S1"], 16))
        self.assertEqual([s["stage"] for s in document["stages"]], list(report.STAGE_NAMES))
        text = (self.dir / "report.md").read_text(encoding="utf8")
        self.assertEqual(text, report.render(document))
        for row in registry.rows_of("demo"):
            for part in (row["context"][:40], row["question"]):
                self.assertNotIn(part, text)
                self.assertNotIn(part, json.dumps(document, ensure_ascii=False))
        for heading in ("## Настройки", "## Этапы", "## Одношаговые тесты", "## Цепочки", "## Минимальные цепочки",
                        "## Критические цепочки", "## Пакет разбора", "## Разбор", "## Время и устройство",
                        "## Оговорки"):
            self.assertIn(heading, text)
        self.assertIn("| 16 | 0,5000 [", text)
        self.assertNotIn("\r\n", text)

    def test_labels_open_key_and_report_again(self):
        root = self.copy("c")
        directory = root / "outputs/nir4/runs/demo"
        code, _, err = call(["open-key", str(directory)], root)
        self.assertEqual(code, 1)
        self.assertIn("нет меток у 4", err)
        key = json.loads((directory / "packet/key.json").read_text(encoding="utf8"))
        labels = "".join(json.dumps({"item": f"N{n:04d}", "label": "sound", "move": None, "note": "",
                                     "reviewer": "assistant", "independent": False,
                                     "packet_sha256": key["packet_sha256"]}) + "\n" for n in range(1, 5))
        (directory / "packet/labels.jsonl").write_text(labels, encoding="utf-8")
        self.assertEqual(call(["open-key", str(directory)], root)[0], 0)
        self.assertEqual(call(["resume", str(directory)], root)[0], 0)
        text = (directory / "report.md").read_text(encoding="utf8")
        self.assertIn("Меток 4; оценщики: assistant — 4; independent: нет.", text)
        self.assertIn("| все | 4 | 0,0000 [", text)
        self.assertEqual(call(["verify", str(directory)], root)[:2], (0, "intact\n"))


@unittest.skipUnless(HAS_ENGINES, "natasha or ufal.udpipe not installed")
@needs.udpipe
class RelativeRootTest(unittest.TestCase):
    """Задача 23: a relative --root is made absolute. The stages work in the root (chdir), so before the fix the
    prediction cache of a run went to <root>/<root>/outputs/nir4/cache and a twin did not find the copied answers."""

    def test_a_relative_root(self):
        from contextlib import chdir
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            code, out, err = call(["run", str(DEMO), "--until", "test", "--root", "twin"], registry.ROOT)
            self.assertEqual(code, 0, err)
            root = Path(folder) / "twin"
            self.assertTrue((root / "outputs/nir4/runs/demo/test/stage.json").exists())
            self.assertTrue(any((root / "outputs/nir4/cache").rglob("chunk-*.jsonl")))
            self.assertFalse((root / "twin").exists())


class ErrorsTest(unittest.TestCase):
    def test_messages(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            code, _, err = call(["run", str(root / "missing.json")], root)
            self.assertEqual((code, "нет такого каталога прогона или файла настроек" in err), (1, True))
            code, _, err = call(["run", str(root)], root)
            self.assertEqual((code, "нужен файл настроек" in err), (1, True))
            code, _, err = call(["status", str(root)], root)
            self.assertEqual((code, "не каталог прогона" in err), (1, True))
            bad = root / "bad.json"
            bad.write_text(json.dumps({"schema": "nir4_settings", "name": "x", "model": "stub", "corpus": "demo"}),
                           encoding="utf-8")
            code, _, err = call(["run", str(bad)], root)
            self.assertEqual(code, 1)
            self.assertIn('модель stub не использует GPU — укажите "device": "cpu"', err)
            with self.assertRaises(SystemExit):
                call(["run", str(DEMO), "--until", "nothing"], root)


class GpuTest(unittest.TestCase):
    def fake(self, card, apps="1\n2\n", code=0):
        def run(command, **kwargs):
            out = card if "--query-gpu" in command[1] else apps
            return subprocess.CompletedProcess(command, code, stdout=out, stderr="")
        return run

    def test_nvidia_smi_is_parsed(self):
        # the query of the second review, Задача 18: index and UUID of the card, the processes by the UUID of their card
        card = "0, GPU-aaaa-0000, NVIDIA GeForce RTX 4070, 8800, 12282, 90, 610.62\n"
        apps = "1, GPU-aaaa-0000\n2, GPU-aaaa-0000\n3, GPU-bbbb-1111\n"
        with mock.patch.object(subprocess, "run", self.fake(card, apps)):
            state = pipeline.gpu_state(environ={})
        self.assertEqual(state, {"gpu": "NVIDIA GeForce RTX 4070", "index": 0, "memory_used_mib": 8800,
                                 "memory_total_mib": 12282, "memory_free_mib": 3482, "utilization_percent": 90,
                                 "driver": "610.62", "processes": 2})
        with mock.patch.object(subprocess, "run", self.fake("", code=9)):
            self.assertIsNone(pipeline.gpu_state(environ={}))
        with mock.patch.object(subprocess, "run", side_effect=OSError("no nvidia-smi")):
            self.assertIsNone(pipeline.gpu_state(environ={}))

    def test_busy_card_refuses_a_model_stage(self):
        model = settings.normalize({**json.loads(DEMO.read_text(encoding="utf8")), "model": "mbert_squad1",
                                    "device": "cuda"})
        self.assertEqual(pipeline.MIN_FREE_VRAM_MIB, 3072)
        self.assertIsNone(pipeline.require_gpu(settings.load(DEMO)))  # the stub
        self.assertIsNone(pipeline.require_gpu({**model, "device": "cpu"}))
        busy = {"gpu": "x", "memory_used_mib": 10282, "memory_total_mib": 12282, "memory_free_mib": 2000,
                "utilization_percent": 90, "driver": "1", "processes": 3}
        game = {**busy, "memory_used_mib": 8800, "memory_free_mib": 3482, "utilization_percent": 95}
        with mock.patch.object(pipeline, "gpu_state", return_value=None):
            with self.assertRaisesRegex(pipeline.PipelineError, "nvidia-smi недоступен"):
                pipeline.require_gpu(model)
        with mock.patch.object(pipeline, "gpu_state", return_value=busy):
            with self.assertRaisesRegex(pipeline.PipelineError, "карта занята: свободно 2000 МиБ"):
                pipeline.require_gpu(model)
        with mock.patch.object(pipeline, "gpu_state", return_value=game):
            self.assertEqual(pipeline.require_gpu(model), game)  # the load alone does not stop it
            with self.assertRaisesRegex(pipeline.PipelineError, "нужно не меньше 4096"):
                pipeline.require_gpu(model, 4096)
            with tempfile.TemporaryDirectory() as temp:
                run = pipeline.Run(model, temp, min_free_vram_mib=4000).open()
                stage = run.stage("test")
                stage.begin({}, {})
                with self.assertRaisesRegex(pipeline.PipelineError, "нужно не меньше 4000"):
                    stage.check_gpu()
                run.min_free_vram_mib = 3000
                stage.check_gpu()
                self.assertEqual(json.loads(stage.path.read_text(encoding="utf8"))["gpu_before"], game)

    def test_lazy_reader(self):
        events = []
        reader = registry.LazyReader(lambda: events.append("load") or registry.StubReader(),
                                     lambda: events.append("check"))
        self.assertFalse(reader.loaded)
        self.assertEqual(events, [])
        reader.predict_with_signal([("Текст.", "Вопрос?")], [[("Текст", 0)]])
        reader.predict([("Текст.", "Вопрос?")])
        self.assertEqual((events, reader.loaded), (["check", "load"], True))

    def test_one_reader_per_process(self):
        """The defect of Задача 23 (research/NIR4.md §27, §30): after the first load less than the minimum is free,
        because this very process holds the model. The next reader of the same kind does not load it again and does
        not refuse; a reader of another kind releases the loaded one, then the card is checked and it is loaded."""
        model = settings.normalize({**json.loads(DEMO.read_text(encoding="utf8")), "model": "mbert_squad1",
                                    "device": "cuda"})
        free = {"gpu": "x", "memory_used_mib": 8800, "memory_total_mib": 12282, "memory_free_mib": 3482,
                "utilization_percent": 50, "driver": "1", "processes": 1}
        held = {**free, "memory_used_mib": 11000, "memory_free_mib": 1282, "processes": 2}
        card, loads = [free], []
        release = pipeline.release_reader

        def load(name, kind, device, rows):
            loads.append(kind)
            card[0] = held  # the process now holds the model
            return registry.StubReader()

        def release_and_free():
            release()
            card[0] = free

        self.addCleanup(pipeline.release_reader)
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(registry, "make_reader", load), \
                mock.patch.object(pipeline, "gpu_state", lambda: card[0]), \
                mock.patch.object(pipeline, "release_reader", release_and_free):
            run = pipeline.Run(model, temp).open()
            stage = run.stage("test")
            stage.begin({}, {})
            first = pipeline.process_reader(model, "nir3", stage).get()  # the sources
            self.assertEqual((loads, stage.manifest["gpu_before"]), (["nir3"], free))
            with self.assertRaisesRegex(pipeline.PipelineError, "карта занята: свободно 1282"):
                stage.check_gpu()  # what a second load used to meet
            self.assertIs(pipeline.process_reader(model, "nir3", stage).get(), first)  # the suite
            search = run.stage("search")
            search.begin({}, {})
            oracle = pipeline.oracle_of(model, run, search)
            self.assertIsInstance(oracle, nir3_oracle.Oracle)
            self.assertIs(pipeline.process_reader(model, "nir3", search).get(), first)
            recorded = json.loads(search.path.read_text(encoding="utf8"))
            self.assertEqual((recorded["gpu_before"], recorded["reader_reused"]), (held, True))
            self.assertEqual(loads, ["nir3"])
            other = pipeline.process_reader(model, "nir2", stage).get()  # another kind: the loaded one released
            self.assertIsNot(other, first)
            self.assertEqual((loads, list(pipeline.LOADED)), (["nir3", "nir2"], [("mbert_squad1", "nir2", "cuda")]))
            self.assertEqual(stage.manifest["gpu_before"], free)


@unittest.skipUnless(HAS_ENGINES, "natasha or ufal.udpipe not installed")
@needs.udpipe
class CardOnlyBeforeLoadingTest(unittest.TestCase):
    def test_the_card_is_checked_only_when_a_model_is_loaded(self):
        calls = []
        original = pipeline.Stage.check_gpu

        def spy(stage):
            calls.append(stage.name)
            return original(stage)

        base = json.loads(DEMO.read_text(encoding="utf8"))
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(pipeline.Stage, "check_gpu", spy):
            pipeline.run_stages(settings.normalize(base), "minimize", root=temp)
            first, calls[:] = list(calls), []
            pipeline.run_stages(settings.normalize({**base, "name": "again"}), "minimize", root=temp)
        self.assertEqual(first, ["test", "test", "search"])  # sources and suite runs, the oracle of the search
        self.assertEqual(calls, [])  # the same cache: every answer is there, no model is loaded


if __name__ == "__main__":
    unittest.main()
