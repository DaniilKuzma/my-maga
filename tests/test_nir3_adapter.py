"""Adapter of NIR-3 with its own windows (PLAN_NIR3.md, Задача 2; research/NIR3.md §10).

Window arithmetic; windows of every model's tokenizer against the windows of the NIR-2 adapter (identical for pairs
in one window, full coverage of a long context); every model on CPU and GPU: the answer at the end of a long context
is found, answers on a short text equal those of the NIR-2 adapter; the saved comparison on the dev part. Model
tests run only when the pinned files are present (python scripts/nir2_models.py download, scripts/nir2_train.py).
"""
import importlib.util
import json
import unittest

from nir2 import models
from nir3 import adapter
from scripts import nir3_adapter as cli
from tests import needs

HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None


def ready(name):
    # the weights lie in .cache/, which a clone does not have: missing files are a skip, not FileNotFoundError
    return (HAS_TORCH and models.record_path(name).exists() and not needs.missing(*needs.weights(name))
            and not models.verify_files(name))


QUESTION = "Как называлось слово, которое стояло в этом длинном тексте последним по порядку?"
FILLER = "Погода в тот день была тёплой, и жители долго гуляли по широкой набережной. "
LONG = FILLER * 70 + "Александр Пушкин родился в 1799 году в Москве."
LONG_QUESTION = "В каком году родился Пушкин?"
SYNTHETIC = ("Александр Пушкин родился 6 июня 1799 года в Москве. В 1811 году он поступил в Царскосельский "
             "лицей, который окончил в 1817 году.")


class WindowSpansTest(unittest.TestCase):
    def test_short_and_empty_contexts_get_one_window(self):
        self.assertEqual(adapter.window_spans(0, 376), [(0, 0)])
        self.assertEqual(adapter.window_spans(1, 376), [(0, 1)])
        self.assertEqual(adapter.window_spans(376, 376), [(0, 376)])

    def test_sliding_window_of_the_tokenizer(self):
        """Start step budget - stride, overlap stride, the last window ends at the last token."""
        self.assertEqual(adapter.window_spans(1000, 376, 128), [(0, 376), (248, 624), (496, 872), (744, 1000)])
        self.assertEqual(adapter.window_spans(377, 376, 128), [(0, 376), (248, 377)])
        self.assertEqual(adapter.window_spans(624, 376, 128), [(0, 376), (248, 624)])

    def test_cover_all_tokens_for_every_length(self):
        for budget in (129, 200, 355, 376):
            for count in range(0, 1500, 7):
                spans = adapter.window_spans(count, budget, 128)
                self.assertEqual((spans[0][0], spans[-1][1]), (0, count))
                self.assertTrue(all(end - begin <= budget for begin, end in spans))
                self.assertTrue(all(a[1] - b[0] == 128 for a, b in zip(spans, spans[1:])), (budget, count))
                self.assertTrue(all(a[1] < count for a in spans[:-1]))

    def test_no_room_for_windows(self):
        with self.assertRaises(adapter.WindowError):
            adapter.window_spans(500, 128, 128)

    def test_layout_requires_contiguous_parts(self):
        self.assertEqual(adapter.layout([None, 0, 0, None, 1, 1, 1, None]),
                         ([0], [1, 2], [3], [4, 5, 6], [7]))
        self.assertEqual(adapter.layout([None, 0, None, None]), ([0], [1], [2, 3], [], []))
        with self.assertRaises(adapter.WindowError):
            adapter.layout([None, 0, None, 1, 0, None])

    def test_settings_add_only_the_window_rule(self):
        self.assertEqual({k: v for k, v in adapter.SETTINGS.items() if k != "windows"}, models.SETTINGS)
        self.assertNotEqual(adapter.settings_sha256(), models.settings_sha256())
        self.assertEqual(adapter.NAMES, tuple(models.MODELS) + ("mdeberta_ctrl",))


def tokenizer_of(name):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(models.model_dir(name))


def context_between(tokenizer, low, high):
    """A context of `low` < n <= `high` context tokens after QUESTION."""
    words = []
    while True:
        words.append(f"слово{len(words)}")
        context = " ".join(words)
        count = sum(1 for s in tokenizer(QUESTION, context).sequence_ids() if s == 1)
        if count > low:
            if count > high:
                raise AssertionError("step too large")
            return context, count


class TokenizerWindowsTest(unittest.TestCase):
    """For every model whose files are present (tokenizers only, no weights loaded)."""

    def names(self):
        return [n for n in adapter.NAMES if models.record_path(n).exists() and models.model_dir(n).exists()]

    @unittest.skipUnless(HAS_TORCH, "transformers not installed")
    def test_windows_equal_nir2_without_overflow(self):
        """The agreement condition (user decision 01.10.2026): pairs in one window, no overflow."""
        for name in self.names():
            with self.subTest(model=name):
                tokenizer = tokenizer_of(name)
                short = context_between(tokenizer, 0, 40)[0]
                window = adapter.encode(tokenizer, [(short, QUESTION)])[0][1]
                budget = models.SETTINGS["max_length"] - (sum(window["attention_mask"]) - window["context_tokens"])
                full, count = context_between(tokenizer, budget - 8, budget)
                over = context_between(tokenizer, budget + 2, models.SETTINGS["max_length"])[0]
                pairs = [(short, QUESTION), (full, QUESTION), ("", QUESTION), (over, QUESTION)]
                mine = [[] for _ in pairs]
                for owner, window in adapter.encode(tokenizer, pairs):
                    mine[owner].append(window)
                theirs = cli.nir2_windows(tokenizer, pairs)
                self.assertEqual([len(w) for w in mine], [1, 1, 1, 2])
                self.assertEqual([len(w) for w in theirs], [1, 1, 1, 2])
                self.assertEqual(mine[1][0]["tokens"], (0, count))
                for a, b in zip(mine[:3], theirs[:3]):
                    self.assertTrue(cli.fits(a))
                    self.assertTrue(cli.same_windows(a, b))
                self.assertFalse(cli.fits(mine[3]))

    @unittest.skipUnless(HAS_TORCH, "transformers not installed")
    def test_long_context_is_covered_to_the_end(self):
        for name in self.names():
            with self.subTest(model=name):
                tokenizer = tokenizer_of(name)
                windows = [w for _, w in adapter.encode(tokenizer, [(LONG, QUESTION)])]
                count = windows[0]["context_tokens"]
                self.assertGreater(count, 2 * models.SETTINGS["max_length"])
                self.assertEqual((windows[0]["tokens"][0], windows[-1]["tokens"][1]), (0, count))
                last = max(o[1] for o, s in zip(windows[-1]["offset_mapping"], windows[-1]["sequence_ids"]) if s == 1)
                self.assertEqual(last, len(LONG))
                question = [t for t, s in zip(windows[0]["input_ids"], windows[0]["sequence_ids"]) if s == 0]
                for window in windows:
                    length, real = len(window["input_ids"]), sum(window["attention_mask"])
                    self.assertEqual(length, models.SETTINGS["max_length"])
                    self.assertEqual(window["attention_mask"], [1] * real + [0] * (length - real))
                    self.assertTrue(all(window["attention_mask"][i] for i, s in enumerate(window["sequence_ids"])
                                        if s is not None))
                    self.assertEqual([t for t, s in zip(window["input_ids"], window["sequence_ids"]) if s == 0],
                                     question)
                # the first window and the start of the second are those of the NIR-2 adapter; its second window
                # stops at the end of the word holding the max_length-th context token (the defect of the
                # installed tokenizer)
                theirs = cli.nir2_windows(tokenizer, [(LONG, QUESTION)])[0]
                self.assertEqual(len(theirs), 2)
                self.assertTrue(cli.same_windows(windows[:1], theirs[:1]))
                full = tokenizer(QUESTION, LONG, truncation=False, return_offsets_mapping=True, verbose=False)
                context = [(tuple(o), w) for o, w, s in zip(full["offset_mapping"], full.word_ids(), full.sequence_ids())
                           if s == 1]
                last = [tuple(o) for o, s in zip(theirs[1]["offset_mapping"], theirs[1]["sequence_ids"]) if s == 1][-1]
                seen = [o for o, _ in context].index(last) + 1
                self.assertTrue(models.SETTINGS["max_length"] <= seen <= models.SETTINGS["max_length"] + 8, seen)
                self.assertNotEqual(context[seen - 1][1], context[seen][1])
                self.assertEqual(theirs[1]["sequence_ids"].index(1), windows[1]["sequence_ids"].index(1))
                first = [tuple(o) for o, s in zip(theirs[1]["offset_mapping"], theirs[1]["sequence_ids"]) if s == 1][0]
                self.assertEqual(first, [tuple(o) for o, s in zip(windows[1]["offset_mapping"], windows[1]["sequence_ids"])
                                         if s == 1][0])


class ModelTest(unittest.TestCase):
    """Every model on one device: the answer at the end of a long context is found by this adapter and not by the
    NIR-2 adapter of the same loaded model; on a short text both adapters give the same answers."""

    def check(self, name, device):
        reader = adapter.Reader(name, device)
        gold = LONG.index("1799")
        mine = reader.predict([(LONG, LONG_QUESTION)])[0]
        theirs = models.Reader.predict(reader, [(LONG, LONG_QUESTION)])[0]
        self.assertFalse(mine["empty"])
        self.assertTrue(mine["start"] <= gold < mine["end"], mine)
        self.assertEqual(LONG[mine["start"]:mine["end"]], mine["text"])
        self.assertFalse(not theirs["empty"] and theirs["start"] <= gold < theirs["end"], theirs)
        pairs = [(SYNTHETIC, "В каком году родился Пушкин?"), (SYNTHETIC, "Куда поступил Пушкин в 1811 году?"),
                 ("Короткий текст.", "Кто написал «Войну и мир»?")]
        new, old = reader.predict(pairs), models.Reader.predict(reader, pairs)
        for a, b in zip(new, old):
            self.assertEqual(cli.span(a), cli.span(b))
            if a["score"] is not None:
                self.assertAlmostEqual(a["score"], b["score"], delta=0.01)
        self.assertIn("1799", new[0]["text"])

    def test_all_models_cpu(self):
        names = [name for name in adapter.NAMES if ready(name)]
        if not names:  # no weights in .cache/: a skip with the command, not a green test without an assertion
            self.skipTest(needs.reason(*(p for name in adapter.NAMES for p in needs.weights(name)))
                          or "torch / transformers not installed")  # FOURTH_REVIEW.md, Т2
        for name in names:
            with self.subTest(model=name):
                self.check(name, "cpu")

    @needs.cuda
    def test_all_models_gpu(self):
        for name in adapter.NAMES:
            if ready(name):
                with self.subTest(model=name):
                    self.check(name, "cuda")


@unittest.skipUnless((cli.OUTPUT / "compare_dev.json").exists(), "run scripts/nir3_adapter.py compare")
class DevComparisonTest(unittest.TestCase):
    """The saved comparison on the dev part (scripts/nir3_adapter.py compare)."""

    def test_identical_without_overflow(self):
        document = json.loads((cli.OUTPUT / "compare_dev.json").read_text(encoding="utf8"))
        self.assertEqual(list(document["models"]), list(adapter.NAMES))
        self.assertEqual(document["settings_sha256"], adapter.settings_sha256())
        for name, counts in document["models"].items():
            with self.subTest(model=name):
                self.assertEqual(counts["questions"], 773)
                self.assertEqual(counts["single_window"] + counts["overflow"], 773)
                self.assertEqual(counts["single_identical_windows"], counts["single_window"])
                self.assertEqual(counts["single_identical_answers"], counts["single_window"])
                self.assertLessEqual(counts["single_max_score_difference"], 0.01)
                self.assertGreaterEqual(counts["windows"], counts["nir2_windows"])
                self.assertEqual(counts["device"]["device"], "cuda")


if __name__ == "__main__":
    unittest.main()
