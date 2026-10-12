"""The guards focus and boundaries of the second review (PLAN_SECOND_REVIEW.md, Задача 11; research/method.md §21;
nir4/detectors/focus.py, nir4/detectors/boundaries.py).

The synthetic cases of SECOND_REVIEW.md §6, §7, §9 on the parser of the generator: every guard fires on its case, the
same sentences without the particle, the quotation marks or the dash and the harmless layouts do not fire it (the
decisions of the user 12.10.2026: the plain start of a sentence is not a local start; case_ambiguity — the order of
subject, object and predicate). apply(): ALLOW → DEFER, the decision of the generator kept. Rule 10 of the plan: the
new choices of generator.guards do not change the normalized settings nor settings_sha256 of any saved settings file.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import unittest

from nir4 import detectors, settings
from nir4.detectors import boundaries, focus

ROOT = Path(__file__).resolve().parents[1]
HAS_NATASHA = importlib.util.find_spec("natasha") is not None
GUARDS = ("focus", "boundaries")

# (sentence, answer, family, position, the text after the move, guard, code) — SECOND_REVIEW.md §6, §7, §9
FIRING = [
    ("Иван Петров только приехал в Москву в 1990 году.", "Иван Петров", "time_group_move", "before_predicate_block",
     "focus", "focus_neighbor"),
    ("Мария даже позвонила брату в 1995 году.", "Мария", "time_group_move", "before_predicate_block",
     "focus", "focus_neighbor"),
    ("Иван ещё работал на заводе в 1990 году.", "Иван", "time_group_move", "before_predicate_block",
     "focus", "focus_neighbor"),
    ("Иван не только переехал в Москву в 1990 году.", "Иван", "time_group_move", "before_predicate_block",
     "focus", "focus_neighbor"),
    ("Иван именно подписал договор в 1990 году.", "Иван", "time_group_move", "before_predicate_block",
     "focus", "focus_neighbor"),
    ("Иван почти закончил книгу в 1990 году.", "Иван", "time_group_move", "before_predicate_block",
     "focus", "focus_neighbor"),
    ("И в 1990 году Иван переехал в Москву.", "Иван", "time_group_move", "sentence_start",
     "focus", "initial_conjunction_particle"),
    ("Иван не поехал в Москву, чтобы учиться в университете.", "Иван", "adverbial_clause_swap", "clause_swap",
     "focus", "negation_scope"),
    ("Каждый студент курса прочитал одну книгу Толстого в 2010 году.", "студент", "argument_group_move",
     "sentence_start", "focus", "quantifier_order"),
    ("Мембраны, которые окружают все хлоропласты, состоят из липидов.", "Мембраны", "argument_group_move",
     "clause_start", "focus", "case_ambiguity"),
    ("Мать любит дочь в любое время года.", "Мать", "argument_group_move", "sentence_start", "focus", "case_ambiguity"),
    ("- В 1990 году Иван переехал в Москву.", "Иван", "argument_group_move", "sentence_start",
     "boundaries", "local_start"),
    ("– Иван в 1990 году переехал в Москву.", "Иван", "time_group_move", "sentence_start", "boundaries", "local_start"),
    ("...Иван переехал в Москву в 1990 году.", "Иван", "time_group_move", "sentence_start", "boundaries", "local_start"),
    ("Иван сказал: «Я переехал в Москву в 1990 году».", "Иван", "time_group_move", "clause_start",
     "boundaries", "local_start"),
    ("Иван сказал: «Я переехал в Москву в 1990 году».", "Иван", "time_group_move", "before_predicate_block",
     "boundaries", "inside_quotes"),
    ("Фильм назывался «Мы переехали в Москву в 1990 году».", "Фильм", "time_group_move", "before_predicate_block",
     "boundaries", "inside_quotes"),
    ("Город основан в 1147 г. В 1990 году его население выросло.", "Город", "time_group_move",
     "before_predicate_block", "boundaries", "local_start"),
    ("Кроме того, по данным полиции, преступность выросла в 2010 году.", "преступность", "source_group_move",
     "sentence_start", "boundaries", "double_comma"),
    ("Кроме того , по данным полиции, преступность выросла в 2010 году.", "преступность", "source_group_move",
     "sentence_start", "boundaries", "double_space"),
    ("Иван построил дом согласно проекту архитектора.", "дом", "source_group_move", "sentence_start",
     "boundaries", "source_comma"),
    ("Пожарные выехали по сообщению соседей.", "Пожарные", "source_group_move", "sentence_start",
     "boundaries", "source_comma"),
    ("Иван уехал в Москву затем, чтобы учиться в университете.", "Иван", "adverbial_clause_swap", "clause_swap",
     "boundaries", "correlative_end"),
]

# the same sentences without the particle, the quotation marks or the dash, and harmless layouts: (sentence, answer,
# the codes that must stay silent, the families of the moves looked at — None: every move)
SILENT = [
    ("Иван Петров приехал в Москву в 1990 году.", "Иван Петров", focus.CODES),
    ("Иван работал на заводе в 1990 году.", "Иван", focus.CODES),
    ("В 1990 году Иван переехал в Москву.", "Иван", focus.CODES),
    ("Иван поехал в Москву, чтобы учиться в университете.", "Иван", focus.CODES),
    ("Студент курса прочитал книгу Толстого в 2010 году.", "Студент", ("quantifier_order",)),
    # decision of the user: an adverbial moved, the order of subject, object and predicate kept
    ("Мать встретила дочь в 1990 году.", "Мать", ("case_ambiguity",), {"time_group_move"}),
    # decision of the user: the plain start of a sentence is not a local start
    ("Иван переехал в Москву в 1990 году.", "Иван", boundaries.CODES),
    ("Иван в 1990 году переехал в Москву.", "Иван", boundaries.CODES),
    ("Фильм вышел в Москве в 1990 году.", "Фильм", boundaries.CODES),
    ("Иван, по словам соседей, уехал в Москву.", "Иван", boundaries.CODES),
    ("Иван уехал в Москву по словам соседей.", "Иван", ("source_comma",)),
    ("Иван уехал в Москву, чтобы учиться в университете.", "Иван", boundaries.CODES),
]


class FakeParse:
    def __init__(self, parsed):
        self.parsed = parsed

    def parse(self, text):
        return self.parsed


def row_of(text, answer):
    return {"context": text, "question": "Что?", "answers": {"text": [answer], "answer_start": [text.index(answer)]}}


class RegistryTest(unittest.TestCase):
    def test_the_guards_are_detectors(self):
        self.assertEqual(list(detectors.detectors())[-2:], list(GUARDS))
        self.assertEqual(settings.DETECTORS, tuple(detectors.detectors()))
        self.assertEqual((focus.NAME, boundaries.NAME), GUARDS)

    def test_marks(self):
        token = {"text": "...", "pos": "PUNCT"}
        self.assertTrue(boundaries.boundary(token) and boundaries.end(token))  # method.md §21.4
        self.assertTrue(boundaries.end({"text": "?!", "pos": "PUNCT"}))
        self.assertFalse(boundaries.end({"text": ",", "pos": "PUNCT"}))
        self.assertFalse(boundaries.boundary({"text": "»", "pos": "PUNCT"}))

    def test_quote_pairs(self):
        tokens = [{"id": str(i), "text": t} for i, t in enumerate(["«", "а", "„", "б", "“", "»", '"', "в", '"', "“", "г"])]
        pairs = [(a["text"], b["text"] if b else None) for a, b in boundaries.quote_pairs(tokens)]
        self.assertEqual(sorted(pairs, key=str), sorted([("„", "“"), ("«", "»"), ('"', '"'), ("“", None)], key=str))


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class SyntheticCasesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from nir3 import moves as mv
        cls.mv, cls.parse = mv, mv.parser(disk=False)

    def codes(self, text, answer):
        """[(move, {guard: codes})] of the moves of the sentence."""
        row = row_of(text, answer)
        parsed = self.parse.parse(text)
        moves = self.mv.enumerate_moves(row, self.parse)["moves"]
        return [(m, detectors.check_move(parsed, parsed, m, GUARDS)) for m in moves]

    def test_every_case_of_the_review_fires(self):
        for text, answer, family, position, guard, code in FIRING:
            with self.subTest(text=text, code=code):
                found = [c for m, c in self.codes(text, answer) if (m["family"], m["position"]) == (family, position)]
                self.assertTrue(found, "no such move")
                self.assertTrue(any(code in c[guard] for c in found), found)

    def test_negative_controls(self):
        for text, answer, silent, *families in SILENT:
            with self.subTest(text=text):
                found = [(m, c) for m, c in self.codes(text, answer) if not families or m["family"] in families[0]]
                self.assertTrue(found, "no moves")
                fired = {code for _, c in found for codes in c.values() for code in codes}
                self.assertEqual(fired & set(silent), set())

    def test_apply_allow_to_defer(self):
        text = "Иван Петров только приехал в Москву в 1990 году."
        row = row_of(text, "Иван Петров")
        result = self.mv.enumerate_moves(row, self.parse)
        for move in result["moves"]:
            move["profile_status"] = move["decision"]["status"]
        parsed = FakeParse(self.parse.parse(text))
        detectors.apply(result["moves"], row, parsed, parsed, list(GUARDS))
        by_position = {m["position"]: m for m in result["moves"]}
        guarded = by_position["before_predicate_block"]
        self.assertEqual((guarded["guard_status_before"], guarded["profile_status"]), ("ALLOW", "DEFER"))
        self.assertEqual(guarded["guard_checks"], {"focus": ["focus_neighbor"], "boundaries": []})
        self.assertEqual(guarded["decision"]["status"], "ALLOW")
        self.assertEqual(by_position["after_predicate_block"]["profile_status"], "ALLOW")
        self.assertEqual(by_position["sentence_start"]["profile_status"], "REJECT")


class SavedSettingsTest(unittest.TestCase):
    """Rule 10 of PLAN_SECOND_REVIEW.md: every saved settings file gives the same normalized settings and settings_sha256
    with the new choices of generator.guards."""

    def test_demonstration(self):
        s = settings.load(ROOT / "nir4/data/demo_settings.json")
        reference = json.loads((ROOT / "nir4/data/demo_reference.json").read_text(encoding="utf-8"))
        self.assertEqual(settings.settings_sha256(s), reference["settings_sha256"])

    def test_protocol_runs(self):
        index = json.loads((ROOT / "outputs/nir4/eval/settings/index.json").read_text(encoding="utf-8"))
        for name, entry in index.items():
            with self.subTest(name=name):
                s = settings.load(ROOT / entry["file"])
                self.assertEqual(settings.settings_sha256(s), entry["settings_sha256"])

    def test_equivalence(self):
        from scripts import nir4_equivalence as eq
        stored = json.loads((ROOT / "outputs/nir4/equivalence/run/settings.json").read_text(encoding="utf-8"))
        self.assertEqual(settings.settings_sha256(settings.normalize(eq.SETTINGS)), settings.settings_sha256(stored))

    def test_run_directories(self):
        found = 0
        for path in sorted((ROOT / "outputs/nir4").rglob("settings.json")):
            if "cache" in path.relative_to(ROOT).parts:
                continue
            stored = json.loads(path.read_text(encoding="utf-8"))
            if stored.get("schema") != "nir4_settings":
                continue
            with self.subTest(path=path.relative_to(ROOT).as_posix()):
                self.assertEqual(settings.normalize(stored), stored)
                digest = settings.settings_sha256(stored)
                stages = [json.loads(p.read_text(encoding="utf-8")) for p in path.parent.glob("*/stage.json")]
                self.assertTrue(stages)
                for stage in stages:
                    self.assertEqual(stage["settings_sha256"], digest, stage.get("stage"))
                found += 1
        self.assertGreater(found, 0)


if __name__ == "__main__":
    unittest.main()
