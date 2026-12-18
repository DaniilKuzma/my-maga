"""The guards focus and boundaries of the second review (PLAN_SECOND_REVIEW.md, Задача 11; research/method.md §21;
nir4/detectors/focus.py, nir4/detectors/boundaries.py) and the guard case (PLAN_NIR4_FINISH.md, Задача 1; research/
method.md §22; nir4/detectors/case.py).

The synthetic cases of SECOND_REVIEW.md §6, §7, §9 on the parser of the generator: every guard fires on its case, the
same sentences without the particle, the quotation marks or the dash and the harmless layouts do not fire it (the
decisions of the user 12.10.2026: the plain start of a sentence is not a local start; case_ambiguity — the order of
subject, object and predicate). apply(): ALLOW → DEFER, the decision of the generator kept. Rule 10 of the plan: the
new choices of generator.guards do not change the normalized settings nor settings_sha256 of any saved settings file.
The guard case on hand-made sentences whose text after the move the casing rule of the core makes (move_with_map, the
pymorphy3 dictionary): the four codes, the negative controls (a dictionary word without a name reading and a PROPN of
the dictionary leave the start — silent), the clarification of method.md §22.6; the explanations of every code.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import unittest

from nir4 import detectors, pipeline, settings
from nir4.detectors import Context, boundaries, case, focus, object_fronting, verb_final

ROOT = Path(__file__).resolve().parents[1]
HAS_NATASHA = importlib.util.find_spec("natasha") is not None
GUARDS = ("focus", "boundaries")
OF_REVIEWS = ("focus", "boundaries", "case", "verb_final", "object_fronting")  # the guards of the reviews, §23, §24.18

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
        self.assertEqual(list(detectors.detectors())[-5:], list(OF_REVIEWS))
        self.assertEqual(settings.DETECTORS, tuple(detectors.detectors()))
        self.assertEqual(tuple(m.NAME for m in detectors.modules()), settings.DETECTORS)
        self.assertEqual((focus.NAME, boundaries.NAME, case.NAME, verb_final.NAME, object_fronting.NAME), OF_REVIEWS)

    def test_every_code_is_explained(self):
        """PLAN_NIR4_FINISH.md, Задача 1: guard_explanation knew only the codes of the three detectors of semester 4 and
        raised StopIteration on a code of focus or boundaries, so the stage test with these guards failed."""
        for module in detectors.modules():
            for code in module.CODES:
                with self.subTest(code=code):
                    text = pipeline.guard_explanation(code)
                    self.assertIn(module.NAME, text)
                    self.assertIn(code, text)
        self.assertEqual(pipeline.guard_explanation("host_event_noun"),
                         "Детектор риска predicate_attachment (research/method.md §18): host_event_noun; ход отложен "
                         "опцией generator.guards")
        candidates = [{"decision": {"status": "DEFER", "reason_codes": ["focus_neighbor", "case_propn_unknown"]}}]
        self.assertEqual(pipeline.record_decision(candidates)["explanations"],
                         [pipeline.guard_message("focus", "focus_neighbor"),
                          pipeline.guard_message("case", "case_propn_unknown")])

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


def cased(spec, group, destination):
    """A hand-made sentence spec [(word, pos, rel, head (1-based, 0 — root))] and the move of the tokens `group` (1-based)
    before the token `destination`: (parsed, move) with the text after the move and the character map that the casing
    rule of the core makes (scripts/audit_sberquad.py::move_with_map, research/method.md §17)."""
    from nir1.generator import compact_mapping
    from scripts.audit_sberquad import move_with_map
    tokens, text = [], ""
    for i, (word, pos, rel, head) in enumerate(spec, 1):
        if text and word != ".":
            text += " "
        tokens.append({"id": f"1_{i}", "text": word, "start": len(text), "stop": len(text) + len(word), "pos": pos,
                       "feats": {}, "head_id": f"1_{head}", "rel": rel})
        text += word
    parsed = {"tokens": tokens, "sentences": [{"start": 0, "stop": len(text), "text": text,
                                               "token_ids": [t["id"] for t in tokens]}]}
    members = [tokens[i - 1] for i in group]
    start, end, offset = members[0]["start"], members[-1]["stop"], tokens[destination - 1]["start"]
    changed, positions, _ = move_with_map(text, start, end, offset, 0, tokens)
    move = {"family": "time_group_move", "position": "sentence_start", "sentence_index": 0, "move_id": "m",
            "group": {"token_ids": [t["id"] for t in members], "head_id": members[-1]["id"],
                      "parent_id": members[-1]["head_id"], "start": start, "end": end},
            "destination_original_offset": offset, "context": changed, "character_map": compact_mapping(positions),
            "decision": {"status": "ALLOW", "reason_codes": []}, "profile_status": "ALLOW"}
    return parsed, move


def time_first(subject, pos):
    """«<subject> открылся в 1990 году.» with the time group moved to the start of the sentence."""
    return cased([(subject, pos, "nsubj", 2), ("открылся", "VERB", "root", 0), ("в", "ADP", "case", 5),
                  ("1990", "ADJ", "amod", 5), ("году", "NOUN", "obl", 2), (".", "PUNCT", "punct", 2)], [3, 4, 5], 1)


class CaseGuardTest(unittest.TestCase):
    """The guard case (research/method.md §22) on hand-made parses; the dictionary is that of pymorphy3."""

    def codes(self, parsed, move):
        return case.check(Context(parsed, parsed, move))

    def test_the_four_codes(self):
        cases = [
            ("Блумзберри-Холл", "PROPN", ["case_propn_unknown"]),  # a compound PROPN, one part outside the dictionary
            ("Кнутсдоттир", "NOUN", ["case_name_unknown"]),  # a name outside the dictionary, lowered by §17
            ("Роза", "NOUN", ["case_name_ambiguous"]),  # a common noun with a name reading
            ("Вера", "NOUN", ["case_name_ambiguous"]),
        ]
        for word, pos, expected in cases:
            with self.subTest(word=word):
                parsed, move = time_first(word, pos)
                self.assertTrue(move["context"].startswith("В 1990 году "), move["context"])
                self.assertEqual(self.codes(parsed, move), expected)
        # «А» tagged PROPN keeps its capital inside the sentence (§17, п. 1: a single letter as before)
        parsed, move = cased([("А", "PROPN", "cc", 3), ("Иван", "PROPN", "nsubj", 3), ("приехал", "VERB", "root", 0),
                              ("в", "ADP", "case", 6), ("1990", "ADJ", "amod", 6), ("году", "NOUN", "obl", 3),
                              (".", "PUNCT", "punct", 3)], [4, 5, 6], 1)
        self.assertEqual(move["context"], "В 1990 году А Иван приехал.")
        self.assertEqual(self.codes(parsed, move), ["case_single_letter"])

    def test_negative_controls(self):
        for word, pos in (("Город", "NOUN"), ("Москва", "PROPN"), ("Ростов-на-Дону", "PROPN"), ("КВТЗ", "NOUN")):
            with self.subTest(word=word):  # dictionary words; a PROPN of the dictionary; an acronym §17 keeps
                parsed, move = time_first(word, pos)
                self.assertEqual(self.codes(parsed, move), [])
        # «А» as a conjunction is lowered; «В» as a preposition: no name reading counts (method.md §22.6)
        parsed, move = cased([("А", "CCONJ", "cc", 3), ("Иван", "PROPN", "nsubj", 3), ("приехал", "VERB", "root", 0),
                              ("в", "ADP", "case", 6), ("1990", "ADJ", "amod", 6), ("году", "NOUN", "obl", 3),
                              (".", "PUNCT", "punct", 3)], [4, 5, 6], 1)
        self.assertEqual(move["context"], "В 1990 году а Иван приехал.")
        self.assertEqual(self.codes(parsed, move), [])
        parsed, move = cased([("В", "ADP", "case", 3), ("1990", "ADJ", "amod", 3), ("году", "NOUN", "obl", 5),
                              ("Кнутсдоттир", "PROPN", "nsubj", 5), ("приехала", "VERB", "root", 0),
                              (".", "PUNCT", "punct", 5)], [4], 1)
        self.assertEqual(move["context"], "Кнутсдоттир в 1990 году приехала.")
        self.assertEqual(self.codes(parsed, move), [])
        self.assertTrue(case.name_reading("В") and case.name_reading("По"))  # an initial; Surn

    def test_the_word_stays_first(self):
        parsed, move = cased([("Кнутсдоттир", "NOUN", "nsubj", 2), ("приехала", "VERB", "root", 0),
                              ("в", "ADP", "case", 5), ("1990", "ADJ", "amod", 5), ("году", "NOUN", "obl", 2),
                              (".", "PUNCT", "punct", 2)], [3, 4, 5], 2)
        self.assertEqual(move["context"], "Кнутсдоттир в 1990 году приехала.")
        self.assertEqual(self.codes(parsed, move), [])

    def test_definitions(self):
        from nir1.generator import SAFE_LOWERCASE_POS
        self.assertEqual(case.SERVICE, SAFE_LOWERCASE_POS)
        self.assertTrue(case.outside_dictionary("Блумзберри-Холл"))  # «блумзберри» is not known
        self.assertFalse(case.outside_dictionary("Ростов-на-Дону"))
        self.assertTrue(case.outside_dictionary("Кнутсдоттир"))
        self.assertEqual(case.CODES, ("case_propn_unknown", "case_name_unknown", "case_name_ambiguous",
                                      "case_single_letter"))

    def test_apply_allow_to_defer(self):
        parsed, move = time_first("Блумзберри-Холл", "PROPN")
        row = {"context": parsed["sentences"][0]["text"]}
        detectors.apply([move], row, FakeParse(parsed), FakeParse(parsed), ["case"])
        self.assertEqual((move["guard_status_before"], move["profile_status"]), ("ALLOW", "DEFER"))
        self.assertEqual(move["guard_checks"], {"case": ["case_propn_unknown"]})
        self.assertEqual(move["decision"]["status"], "ALLOW")

    def test_settings(self):
        """The choice "case" of generator.guards; the default stays without guards (PLAN_NIR4_FINISH.md, rule 7)."""
        value = json.loads((ROOT / "nir4/data/demo_settings.json").read_text(encoding="utf-8"))
        value["generator"] = {**value.get("generator", {}), "guards": ["case", "focus"]}
        self.assertEqual(settings.normalize(value)["generator"]["guards"], ["focus", "case"])
        self.assertEqual(settings.DEFAULTS["generator"]["guards"], [])


def argument_move(spec, group, destination):
    """cased() for argument_group_move: the subject or the object `group` moved before the token `destination`."""
    parsed, move = cased(spec, group, destination)
    move.update(family="argument_group_move", position="clause_start")
    return parsed, move


class VerbFinalGuardTest(unittest.TestCase):
    """The guard verb_final (research/method.md §23) on hand-made parses: the argument moved left over its verb, the
    verb last in its part."""

    def codes(self, parsed, move):
        return verb_final.check(Context(parsed, parsed, move))

    def test_fires_when_the_verb_ends_its_part(self):
        # «Удобрение сжигает листья.» -> «Удобрение листья сжигает.»
        parsed, move = argument_move([("Удобрение", "NOUN", "nsubj", 2), ("сжигает", "VERB", "root", 0),
                                      ("листья", "NOUN", "obj", 2), (".", "PUNCT", "punct", 2)], [3], 2)
        self.assertEqual(move["context"], "Удобрение листья сжигает.")
        self.assertEqual(self.codes(parsed, move), ["verb_final_argument"])
        # inside a relative clause, before a comma: «…, которая листья сжигает, …»
        parsed, move = argument_move([("Это", "PRON", "nsubj", 2), ("моча", "NOUN", "root", 0), (",", "PUNCT", "punct", 5),
                                      ("которая", "PRON", "nsubj", 5), ("сжигает", "VERB", "acl:relcl", 2),
                                      ("листья", "NOUN", "obj", 5), (",", "PUNCT", "punct", 5),
                                      ("увы", "INTJ", "discourse", 2), (".", "PUNCT", "punct", 2)], [6], 5)
        self.assertIn("которая листья сжигает ,", move["context"])  # the hand-made text keeps a space before commas
        self.assertEqual(self.codes(parsed, move), ["verb_final_argument"])

    def test_silent(self):
        # the verb is not last: «Удобрение листья сжигает летом.»
        parsed, move = argument_move([("Удобрение", "NOUN", "nsubj", 2), ("сжигает", "VERB", "root", 0),
                                      ("листья", "NOUN", "obj", 2), ("летом", "NOUN", "obl", 2),
                                      (".", "PUNCT", "punct", 2)], [3], 2)
        self.assertEqual(move["context"], "Удобрение листья сжигает летом.")
        self.assertEqual(self.codes(parsed, move), [])
        # the group stood before its verb already: «Листья удобрение сжигает.» -> «Удобрение листья сжигает.»
        parsed, move = argument_move([("Листья", "NOUN", "obj", 3), ("удобрение", "NOUN", "nsubj", 3),
                                      ("сжигает", "VERB", "root", 0), (".", "PUNCT", "punct", 3)], [2], 1)
        self.assertEqual(move["context"], "Удобрение листья сжигает.")
        self.assertEqual(self.codes(parsed, move), [])
        # another family with the same layout
        parsed, move = argument_move([("Удобрение", "NOUN", "nsubj", 2), ("сжигает", "VERB", "root", 0),
                                      ("листья", "NOUN", "obj", 2), (".", "PUNCT", "punct", 2)], [3], 2)
        move["family"] = "time_group_move"
        self.assertEqual(self.codes(parsed, move), [])

    def test_apply_allow_to_defer(self):
        parsed, move = argument_move([("Удобрение", "NOUN", "nsubj", 2), ("сжигает", "VERB", "root", 0),
                                      ("листья", "NOUN", "obj", 2), (".", "PUNCT", "punct", 2)], [3], 2)
        row = {"context": parsed["sentences"][0]["text"]}
        detectors.apply([move], row, FakeParse(parsed), FakeParse(parsed), ["verb_final"])
        self.assertEqual((move["guard_status_before"], move["profile_status"]), ("ALLOW", "DEFER"))
        self.assertEqual(move["guard_checks"], {"verb_final": ["verb_final_argument"]})
        self.assertEqual(move["decision"]["status"], "ALLOW")
        self.assertIn("§23", pipeline.guard_explanation("verb_final_argument"))

    def test_settings(self):
        value = json.loads((ROOT / "nir4/data/demo_settings.json").read_text(encoding="utf-8"))
        value["generator"] = {**value.get("generator", {}), "guards": ["verb_final", "focus"]}
        self.assertEqual(settings.normalize(value)["generator"]["guards"], ["focus", "verb_final"])
        self.assertEqual(settings.DEFAULTS["generator"]["guards"], [])


class ObjectFrontingGuardTest(unittest.TestCase):
    """The guard object_fronting (research/method.md §24.18) on hand-made parses: the direct object moved left over its
    verb, wherever the verb ends."""

    def codes(self, parsed, move):
        return object_fronting.check(Context(parsed, parsed, move))

    def test_fires_on_the_object_moved_over_its_verb(self):
        # «Удобрение сжигает листья.» -> «Удобрение листья сжигает.»: the verb last — verb_final fires too
        parsed, move = argument_move([("Удобрение", "NOUN", "nsubj", 2), ("сжигает", "VERB", "root", 0),
                                      ("листья", "NOUN", "obj", 2), (".", "PUNCT", "punct", 2)], [3], 2)
        self.assertEqual(self.codes(parsed, move), ["object_before_verb"])
        self.assertEqual(verb_final.check(Context(parsed, parsed, move)), ["verb_final_argument"])
        # the verb is not last: «Удобрение листья сжигает летом.» — verb_final is silent, object_fronting fires
        parsed, move = argument_move([("Удобрение", "NOUN", "nsubj", 2), ("сжигает", "VERB", "root", 0),
                                      ("листья", "NOUN", "obj", 2), ("летом", "NOUN", "obl", 2),
                                      (".", "PUNCT", "punct", 2)], [3], 2)
        self.assertEqual(move["context"], "Удобрение листья сжигает летом.")
        self.assertEqual(self.codes(parsed, move), ["object_before_verb"])
        self.assertEqual(verb_final.check(Context(parsed, parsed, move)), [])
        # to the start of the sentence: «Листья удобрение сжигает летом.»
        parsed, move = argument_move([("Удобрение", "NOUN", "nsubj", 2), ("сжигает", "VERB", "root", 0),
                                      ("листья", "NOUN", "obj", 2), ("летом", "NOUN", "obl", 2),
                                      (".", "PUNCT", "punct", 2)], [3], 1)
        self.assertEqual(self.codes(parsed, move), ["object_before_verb"])

    def test_negative_controls(self):
        # the subject moved left over its verb: «Летом сжигает удобрение листья.» -> not an object
        parsed, move = argument_move([("Летом", "NOUN", "obl", 2), ("сжигает", "VERB", "root", 0),
                                      ("удобрение", "NOUN", "nsubj", 2), ("листья", "NOUN", "obj", 2),
                                      (".", "PUNCT", "punct", 2)], [3], 2)
        self.assertEqual(self.codes(parsed, move), [])
        # the object stood before its verb already: «Листья удобрение сжигает.» -> «Удобрение листья сжигает.»
        parsed, move = argument_move([("Листья", "NOUN", "obj", 3), ("удобрение", "NOUN", "nsubj", 3),
                                      ("сжигает", "VERB", "root", 0), (".", "PUNCT", "punct", 3)], [2], 1)
        self.assertEqual(self.codes(parsed, move), [])
        # the object moved to the right, after its verb: no fronting
        parsed, move = argument_move([("Листья", "NOUN", "obj", 3), ("удобрение", "NOUN", "nsubj", 3),
                                      ("сжигает", "VERB", "root", 0), ("летом", "NOUN", "obl", 3),
                                      (".", "PUNCT", "punct", 3)], [1], 4)
        self.assertEqual(self.codes(parsed, move), [])
        # another family with the same layout
        parsed, move = argument_move([("Удобрение", "NOUN", "nsubj", 2), ("сжигает", "VERB", "root", 0),
                                      ("листья", "NOUN", "obj", 2), (".", "PUNCT", "punct", 2)], [3], 2)
        move["family"] = "time_group_move"
        self.assertEqual(self.codes(parsed, move), [])

    def test_apply_allow_to_defer(self):
        parsed, move = argument_move([("Удобрение", "NOUN", "nsubj", 2), ("сжигает", "VERB", "root", 0),
                                      ("листья", "NOUN", "obj", 2), ("летом", "NOUN", "obl", 2),
                                      (".", "PUNCT", "punct", 2)], [3], 2)
        row = {"context": parsed["sentences"][0]["text"]}
        detectors.apply([move], row, FakeParse(parsed), FakeParse(parsed), ["object_fronting"])
        self.assertEqual((move["guard_status_before"], move["profile_status"]), ("ALLOW", "DEFER"))
        self.assertEqual(move["guard_checks"], {"object_fronting": ["object_before_verb"]})
        self.assertEqual(move["decision"]["status"], "ALLOW")
        self.assertIn("§24.18", pipeline.guard_explanation("object_before_verb"))

    def test_settings(self):
        value = json.loads((ROOT / "nir4/data/demo_settings.json").read_text(encoding="utf-8"))
        value["generator"] = {**value.get("generator", {}), "guards": ["object_fronting", "verb_final"]}
        self.assertEqual(settings.normalize(value)["generator"]["guards"], ["verb_final", "object_fronting"])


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
