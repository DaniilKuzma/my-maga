"""Risk detectors of semester 4 (PLAN_NIR4.md, задачи 10–12; nir4/detectors/, scripts/nir4_detectors.py;
research/method.md §18).

Detector A (predicate_attachment, Задача 10) and detector B (group_integrity, Задача 11): every code on hand-made
parses, the cases where it must not fire, apply() after the profile (ALLOW → DEFER, DEFER and REJECT kept, codes on
every move, the generator's decision kept), sentences on the real parsers, the codes of the modules against the tables
of method.md §18.3–18.4, and the saved dev counters and reproduction against the code and the records.
"""
import copy
import importlib.util
import json
import re
import unittest

from nir4 import detectors
from nir4.detectors import Context, coordination as cd, group_integrity as gi, predicate_attachment as pa
from nir4.pipeline import code_hashes
from scripts import nir4_detectors as script
from scripts.audit_sberquad import digest
from tests import needs

HAS_PARSERS = (importlib.util.find_spec("natasha") is not None
               and importlib.util.find_spec("ufal") is not None)
SEMESTER_4 = ("predicate_attachment", "group_integrity", "coordination")  # the detectors of semester 4
NO_SPACE_BEFORE = {".", ",", "!", "?", "…"}


def sentence(spec, second_heads=None):
    """spec: (text, pos, rel, head (1-based, 0 — root), feats); second_heads: {token: head} of the second parser
    (0 — its root). Returns the text, the first parse and the second parse of one sentence."""
    tokens, text = [], ""
    for i, (word, pos, rel, head, feats) in enumerate(spec, 1):
        if text and word not in NO_SPACE_BEFORE:
            text += " "
        start = len(text)
        text += word
        tokens.append({"id": f"1_{i}", "text": word, "start": start, "stop": len(text), "pos": pos,
                       "feats": dict(feats or {}), "head_id": f"1_{head}", "rel": rel})
    parsed = {"tokens": tokens, "sentences": [{"start": 0, "stop": len(text), "text": text,
                                               "token_ids": [t["id"] for t in tokens]}]}
    secondary = copy.deepcopy(parsed)
    for i, head in (second_heads or {}).items():
        secondary["tokens"][i - 1]["head_id"] = f"1_{head}" if head else "UDPIPE_ROOT"
    return text, parsed, secondary


def move(parsed, family, group, head, parent, destination, position="sentence_start", layout=None):
    """A move of sentence 0: group — 1-based token numbers; destination — the number of the token before which G
    is inserted (its start), or an offset given as {"offset": n}."""
    tokens = parsed["tokens"]
    ids = [tokens[i - 1]["id"] for i in group]
    offset = destination["offset"] if isinstance(destination, dict) else tokens[destination - 1]["start"]
    result = {"family": family, "position": position, "sentence_index": 0, "move_id": f"m-{family}-{offset}",
              "group": {"token_ids": ids, "head_id": tokens[head - 1]["id"], "parent_id": tokens[parent - 1]["id"],
                        "start": tokens[group[0] - 1]["start"], "end": tokens[group[-1] - 1]["stop"]},
              "destination_original_offset": offset, "decision": {"status": "ALLOW", "reason_codes": []},
              "profile_status": "ALLOW"}
    if layout:
        result["family_check"] = {"layout": layout, "hard_reasons": [], "risk_reasons": []}
    return result


def codes(parsed, secondary, m):
    return pa.check(Context(parsed, secondary, m))


FIN = {"VerbForm": "Fin"}
INF = {"VerbForm": "Inf"}
# «Он решил построить дом в 2010 году.» — the second parser attaches «году» to «дом» (an infinitive and its object).
BUILD = [("Он", "PRON", "nsubj", 2, None), ("решил", "VERB", "root", 0, FIN), ("построить", "VERB", "xcomp", 2, INF),
         ("дом", "NOUN", "obj", 3, {"Case": "Acc"}), ("в", "ADP", "case", 7, None), ("2010", "ADJ", "amod", 7, None),
         ("году", "NOUN", "obl", 3, {"Case": "Loc"}), (".", "PUNCT", "punct", 2, None)]
# «Соединение трёх планет в 1345 году считалось причиной.» — the time group right after a verbal noun.
CONJUNCTION = [("Соединение", "NOUN", "nsubj", 7, {"Case": "Nom"}), ("трёх", "NUM", "nummod", 3, None),
               ("планет", "NOUN", "nmod", 1, {"Case": "Gen"}), ("в", "ADP", "case", 6, None),
               ("1345", "ADJ", "amod", 6, None), ("году", "NOUN", "obl", 7, {"Case": "Loc"}),
               ("считалось", "VERB", "root", 0, FIN), ("причиной", "NOUN", "xcomp", 7, {"Case": "Ins"}),
               (".", "PUNCT", "punct", 7, None)]


class PredicateAttachmentTest(unittest.TestCase):
    def test_second_parser_host_of_the_moved_adverbial(self):
        _, parsed, secondary = sentence(BUILD, {7: 4})
        m = move(parsed, "time_group_move", [5, 6, 7], 7, 3, 3, "clause_start")
        self.assertEqual(codes(parsed, secondary, m), ["host_second_parser"])
        _, parsed, agree = sentence(BUILD)
        self.assertEqual(codes(parsed, agree, m), [])
        _, parsed, root = sentence(BUILD, {7: 0})  # the root of the second tree is not a token of sigma
        self.assertEqual(codes(parsed, root, m), [])

    def test_second_parser_host_in_the_predicate_block_is_not_another_word(self):
        spec = [("Он", "PRON", "nsubj", 3, None), ("будет", "AUX", "aux", 3, FIN), ("строить", "VERB", "root", 0, INF),
                ("дом", "NOUN", "obj", 3, {"Case": "Acc"}), ("в", "ADP", "case", 7, None),
                ("2010", "ADJ", "amod", 7, None), ("году", "NOUN", "obl", 3, {"Case": "Loc"}),
                (".", "PUNCT", "punct", 3, None)]
        _, parsed, secondary = sentence(spec, {7: 2})
        m = move(parsed, "time_group_move", [5, 6, 7], 7, 3, 1)
        self.assertEqual(codes(parsed, secondary, m), [])

    def test_argument_move_leaves_an_adverbial_the_second_parser_puts_into_it(self):
        _, parsed, secondary = sentence(BUILD, {7: 4})
        m = move(parsed, "argument_group_move", [4], 4, 3, 3, "clause_start")
        self.assertEqual(codes(parsed, secondary, m), ["host_second_parser"])
        _, parsed, agree = sentence(BUILD)
        self.assertEqual(codes(parsed, agree, m), [])
        # no adverbial right after the moved argument: the host conditions are not checked
        subject = move(parsed, "argument_group_move", [1], 1, 2, {"offset": 0})
        self.assertIsNone(pa.adverbial(Context(parsed, secondary, subject)))
        self.assertEqual(codes(parsed, secondary, subject), [])

    def test_verbal_noun_up_the_chain_from_the_left_word(self):
        _, parsed, secondary = sentence(CONJUNCTION)
        m = move(parsed, "time_group_move", [4, 5, 6], 6, 7, 8, "after_predicate_block")
        self.assertEqual(codes(parsed, secondary, m), ["host_event_noun"])
        plain = [("Карта",) + CONJUNCTION[0][1:]] + CONJUNCTION[1:]
        _, parsed, secondary = sentence(plain)
        self.assertEqual(codes(parsed, secondary, m), [])

    def test_argument_move_with_a_verbal_noun_and_its_adverbial(self):
        # «Учёные обвинили соединение планет в 1345 году.»: the argument moves, the adverbial stays
        spec = [("Учёные", "NOUN", "nsubj", 2, {"Case": "Nom"}), ("обвинили", "VERB", "root", 0, FIN),
                ("соединение", "NOUN", "obj", 2, {"Case": "Acc"}), ("планет", "NOUN", "nmod", 3, {"Case": "Gen"}),
                ("в", "ADP", "case", 7, None), ("1345", "ADJ", "amod", 7, None),
                ("году", "NOUN", "obl", 2, {"Case": "Loc"}), (".", "PUNCT", "punct", 2, None)]
        _, parsed, secondary = sentence(spec)
        m = move(parsed, "argument_group_move", [3, 4], 3, 2, 1)
        self.assertEqual(codes(parsed, secondary, m), ["host_event_noun"])

    def test_argument_move_no_x_after_a_sign_and_no_particle_x(self):
        """method.md §18.6 (second review, Задача 12; SECOND_REVIEW.md §9): a sign right after last(G) — no X, even when
        the parser hangs the comma on the adverbial; a particle or a member of B(p) is not X."""
        # «Учёные обвинили соединение планет, несомненно, в 1345 году.»: the comma belongs to «несомненно» by the parse
        spec = [("Учёные", "NOUN", "nsubj", 2, {"Case": "Nom"}), ("обвинили", "VERB", "root", 0, FIN),
                ("соединение", "NOUN", "obj", 2, {"Case": "Acc"}), ("планет", "NOUN", "nmod", 3, {"Case": "Gen"}),
                (",", "PUNCT", "punct", 6, None), ("несомненно", "ADV", "advmod", 2, None),
                (",", "PUNCT", "punct", 6, None), ("в", "ADP", "case", 10, None), ("1345", "ADJ", "amod", 10, None),
                ("году", "NOUN", "obl", 2, {"Case": "Loc"}), (".", "PUNCT", "punct", 2, None)]
        _, parsed, secondary = sentence(spec, {6: 3})
        m = move(parsed, "argument_group_move", [3, 4], 3, 2, 1)
        self.assertIsNone(pa.adverbial(Context(parsed, secondary, m)))
        self.assertEqual(codes(parsed, secondary, m), [])
        # «Учёные обвинили соединение планет не в 1345 году.»: «не» (PART, B(p)) right after the group is not X
        spec = [("Учёные", "NOUN", "nsubj", 2, {"Case": "Nom"}), ("обвинили", "VERB", "root", 0, FIN),
                ("соединение", "NOUN", "obj", 2, {"Case": "Acc"}), ("планет", "NOUN", "nmod", 3, {"Case": "Gen"}),
                ("не", "PART", "advmod", 2, None), ("в", "ADP", "case", 8, None), ("1345", "ADJ", "amod", 8, None),
                ("году", "NOUN", "obl", 2, {"Case": "Loc"}), (".", "PUNCT", "punct", 2, None)]
        _, parsed, secondary = sentence(spec, {5: 3})
        m = move(parsed, "argument_group_move", [3, 4], 3, 2, 1)
        self.assertIsNone(pa.adverbial(Context(parsed, secondary, m)))

    def test_left_word_punctuation_or_predicate_block_is_no_host(self):
        spec = CONJUNCTION[:3] + [(",", "PUNCT", "punct", 6, None)] + CONJUNCTION[3:]
        spec = [(w, p, r, h + (1 if h > 3 else 0), f) for w, p, r, h, f in spec]
        _, parsed, secondary = sentence(spec)
        m = move(parsed, "time_group_move", [5, 6, 7], 7, 8, 9, "after_predicate_block")
        self.assertEqual(codes(parsed, secondary, m), [])
        # right after the predicate: L is p itself
        spec = [("Это", "PRON", "nsubj", 2, None), ("считалось", "VERB", "root", 0, FIN), ("в", "ADP", "case", 5, None),
                ("1345", "ADJ", "amod", 5, None), ("году", "NOUN", "obl", 2, {"Case": "Loc"}),
                ("причиной", "NOUN", "xcomp", 2, {"Case": "Ins"}), (".", "PUNCT", "punct", 2, None)]
        _, parsed, secondary = sentence(spec)
        m = move(parsed, "time_group_move", [3, 4, 5], 5, 2, 1)
        self.assertEqual(codes(parsed, secondary, m), [])

    def test_nonfinite_form_up_the_chain(self):
        # «Художники, приехавшие из Италии в 1821 году, работали.» parsed with «году» at «работали»
        spec = [("Художники", "NOUN", "nsubj", 10, {"Case": "Nom"}), (",", "PUNCT", "punct", 3, None),
                ("приехавшие", "VERB", "acl", 1, {"VerbForm": "Part"}), ("из", "ADP", "case", 5, None),
                ("Италии", "PROPN", "obl", 3, {"Case": "Gen"}), ("в", "ADP", "case", 8, None),
                ("1821", "ADJ", "amod", 8, None), ("году", "NOUN", "obl", 10, {"Case": "Loc"}),
                (",", "PUNCT", "punct", 3, None), ("работали", "VERB", "root", 0, FIN), (".", "PUNCT", "punct", 10, None)]
        _, parsed, secondary = sentence(spec)
        m = move(parsed, "time_group_move", [6, 7, 8], 8, 10, {"offset": 0})
        self.assertEqual(codes(parsed, secondary, m), ["host_nonfinite"])

    def test_clause_swap_with_a_nonfinite_form_in_the_main_part(self):
        spec = [("Увеличить", "VERB", "csubj", 3, INF), ("производство", "NOUN", "obj", 1, {"Case": "Acc"}),
                ("невозможно", "ADJ", "root", 0, None), (",", "PUNCT", "punct", 7, None),
                ("хотя", "SCONJ", "mark", 7, None), ("цена", "NOUN", "nsubj", 7, {"Case": "Nom"}),
                ("растёт", "VERB", "advcl", 3, FIN), (".", "PUNCT", "punct", 3, None)]
        _, parsed, secondary = sentence(spec)
        m = move(parsed, "adverbial_clause_swap", [5, 6, 7], 7, 3, {"offset": 0}, "clause_swap", "clause_last")
        context = Context(parsed, secondary, m)
        self.assertEqual([t["text"] for t in context.main()], ["Увеличить", "производство", "невозможно"])
        self.assertEqual(pa.check(context), ["host_nonfinite"])
        finite = [("Производство",) + ("NOUN", "nsubj", 3, {"Case": "Nom"})] + spec[1:]
        finite[1] = ("растёт", "VERB", "conj", 1, FIN)
        _, parsed, secondary = sentence(finite)
        self.assertEqual(codes(parsed, secondary, m), [])

    def test_sentence_end_among_the_crossed_tokens(self):
        def spec(before, after):
            return [("Он", "PRON", "nsubj", 2, None), ("ушёл", "VERB", "root", 0, FIN), (before, "NOUN", "obl", 2, None),
                    (".", "PUNCT", "punct", 2, None), (after, "ADV", "advmod", 9, None), ("в", "ADP", "case", 8, None),
                    ("1990", "ADJ", "amod", 8, None), ("году", "NOUN", "obl", 9, {"Case": "Loc"}),
                    ("вернулся", "VERB", "conj", 2, FIN), (".", "PUNCT", "punct", 2, None)]
        for before, after, expected in (("домой", "Потом", ["crosses_sentence_end"]), ("г", "Потом", []),
                                        ("домой", "потом", [])):
            _, parsed, secondary = sentence(spec(before, after))
            m = move(parsed, "time_group_move", [6, 7, 8], 8, 9, {"offset": 0})
            self.assertEqual(codes(parsed, secondary, m), expected, (before, after))
        exclamation = spec("домой", "потом")
        exclamation[3] = ("!", "PUNCT", "punct", 2, None)
        _, parsed, secondary = sentence(exclamation)
        m = move(parsed, "time_group_move", [6, 7, 8], 8, 9, {"offset": 0})
        self.assertEqual(codes(parsed, secondary, m), ["crosses_sentence_end"])
        # the full stop is not crossed when the group moves to the right of it only
        m = move(parsed, "time_group_move", [6, 7, 8], 8, 9, 10, "after_predicate_block")
        self.assertEqual(codes(parsed, secondary, m), [])

    def test_codes_are_the_table_of_method_18_3(self):
        text = (script.ROOT / "research/method.md").read_text(encoding="utf-8")
        section = text[text.index("### 18.3."):text.index("### 18.4.")]
        self.assertEqual(tuple(re.findall(r"^\| `([a-z_]+)` \|", section, re.M)), pa.CODES)


def b_codes(spec, m_args):
    _, parsed, secondary = sentence(spec)
    return gi.check(Context(parsed, secondary, move(parsed, *m_args)))


NOM_PL = {"Case": "Nom", "Number": "Plur"}
# «Многие франкские названия сохранились в языке.»
NAMES = [("Многие", "ADJ", "amod", 3, NOM_PL), ("франкские", "ADJ", "amod", 3, NOM_PL),
         ("названия", "NOUN", "nsubj", 4, NOM_PL), ("сохранились", "VERB", "root", 0, FIN),
         ("в", "ADP", "case", 6, None), ("языке", "NOUN", "obl", 4, {"Case": "Loc", "Number": "Sing"}),
         (".", "PUNCT", "punct", 4, None)]
# «Брюллов жил в Риме с 1836 года по 1849 год.» with the range split by the parse
RANGE = [("Брюллов", "PROPN", "nsubj", 2, {"Case": "Nom"}), ("жил", "VERB", "root", 0, FIN),
         ("в", "ADP", "case", 4, None), ("Риме", "PROPN", "obl", 2, {"Case": "Loc"}),
         ("с", "ADP", "case", 7, None), ("1836", "ADJ", "amod", 7, None), ("года", "NOUN", "obl", 2, {"Case": "Gen"}),
         ("по", "ADP", "case", 10, None), ("1849", "ADJ", "amod", 10, None), ("год", "NOUN", "obl", 2, {"Case": "Acc"}),
         (".", "PUNCT", "punct", 2, None)]


class GroupIntegrityTest(unittest.TestCase):
    def test_insertion_between_an_agreeing_modifier_and_its_noun(self):
        args = ("place_group_move", [5, 6], 6, 4, 3, "clause_start")
        self.assertEqual(b_codes(NAMES, args), ["insertion_inside_phrase"])
        other_case = list(NAMES)
        other_case[2] = ("названия", "NOUN", "nsubj", 4, {"Case": "Acc", "Number": "Plur"})
        self.assertEqual(b_codes(other_case, args), [])
        other_number = list(NAMES)
        other_number[1] = ("франкское", "ADJ", "amod", 3, {"Case": "Nom", "Number": "Sing"})
        self.assertEqual(b_codes(other_number, args), [])
        # before the first modifier: a is the start of sigma, no pair
        self.assertEqual(b_codes(NAMES, ("place_group_move", [5, 6], 6, 4, 1)), [])

    def test_insertion_inside_a_name_and_after_an_initial(self):
        spec = [("Песню", "NOUN", "obj", 2, {"Case": "Acc"}), ("исполнила", "VERB", "root", 0, FIN),
                ("Леди", "PROPN", "nsubj", 2, {"Case": "Nom"}), ("Гага", "PROPN", "flat:name", 3, None),
                ("в", "ADP", "case", 7, None), ("2010", "ADJ", "amod", 7, None), ("году", "NOUN", "obl", 2, {"Case": "Loc"}),
                (".", "PUNCT", "punct", 2, None)]
        self.assertEqual(b_codes(spec, ("time_group_move", [5, 6, 7], 7, 2, 4)), ["insertion_inside_phrase"])
        cases = list(spec)
        cases[3] = ("Гагу", "PROPN", "flat:name", 3, {"Case": "Acc"})
        self.assertEqual(b_codes(cases, ("time_group_move", [5, 6, 7], 7, 2, 4)), [])
        initial = [("Мэр", "NOUN", "nsubj", 5, {"Case": "Nom"}), ("У", "PROPN", "flat:name", 1, None),
                   (".", "PUNCT", "punct", 2, None), ("Бернс", "PROPN", "flat:name", 1, {"Case": "Nom"}),
                   ("ушёл", "VERB", "root", 0, FIN), ("в", "ADP", "case", 7, None),
                   ("1965", "NUM", "obl", 5, None), (".", "PUNCT", "punct", 5, None)]
        self.assertEqual(b_codes(initial, ("time_group_move", [6, 7], 7, 5, 4)), ["insertion_inside_phrase"])
        # a full stop that is not an initial stays punctuation
        sentence_stop = list(initial)
        sentence_stop[1] = ("Уэльса", "PROPN", "flat:name", 1, {"Case": "Gen"})
        self.assertEqual(b_codes(sentence_stop, ("time_group_move", [6, 7], 7, 5, 4)), [])

    def test_the_capital_of_the_first_word_is_positional_for_a_and_b(self):
        # method.md §18.4, point 2, with the refinement of §18.6 (06.10.2026): the first word of sigma is neither a
        # nor b of a name
        spec = [("Затем", "ADV", "advmod", 3, None), ("Ривер", "PROPN", "nsubj", 3, {"Case": "Nom"}),
                ("уступил", "VERB", "root", 0, FIN), (".", "PUNCT", "punct", 3, None)]
        self.assertEqual(b_codes(spec, ("argument_group_move", [2], 2, 3, {"offset": 0})), [])
        _, parsed, secondary = sentence(spec)
        context = Context(parsed, secondary, move(parsed, "argument_group_move", [2], 2, 3, {"offset": 0}))
        self.assertFalse(gi.name(context, parsed["tokens"][0], parsed["tokens"][1]))
        self.assertFalse(gi.name(context, parsed["tokens"][2], parsed["tokens"][0]))
        # a name not at the start of sigma is still a pair
        inside = [("Песню", "NOUN", "obj", 4, {"Case": "Acc"}), ("Леди", "PROPN", "nsubj", 4, {"Case": "Nom"}),
                  ("Гага", "PROPN", "flat:name", 2, None), ("исполнила", "VERB", "root", 0, FIN),
                  (".", "PUNCT", "punct", 4, None)]
        _, parsed, secondary = sentence(inside)
        context = Context(parsed, secondary, move(parsed, "argument_group_move", [1], 1, 4, {"offset": 0}))
        self.assertTrue(gi.name(context, parsed["tokens"][1], parsed["tokens"][2]))

    def test_genitive_preposition_number(self):
        spec = [("Учёный", "NOUN", "nsubj", 2, {"Case": "Nom"}), ("получил", "VERB", "root", 0, FIN),
                ("премию", "NOUN", "obj", 2, {"Case": "Acc"}), ("области", "NOUN", "nmod", 3, {"Case": "Gen"}),
                ("прикладной", "ADJ", "amod", 6, {"Case": "Gen"}), ("математики", "NOUN", "nmod", 4, {"Case": "Gen"}),
                ("в", "ADP", "case", 9, None), ("1950", "ADJ", "amod", 9, None), ("году", "NOUN", "obl", 2, {"Case": "Loc"}),
                (".", "PUNCT", "punct", 2, None)]
        time = ("time_group_move", [7, 8, 9], 9, 2)
        self.assertEqual(b_codes(spec, time + (5, "after_predicate_block")), ["insertion_inside_phrase"])  # genitive
        self.assertEqual(b_codes(spec, time + (4, "after_predicate_block")), ["insertion_inside_phrase"])  # genitive
        self.assertEqual(b_codes(spec, time + (3, "after_predicate_block")), [])  # after the verb
        # the genitive is a time word: no pair
        timed = list(spec)
        timed[4] = ("века", "NOUN", "nmod", 4, {"Case": "Gen"})
        self.assertEqual(b_codes(timed, time + (5, "after_predicate_block")), [])
        # right after a preposition; between two numeric tokens
        argument = ("argument_group_move", [3, 4, 5, 6], 3, 2)
        self.assertEqual(b_codes(spec, argument + (8, "clause_start")), ["insertion_inside_phrase"])
        self.assertEqual(b_codes(spec, argument + (9, "clause_start")), ["insertion_inside_phrase"])
        # the argument without its genitive modifier: the boundary cuts the phrase
        self.assertEqual(b_codes(spec, ("argument_group_move", [3], 3, 2, 8, "clause_start")),
                         ["insertion_inside_phrase", "boundary_inside_phrase"])

    def test_boundary_cuts_a_range_and_a_genitive_left_behind(self):
        self.assertEqual(b_codes(RANGE, ("time_group_move", [8, 9, 10], 10, 2, 2, "after_predicate_block")),
                         ["boundary_inside_phrase"])
        self.assertEqual(b_codes(RANGE, ("time_group_move", [5, 6, 7], 7, 2, 2, "after_predicate_block")),
                         ["boundary_inside_phrase"])
        no_range = list(RANGE)
        no_range[7] = ("после", "ADP", "case", 10, None)
        no_range[8] = ("своего", "DET", "det", 10, {"Case": "Gen"})
        no_range[9] = ("отъезда", "NOUN", "obl", 2, {"Case": "Gen"})
        self.assertEqual(b_codes(no_range, ("time_group_move", [5, 6, 7], 7, 2, 2, "after_predicate_block")), [])
        spec = [("Винер", "PROPN", "nsubj", 2, {"Case": "Nom"}), ("получил", "VERB", "root", 0, FIN),
                ("части", "NOUN", "obj", 2, {"Case": "Acc"}), ("математики", "NOUN", "nmod", 2, {"Case": "Gen"}),
                (".", "PUNCT", "punct", 2, None)]
        self.assertEqual(b_codes(spec, ("argument_group_move", [3], 3, 2, {"offset": 0})), ["boundary_inside_phrase"])

    def test_complement_of_a_nonfinite_form_left_behind(self):
        spec = [("Команда", "NOUN", "nsubj", 2, {"Case": "Nom"}), ("получила", "VERB", "root", 0, FIN),
                ("возможность", "NOUN", "obj", 2, {"Case": "Acc"}), ("организовать", "VERB", "acl", 3, INF),
                ("атаку", "NOUN", "obl", 2, {"Case": "Acc"}), (".", "PUNCT", "punct", 2, None)]
        self.assertEqual(b_codes(spec, ("argument_group_move", [3, 4], 3, 2, {"offset": 0})), ["complement_left_behind"])
        nominative = list(spec)
        nominative[4] = ("атака", "NOUN", "obl", 2, {"Case": "Nom"})
        self.assertEqual(b_codes(nominative, ("argument_group_move", [3, 4], 3, 2, {"offset": 0})), [])

    def test_clause_swap_is_not_checked(self):
        self.assertEqual(b_codes(NAMES, ("adverbial_clause_swap", [5, 6], 6, 4, 3, "clause_swap", "clause_last")), [])

    def test_codes_are_the_table_of_method_18_4(self):
        text = (script.ROOT / "research/method.md").read_text(encoding="utf-8")
        section = text[text.index("### 18.4."):text.index("### 18.5.")]
        self.assertEqual(tuple(re.findall(r"^\| `([a-z_]+)` \|", section, re.M)), gi.CODES)


def v_codes(spec, m_args, second_heads=None, second_rels=None):
    _, parsed, secondary = sentence(spec, second_heads)
    for i, rel in (second_rels or {}).items():
        secondary["tokens"][i - 1]["rel"] = rel
    return cd.check(Context(parsed, secondary, move(parsed, *m_args)))


# «Он сжёг и разорил посад.» — a shared object after the second conjunct
BURNT = [("Он", "PRON", "nsubj", 2, None), ("сжёг", "VERB", "root", 0, FIN), ("и", "CCONJ", "cc", 4, None),
         ("разорил", "VERB", "conj", 2, FIN), ("посад", "NOUN", "obj", 4, {"Case": "Acc"}), (".", "PUNCT", "punct", 2, None)]
# «Он прочитал статью и написал отзыв.» — each conjunct has its own object
REVIEW = [("Он", "PRON", "nsubj", 2, None), ("прочитал", "VERB", "root", 0, FIN), ("статью", "NOUN", "obj", 2, {"Case": "Acc"}),
          ("и", "CCONJ", "cc", 5, None), ("написал", "VERB", "conj", 2, FIN), ("отзыв", "NOUN", "obj", 5, {"Case": "Acc"}),
          (".", "PUNCT", "punct", 2, None)]
# «Метод использовался в 1216 году в Перудже.»
METHOD = [("Метод", "NOUN", "nsubj", 2, {"Case": "Nom"}), ("использовался", "VERB", "root", 0, FIN),
          ("в", "ADP", "case", 5, None), ("1216", "ADJ", "amod", 5, None), ("году", "NOUN", "obl", 2, {"Case": "Loc"}),
          ("в", "ADP", "case", 7, None), ("Перудже", "PROPN", "obl", 2, {"Case": "Loc"}), (".", "PUNCT", "punct", 2, None)]


class CoordinationTest(unittest.TestCase):
    def test_conjuncts_and_places(self):
        _, parsed, secondary = sentence(BURNT)
        context = Context(parsed, secondary, move(parsed, "argument_group_move", [5], 5, 4, 4, "clause_start"))
        members = cd.conjuncts(context)
        self.assertEqual([t["text"] for t in members], ["сжёг", "разорил"])
        tokens = parsed["tokens"]
        self.assertEqual([cd.place(members, tokens[i]["start"]) for i in range(5)],
                         ["left", "left", "inside", "inside", "right"])

    def test_scope_changes_when_the_shared_object_goes_between_the_conjuncts(self):
        self.assertEqual(v_codes(BURNT, ("argument_group_move", [5], 5, 4, 4, "clause_start")), ["coordination_scope"])
        # to the left of the whole coordination it stays shared: no code (the first conjunct has no object)
        self.assertEqual(v_codes(BURNT, ("argument_group_move", [5], 5, 4, {"offset": 0})), [])

    def test_crossing_to_a_conjunct_with_its_own_object(self):
        self.assertEqual(v_codes(REVIEW, ("argument_group_move", [6], 6, 5, {"offset": 0})), ["coordination_crossing"])
        # the dependent of the first conjunct between the conjuncts, moved to the left: the place changes
        self.assertEqual(v_codes(REVIEW, ("argument_group_move", [3], 3, 2, {"offset": 0})),
                         ["coordination_scope", "conjunct_group"])  # «статью | и»: a conjunction next to G

    def test_no_coordination_of_predicates(self):
        self.assertEqual(v_codes(METHOD, ("time_group_move", [3, 4, 5], 5, 2, {"offset": 0})), [])

    def test_conjunct_group(self):
        conjunction = METHOD[:5] + [("и", "CCONJ", "cc", 8, None)] + [(w, p, r, h + 1 if h > 5 else h, f)
                                                                     for w, p, r, h, f in METHOD[5:]]
        self.assertEqual(v_codes(conjunction, ("time_group_move", [3, 4, 5], 5, 2, {"offset": 0})), ["conjunct_group"])
        # the second parse makes a token outside G a conjunct of «году»
        self.assertEqual(v_codes(METHOD, ("time_group_move", [3, 4, 5], 5, 2, {"offset": 0}), {7: 5}, {7: "conj"}),
                         ["conjunct_group"])
        # the head of G is itself a conjunct by the second parse
        self.assertEqual(v_codes(METHOD, ("time_group_move", [6, 7], 7, 2, {"offset": 0}), {7: 5}, {7: "conj"}),
                         ["conjunct_group"])

    def test_gapping(self):
        self.assertEqual(v_codes(METHOD, ("time_group_move", [3, 4, 5], 5, 2, {"offset": 0}), None, {7: "orphan"}),
                         ["gapping"])

    def test_clause_swap_is_not_checked(self):
        self.assertEqual(v_codes(BURNT, ("adverbial_clause_swap", [5], 5, 4, 4, "clause_swap", "clause_last")), [])

    def test_codes_are_the_table_of_method_18_5(self):
        text = (script.ROOT / "research/method.md").read_text(encoding="utf-8")
        section = text[text.index("### 18.5."):text.index("### 18.6.")]
        self.assertEqual(tuple(re.findall(r"^\| `([a-z_]+)` \|", section, re.M)), cd.CODES)


class FakeParse:
    def __init__(self, parsed):
        self.parsed = parsed

    def parse(self, text):
        return self.parsed


class ApplyTest(unittest.TestCase):
    def test_allow_becomes_defer_and_nothing_else_changes(self):
        text, parsed, secondary = sentence(CONJUNCTION)
        flagged = move(parsed, "time_group_move", [4, 5, 6], 6, 7, 8, "after_predicate_block")
        clean = move(parsed, "argument_group_move", [8], 8, 7, 1)
        deferred = dict(copy.deepcopy(flagged), profile_status="DEFER", move_id="d")
        rejected = dict(copy.deepcopy(flagged), profile_status="REJECT", move_id="r")
        moves = [flagged, clean, deferred, rejected]
        detectors.apply(moves, {"context": text}, FakeParse(parsed), FakeParse(secondary), ["predicate_attachment"])
        self.assertEqual([m["profile_status"] for m in moves], ["DEFER", "ALLOW", "DEFER", "REJECT"])
        self.assertEqual([m["guard_status_before"] for m in moves], ["ALLOW", "ALLOW", "DEFER", "REJECT"])
        self.assertEqual(flagged["guard_checks"], {"predicate_attachment": ["host_event_noun"]})
        self.assertEqual(rejected["guard_checks"], {"predicate_attachment": ["host_event_noun"]})
        self.assertEqual(clean["guard_checks"], {"predicate_attachment": []})
        self.assertTrue(all(m["decision"]["status"] == "ALLOW" for m in moves))
        self.assertTrue(all(m["guards"] == ["predicate_attachment"] for m in moves))

    def test_unknown_detector_and_other_segmentation(self):
        text, parsed, secondary = sentence(CONJUNCTION)
        with self.assertRaises(ValueError):
            detectors.apply([move(parsed, "time_group_move", [4, 5, 6], 6, 7, 8)], {"context": text},
                            FakeParse(parsed), FakeParse(secondary), ["no_such_detector"])
        other = copy.deepcopy(secondary)
        other["tokens"][0]["stop"] += 1
        with self.assertRaises(ValueError):
            detectors.apply([move(parsed, "time_group_move", [4, 5, 6], 6, 7, 8)], {"context": text},
                            FakeParse(parsed), FakeParse(other), ["predicate_attachment"])

    def test_registry(self):
        # the detectors of semester 4, the guards of the second review (PLAN_SECOND_REVIEW.md, Задача 11) and the guard
        # case (PLAN_NIR4_FINISH.md, Задача 1), the guard verb_final (research/method.md §23) and the guard
        # object_fronting (§24.18)
        self.assertEqual(list(detectors.detectors()), ["predicate_attachment", "group_integrity", "coordination",
                                                       "focus", "boundaries", "case", "verb_final", "object_fronting"])

    def test_several_detectors(self):
        text, parsed, secondary = sentence(NAMES)
        moves = [move(parsed, "place_group_move", [5, 6], 6, 4, 3, "clause_start"),
                 move(parsed, "place_group_move", [5, 6], 6, 4, 1)]
        detectors.apply(moves, {"context": text}, FakeParse(parsed), FakeParse(secondary),
                        ["predicate_attachment", "group_integrity"])
        self.assertEqual([m["profile_status"] for m in moves], ["DEFER", "ALLOW"])
        self.assertEqual(moves[0]["guard_checks"], {"predicate_attachment": [],
                                                    "group_integrity": ["insertion_inside_phrase"]})


@unittest.skipUnless(HAS_PARSERS, "natasha or ufal.udpipe not installed")
@needs.udpipe
class RealParsersTest(unittest.TestCase):
    """Two artificial sentences on the parsers of the generator and of P-strict."""

    @classmethod
    def setUpClass(cls):
        from nir3 import moves as mv, profiles
        cls.mv, cls.profiles = mv, profiles
        cls.parse, cls.second = mv.parser(disk=False), profiles.SecondParser()

    def guarded(self, text, answer, names=("predicate_attachment",)):
        row = {"context": text, "question": "Что?", "answers": {"text": [answer], "answer_start": [text.index(answer)]}}
        result = self.mv.enumerate_moves(row, self.parse)
        self.profiles.apply(result, row, self.parse, "P-strict", self.second)
        detectors.apply(result["moves"], row, self.parse, self.second, list(names))
        return {(m["family"], m["position"], m["group"]["text"]): m for m in result["moves"]}

    def test_verbal_noun(self):
        moves = self.guarded("Соединение трёх планет в 1345 году считалось причиной эпидемии.", "эпидемии")
        m = moves[("time_group_move", "after_predicate_block", "в 1345 году")]
        self.assertEqual((m["guard_status_before"], m["profile_status"]), ("ALLOW", "DEFER"))
        self.assertEqual(m["guard_checks"]["predicate_attachment"], ["host_event_noun"])

    def test_second_parser(self):
        moves = self.guarded("Он решил построить дом в 2010 году.", "дом")
        m = moves[("time_group_move", "clause_start", "в 2010 году")]
        self.assertEqual((m["guard_status_before"], m["profile_status"]), ("ALLOW", "DEFER"))
        self.assertEqual(m["guard_checks"]["predicate_attachment"], ["host_second_parser"])

    def test_coordination(self):
        moves = self.guarded("Он сжёг и разорил посад в 1238 году.", "посад", SEMESTER_4)
        between = moves[("time_group_move", "clause_start", "в 1238 году")]
        self.assertEqual((between["guard_status_before"], between["profile_status"]), ("ALLOW", "DEFER"))
        self.assertEqual(between["guard_checks"], {"predicate_attachment": [], "group_integrity": [],
                                                   "coordination": ["coordination_scope"]})
        after = moves[("time_group_move", "after_predicate_block", "в 1238 году")]
        self.assertEqual((after["guard_status_before"], after["profile_status"]), ("ALLOW", "ALLOW"))


@unittest.skipUnless(HAS_PARSERS, "natasha or ufal.udpipe not installed")
@needs.udpipe
class PipelineOptionTest(unittest.TestCase):
    """generator.guards of the pipeline: the detectors mark the moves of S(D) after the profile (Задача 13)."""

    def test_guarded_enumerator_on_the_demo_corpus(self):
        from nir3 import moves as mv, profiles
        from nir4 import pipeline, registry
        parse, second = mv.parser(disk=False), profiles.SecondParser()
        names = tuple(detectors.detectors())
        plain, guarded = pipeline.guarded_moves("P-strict", second, ()), pipeline.guarded_moves("P-strict", second, names)
        self.assertEqual(guarded.name, "sentence_moves:P-strict+" + "+".join(names))
        seen = 0
        for row in registry.rows_of("demo"):
            a, b = plain(row, parse, None), guarded(row, parse, None)
            self.assertEqual([m["move_id"] for m in a], [m["move_id"] for m in b])
            for x, y in zip(a, b):
                self.assertNotIn("guard_checks", x)
                self.assertEqual(y["guard_status_before"], x["profile_status"])
                fired = any(y["guard_checks"].values())
                expected = "DEFER" if x["profile_status"] == "ALLOW" and fired else x["profile_status"]
                self.assertEqual(y["profile_status"], expected)
                seen += 1
        self.assertGreater(seen, 0)

    def test_engines_load_the_second_parser_for_guards(self):
        from nir4 import pipeline, settings
        base = {"schema": "nir4_settings", "name": "demo", "model": "stub", "corpus": "demo", "device": "cpu",
                "profile": "P-base"}
        self.assertIsNone(pipeline.engines(settings.normalize(base))[1])
        guarded = settings.normalize({**base, "generator": {"guards": ["coordination"]}})
        self.assertIsNotNone(pipeline.engines(guarded)[1])


@unittest.skipUnless(HAS_PARSERS, "natasha or ufal.udpipe not installed")
@needs.udpipe
class TestStageGuardsTest(unittest.TestCase):
    """generator.guards on the stage test (Задача 14): the tests of the generator ALLOW → DEFER as the moves of S(D)."""

    @classmethod
    def setUpClass(cls):
        import tempfile
        from pathlib import Path
        from nir4 import pipeline, settings
        cls.pipeline = pipeline
        cls.temp = tempfile.TemporaryDirectory()
        base = settings.load(script.ROOT / "nir4/data/demo_settings.json")
        cls.plain = {**base, "kind": "single_step"}
        cls.plain = settings.normalize({k: v for k, v in cls.plain.items() if k not in ("output", "prediction_cache")})
        cls.guarded = settings.normalize({**{k: v for k, v in cls.plain.items() if k not in ("output",
                                                                                           "prediction_cache")},
                                          "name": "demo-guards",
                                          "generator": {**cls.plain["generator"], "guards": list(settings.DETECTORS)}})
        root = Path(cls.temp.name)
        pipeline.run_stages(cls.plain, "test", root=root / "plain")
        pipeline.run_stages(cls.guarded, "test", root=root / "guarded")
        cls.plain_dir = root / "plain" / cls.plain["output"]
        cls.guarded_dir = root / "guarded" / cls.guarded["output"]

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def manifest(self, directory):
        return json.loads((directory / "test" / "stage.json").read_text(encoding="utf-8"))

    def test_generator_log_is_guarded(self):
        guarded = script.read_jsonl(self.guarded_dir / "test/guarded/run.jsonl")
        exports = {json.loads(l)["id"] for l in (self.guarded_dir / "test/guarded/run.allowed.jsonl").read_text(
            encoding="utf-8").splitlines() if l.strip()}
        from nir2 import suite
        allowed, demoted = set(), 0
        for record in guarded:
            for candidate in record.get("candidates") or []:
                before, after = candidate["pre_guard_decision"]["status"], candidate["decision"]["status"]
                fired = any(candidate["guard_checks"].values())
                self.assertEqual(after, "DEFER" if before == "ALLOW" and fired else before)
                demoted += before == "ALLOW" and fired
                if after == "ALLOW":
                    allowed.add(suite.export_id(record, candidate))
        self.assertEqual(allowed, exports)
        counts = json.loads((self.guarded_dir / "test/guarded/guards.json").read_text(encoding="utf-8"))["counts"]
        self.assertEqual(counts["allow_to_defer"], demoted)
        self.assertEqual(self.manifest(self.guarded_dir)["counts"]["guards"], counts)

    def test_suite_layers(self):
        plain = json.loads((self.plain_dir / "test/suite.json").read_text(encoding="utf-8"))
        guarded = json.loads((self.guarded_dir / "test/suite.json").read_text(encoding="utf-8"))
        self.assertEqual(plain["tests"], guarded["tests"])  # the same tests, only their layers can change
        self.assertLessEqual(guarded["layers"]["ALLOW"]["tests"], plain["layers"]["ALLOW"]["tests"])
        self.assertEqual(plain["layers"]["ALLOW"]["tests"] + plain["layers"]["DEFER"]["tests"],
                         guarded["layers"]["ALLOW"]["tests"] + guarded["layers"]["DEFER"]["tests"])

    def test_detector_code_only_with_guards(self):
        plain, guarded = self.manifest(self.plain_dir)["code"], self.manifest(self.guarded_dir)["code"]
        self.assertFalse([p for p in plain if p.startswith("nir4/detectors/")])
        self.assertEqual({p: h for p, h in guarded.items() if p.startswith("nir4/detectors/")},
                         code_hashes(script.DETECTOR_CODE))
        self.assertFalse((self.plain_dir / "test/guarded").exists())


class AcceptanceTest(unittest.TestCase):
    """The acceptance of Задача 13 (research/method.md §18.7): one packet, the key, the labels, the reading."""

    @classmethod
    def setUpClass(cls):
        from nir4 import review
        cls.dir = script.ACCEPTANCE
        cls.key = json.loads((cls.dir / "key.json").read_text(encoding="utf-8"))
        cls.labels, cls.missing = review.read_labels(cls.dir)
        cls.document = json.loads((cls.dir / "acceptance.json").read_text(encoding="utf-8"))

    def test_detectors_frozen_since_the_sample(self):
        # the key holds the code of the frame; after the decision (the key opened) a file changes only by a code revision
        # recorded after it, with the current hash (method.md §18.6, second review Задача 11)
        frame = json.loads((script.OUTPUT / "eval.json").read_text(encoding="utf-8"))
        self.assertEqual(self.key["detector_code"],
                         {k: v for k, v in frame["code"].items() if k.startswith("nir4/detectors/")})
        self.assertEqual(script.code_changes(self.key["detector_code"], code_hashes(script.DETECTOR_CODE)), [])

    def test_packet_hides_the_key(self):
        packet = script.read_jsonl(self.dir / "packet.jsonl")
        self.assertEqual(digest((self.dir / "packet.jsonl").read_text(encoding="utf-8")), self.key["packet_sha256"])
        fields = {"item", "question", "gold_before", "gold_after", "answer_sentence_before", "answer_sentence_after",
                  "steps", "context_before", "context_after", "answers_before", "answers_after", "moved_before",
                  "moved_after"}
        for item in packet:
            self.assertEqual(set(item), fields)
            self.assertEqual(len(item["steps"]), 1)
        self.assertEqual([p["item"] for p in packet], [i["item"] for i in self.key["items"]])
        self.assertLessEqual(len(packet), script.LABELS_LIMIT)

    def test_halves_follow_the_rule(self):
        frame = self.key["frame"]
        self.assertEqual((frame["contexts"], frame["fresh_contexts"]), (2468, 2132))
        by_number = {i["item"]: i for i in self.key["items"]}
        for name, halves in self.key["halves"].items():
            for half, numbers in halves.items():
                self.assertLessEqual(len(numbers), script.HALF)
                contexts = [by_number[n]["context_cluster"] for n in numbers]
                self.assertEqual(len(contexts), len(set(contexts)), (name, half))  # one state of a context per half
                for n in numbers:
                    self.assertEqual(bool(by_number[n]["codes"][name]), half == "flagged")
        nir2, nir3 = script.reviewed_contexts()
        self.assertFalse({i["context_cluster"] for i in self.key["items"]} & (nir2 | nir3))

    def test_halves_are_rebuilt_from_the_frame(self):
        needs.require(script.layer_path(script.EVAL).relative_to(needs.ROOT).as_posix())
        document, records, _ = script.eval_frame()
        self.assertEqual(document["records"]["sha256"], self.key["frame"]["records_sha256"])
        halves, frame = script.select_halves(records, tuple(self.key["detectors"]))
        numbers = {i["state_id"]: i["item"] for i in self.key["items"]}
        rebuilt = {n: {h: [numbers[x["state_id"]] for x in halves[n][h]] for h in script.HALVES} for n in halves}
        self.assertEqual(rebuilt, self.key["halves"])
        self.assertEqual(frame["flagged_in_frame"], self.key["frame"]["flagged_in_frame"])

    def test_labels_and_reading(self):
        self.assertFalse(self.missing)
        self.assertEqual(len(self.labels), self.key["new_labels"])
        self.assertTrue(all(l["reviewer"] == "assistant" and l["independent"] is False for l in self.labels.values()))
        marker = json.loads((self.dir / "key_opened.json").read_text(encoding="utf-8"))
        self.assertEqual(marker["labels_sha256"], digest((self.dir / "labels.jsonl").read_bytes()))
        self.assertEqual(script.acceptance_reading(self.key, self.labels), self.document["detectors"])
        self.assertEqual(self.document["key_sha256"], digest((self.dir / "key.json").read_bytes()))
        accepted = [n for n, d in self.document["detectors"].items() if d["accepted"]]
        self.assertEqual(self.document["accepted"], accepted)
        self.assertEqual(self.document["default_profile"], "P-guard" if accepted else "P-strict")

    def test_rule(self):
        for name, d in self.document["detectors"].items():
            main = d["main"]
            rule = (not d["too_few"] and main["flagged"]["share"] >= 0.5 and main["interval"][0] > 0)
            self.assertEqual(d["accepted"], rule, name)


class SavedCountersTest(unittest.TestCase):
    """dev.json and reproduction.json were made by the current code — but for the code revisions after the decision on
    the detectors (method.md §18.6) — and agree with their records."""

    def code(self):
        return code_hashes(["nir4/detectors/*.py", "scripts/nir4_detectors.py"])

    def test_dev(self):
        document = json.loads((script.OUTPUT / "dev.json").read_text(encoding="utf-8"))
        self.assertEqual(script.code_changes(document["code"], self.code()), [])
        self.assertEqual(document["detectors"], list(SEMESTER_4))  # the registry has the guards after them
        self.assertEqual(list(detectors.detectors())[:3], list(SEMESTER_4))
        self.assertEqual(document["corpus_sha256"], digest(script.DEV_FILE.read_bytes()))
        counts = document["counts"]
        self.assertEqual((counts["questions"], counts["layer1_states"]), (773, 590))
        needs.require(script.LAYER.relative_to(needs.ROOT).as_posix())
        self.assertEqual(digest(script.LAYER.read_bytes()), document["records"]["sha256"])
        records = script.read_jsonl(script.LAYER)
        self.assertEqual(script.dev_summary(records, tuple(document["detectors"])), counts)
        # the layer 1 is the ALLOW moves of P-strict: every one of them passed the checks of a state
        allowed = sum(1 for r in records for m in r.get("moves", []) if m["status"] == "ALLOW")
        self.assertEqual(allowed, counts["layer1_states"])

    def test_eval_frame(self):
        # eval.json is pinned by the key of the acceptance sample: its detectors are the frozen ones
        document = json.loads((script.OUTPUT / "eval.json").read_text(encoding="utf-8"))
        key = json.loads((script.ACCEPTANCE / "key.json").read_text(encoding="utf-8"))
        self.assertEqual(digest((script.OUTPUT / "eval.json").read_bytes()), key["frame"]["eval.json"])
        self.assertEqual(script.code_changes({k: v for k, v in document["code"].items()
                                              if k.startswith("nir4/detectors/")}, code_hashes(script.DETECTOR_CODE)), [])
        self.assertEqual(document["corpus_sha256"], digest(script.FRAMES[script.EVAL][1].read_bytes()))
        counts = document["counts"]
        self.assertEqual((counts["questions"], counts["layer1_states"]), (3139, 2678))
        if script.layer_path(script.EVAL).exists():
            self.assertEqual(digest(script.layer_path(script.EVAL).read_bytes()), document["records"]["sha256"])
            self.assertEqual(script.dev_summary(script.read_jsonl(script.layer_path(script.EVAL)),
                                                tuple(document["detectors"])), counts)

    def test_reproduction(self):
        document = json.loads((script.OUTPUT / "reproduction.json").read_text(encoding="utf-8"))
        self.assertEqual(script.code_changes(document["code"], self.code()), [])
        self.assertFalse(document["independent"])
        for path, sha in document["sources"].items():
            self.assertEqual(digest((script.ROOT / path).read_bytes()), sha, path)
        states = script.labelled_states()
        self.assertEqual(len(states), 748)
        counts = script.reproduction_summary(states, document["states"], tuple(document["detectors"]))
        self.assertEqual(counts, document["counts"])
        self.assertEqual((counts["derived"], counts["errors"]), (748, []))
        a = counts["detectors"]["predicate_attachment"]
        self.assertEqual((a["A"]["states"], a["sound"]["states"]), (38, 517))
        b = counts["detectors"]["group_integrity"]
        self.assertEqual((b["B"]["states"], b["sound"]["states"]), (40, 517))
        v = counts["detectors"]["coordination"]
        self.assertEqual((v["V"]["states"], v["sound"]["states"]), (31, 517))



@unittest.skipUnless(HAS_PARSERS, "natasha or ufal.udpipe not installed")
@needs.udpipe
class GuardsKeepTheDetectorsTest(unittest.TestCase):
    """Second review, Задача 11 (decision of the user 12.10.2026): with the guards focus and boundaries in the registry,
    apply() with the three names of semester 4 gives the recorded codes on the first questions of the dev frame — for
    the detectors whose module did not change since dev.json (method.md §18.6). The whole frames of dev and eval:
    scripts/review2.py detectors-unchanged (tests.test_second_review)."""
    QUESTIONS = 40

    def test_first_questions_of_dev(self):
        from scripts import review2
        needs.require(script.LAYER.relative_to(needs.ROOT).as_posix())
        document = json.loads((script.OUTPUT / "dev.json").read_text(encoding="utf-8"))
        stored = script.read_jsonl(script.LAYER)[:self.QUESTIONS]
        script.init_worker(SEMESTER_4)
        rows = script.read_jsonl(script.DEV_FILE)[:self.QUESTIONS]
        records = [script.frame_item((script.DEV, i, row)) for i, row in enumerate(rows)]
        names = review2.unchanged_detectors(document)
        self.assertIn("group_integrity", names)
        compared = review2.compare_frame(stored, records, names)
        self.assertGreater(compared["moves"]["matched"], 0)
        for part, counts in compared.items():
            self.assertEqual((counts["codes_differ"], counts["only_stored"], counts["only_again"]), (0, 0, 0), part)

if __name__ == "__main__":
    unittest.main()
