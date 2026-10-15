"""Definitions of the NER experiment on synthetic sentences (PLAN_NER.md, Задача 1; research/NER.md §4)."""
import unittest

from nir_ner import definitions as d

# a window of two sentences; the second one opens with a quote and a dash
WINDOW = "Мэр Москвы Юрий Лужков приехал. «— Путин встретился с Лужковым в Кремле."
FIRST = (0, WINDOW.index(".") + 1)
SECOND = (FIRST[1] + 1, len(WINDOW))
SENTENCES = [FIRST, SECOND]


def span(kind, text, after=0):
    start = WINDOW.index(text, after)
    return (kind, start, start + len(text))


class GoldAndPredictionsTest(unittest.TestCase):
    def test_gold_types_are_mapped_and_project_is_left_out(self):
        entities = [{"type": "Person", "start": 11, "text": "Юрий Лужков"}, {"type": "LocOrg", "start": 4, "text": "Москвы"},
                    {"type": "Location", "start": 0, "text": "Мэр"}, {"type": "Org", "start": 0, "text": "Мэр Москвы"},
                    {"type": "Project", "start": 0, "text": "Мэр"}]
        self.assertEqual(d.gold(entities), [("PER", 11, 22), ("LOC", 4, 10), ("LOC", 0, 3), ("ORG", 0, 10)])

    def test_predictions_keep_mapped_types_only(self):
        spans = [{"type": "PER", "start": 11, "end": 22}, {"type": "MISC", "start": 0, "end": 3},
                 {"type": "PER", "start": 11, "end": 22}, {"type": "GPE", "start": 4, "end": 10}]
        self.assertEqual(d.predictions(spans, {"PER": "PER", "GPE": "LOC"}, len(WINDOW)),
                         [("LOC", 4, 10), ("PER", 11, 22)])
        with self.assertRaises(ValueError):  # outside the text
            d.predictions([{"type": "PER", "start": 70, "end": 90}], {"PER": "PER"}, len(WINDOW))
        with self.assertRaises(ValueError):  # empty
            d.predictions([{"type": "PER", "start": 5, "end": 5}], {"PER": "PER"}, len(WINDOW))
        with self.assertRaises(ValueError):  # a map to a type outside PER / ORG / LOC
            d.predictions([{"type": "PER", "start": 0, "end": 3}], {"PER": "PERSON"}, len(WINDOW))


class MatchTest(unittest.TestCase):
    def test_soft_needs_the_type_and_one_common_character(self):
        mention = ("ORG", 10, 20)
        self.assertTrue(d.matches(mention, ("ORG", 10, 20)))
        self.assertTrue(d.matches(mention, ("ORG", 19, 25)))     # one common character
        self.assertTrue(d.matches(mention, ("ORG", 12, 15)))     # inside
        self.assertFalse(d.matches(mention, ("ORG", 20, 25)))    # touches the end: the end is excluded
        self.assertFalse(d.matches(mention, ("ORG", 5, 10)))     # touches the start
        self.assertFalse(d.matches(mention, ("LOC", 10, 20)))    # another type

    def test_strict_needs_the_same_bounds(self):
        mention = ("ORG", 10, 20)
        self.assertTrue(d.matches(mention, ("ORG", 10, 20), d.STRICT))
        self.assertFalse(d.matches(mention, ("ORG", 10, 19), d.STRICT))
        self.assertFalse(d.matches(mention, ("LOC", 10, 20), d.STRICT))
        with self.assertRaises(ValueError):
            d.matches(mention, mention, "loose")

    def test_found_soft_and_strict(self):
        # «мэрии Москвы»-like: the gold mention holds a descriptor, the model finds the name only
        mentions = [span("ORG", "Мэр Москвы"), span("PER", "Юрий Лужков"), span("LOC", "Кремле")]
        predicted = [span("ORG", "Москвы"), span("PER", "Юрий Лужков"), span("ORG", "Кремле")]
        self.assertEqual(d.found(mentions, predicted), [True, True, False])
        self.assertEqual(d.found(mentions, predicted, d.STRICT), [False, True, False])
        # one prediction may match several mentions
        self.assertEqual(d.found([("PER", 0, 5), ("PER", 4, 9)], [("PER", 3, 6)]), [True, True])


class PositionTest(unittest.TestCase):
    def test_initial_and_internal(self):
        self.assertEqual(d.position(WINDOW, SENTENCES, *span("ORG", "Мэр Москвы")[1:]), d.INITIAL)
        self.assertEqual(d.position(WINDOW, SENTENCES, *span("PER", "Юрий Лужков")[1:]), d.INTERNAL)
        # leading quote, dash and space of the sentence do not count
        self.assertEqual(d.position(WINDOW, SENTENCES, *span("PER", "Путин")[1:]), d.INITIAL)
        self.assertEqual(d.position(WINDOW, SENTENCES, *span("PER", "Лужковым")[1:]), d.INTERNAL)
        # a mention that starts at the quote and holds the first letter is initial
        start = WINDOW.index("«")
        self.assertEqual(d.position(WINDOW, SENTENCES, start, start + 8), d.INITIAL)
        # the position is taken in the sentence of the mention, not in the window
        self.assertEqual(d.first_alnum(WINDOW, *SECOND), WINDOW.index("Путин"))

    def test_a_span_across_sentences_is_an_error(self):
        with self.assertRaises(ValueError):
            d.position(WINDOW, SENTENCES, FIRST[1] - 3, SECOND[0] + 3)

    def test_transitions(self):
        self.assertEqual(d.transition(d.INTERNAL, d.INITIAL), "internal->initial")
        self.assertEqual(d.transition(d.INITIAL, d.INTERNAL), "initial->internal")
        self.assertEqual(d.transition(d.INTERNAL, d.INTERNAL), "internal")
        self.assertEqual(d.transition(d.INITIAL, d.INITIAL), "initial")
        self.assertEqual(len(set(d.TRANSITIONS.values())), 4)

    def test_a_moved_name_changes_its_position(self):
        source = "Вчера Путин встретился с Мутко."
        test = "Путин вчера встретился с Мутко."
        one = [(0, len(source))]
        before = d.position(source, one, source.index("Путин"), source.index("Путин") + 5)
        after = d.position(test, one, 0, 5)
        self.assertEqual(d.transition(before, after), "internal->initial")


class EventTest(unittest.TestCase):
    def test_events_of_a_mention(self):
        self.assertEqual(d.event(True, False), d.VIOLATION)
        self.assertEqual(d.event(False, True), d.REVERSE)
        self.assertEqual(d.event(True, True), d.FOUND_BOTH)
        self.assertEqual(d.event(False, False), d.MISSED_BOTH)

    def test_a_test_is_violated_by_one_mention(self):
        source = "Вчера Путин встретился с Мутко."
        test = "Путин вчера встретился с Мутко."
        mentions_source = [("PER", 6, 11), ("PER", 25, 30)]
        mentions_test = [("PER", 0, 5), ("PER", 25, 30)]        # the map of the move carries the mentions
        on_source = d.found(mentions_source, [("PER", 6, 11), ("PER", 25, 30)])
        on_test = d.found(mentions_test, [("PER", 25, 30)])      # the name at the start is lost
        events = [d.event(a, b) for a, b in zip(on_source, on_test)]
        self.assertEqual(events, [d.VIOLATION, d.FOUND_BOTH])
        self.assertTrue(d.violated(events))
        # the reverse transition: missed at the start of the source, found inside the test
        back = [d.event(a, b) for a, b in zip(d.found(mentions_test, [("PER", 25, 30)]),
                                              d.found(mentions_source, [("PER", 6, 11), ("PER", 25, 30)]))]
        self.assertEqual(back, [d.REVERSE, d.FOUND_BOTH])
        self.assertFalse(d.violated(back))
        self.assertEqual(source[6:11], test[0:5])


class ConstantsTest(unittest.TestCase):
    def test_intervals_as_in_nir2(self):
        from nir2 import metrics
        self.assertEqual((d.SEED, d.RESAMPLES, d.LOW_DATA), (metrics.SEED, metrics.RESAMPLES, metrics.LOW_DATA))
        self.assertEqual(d.WINDOW, 4)


if __name__ == "__main__":
    unittest.main()
