"""scripts/relabel.py — units of the relabelling (research/method.md §24.2)."""
import unittest

from scripts import relabel


class ChangedSentencesTest(unittest.TestCase):
    def test_the_whole_changed_sentence_and_nothing_else(self):
        before = "Первое предложение. В 1894 году Мария встретила Пьера. Третье предложение."
        after = "Первое предложение. Мария встретила Пьера в 1894 году. Третье предложение."
        b, a, start = relabel.changed_sentences(before, after)
        self.assertEqual(b, "В 1894 году Мария встретила Пьера.")
        self.assertEqual(a, "Мария встретила Пьера в 1894 году.")
        self.assertEqual(before[start:start + len(b)], b)

    def test_equal_texts_have_no_step(self):
        self.assertIsNone(relabel.changed_sentences("Текст.", "Текст."))

    def test_a_swap_covers_both_sentences(self):
        before = "Ноль. Первое. Второе. Третье."
        after = "Ноль. Второе. Первое. Третье."
        b, a, _ = relabel.changed_sentences(before, after)
        self.assertEqual((b, a), ("Первое. Второе.", "Второе. Первое."))


class UnitTest(unittest.TestCase):
    def test_the_answer_is_marked_and_the_question_joins_the_step(self):
        context = "Вступление. В 1894 году Мария встретила Пьера."
        new = "Вступление. Мария встретила Пьера в 1894 году."
        source, steps = relabel.qa_full_context(context, new, "Когда?", context.index("1894"), "1894",
                                                new.index("1894"), "1894")
        self.assertEqual(source["sentence"], "Вступление. В ⟦1894⟧ году Мария встретила Пьера.")
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0]["before"], "В ⟦1894⟧ году Мария встретила Пьера.")
        self.assertEqual(steps[0]["after"], "Мария встретила Пьера в ⟦1894⟧ году.")
        self.assertEqual(steps[0]["question"], "Когда?")

    def test_a_step_without_the_answer_has_no_question(self):
        context = "В 1894 году Мария встретила Пьера. Они жили в Париже долго."
        new = "В 1894 году Мария встретила Пьера. Они долго жили в Париже."
        _, steps = relabel.qa_full_context(context, new, "Когда?", 2, "1894", 2, "1894")
        self.assertNotIn("question", steps[0])

    def test_the_unit_id_is_the_hash_of_what_is_seen(self):
        one = relabel.step_unit("а б.", "б а.")
        self.assertEqual(one["id"], relabel.step_unit("а б.", "б а.")["id"])
        self.assertNotEqual(one["id"], relabel.step_unit("а б.", "б а.", "Что?", "а", "а")["id"])


class PacketTest(unittest.TestCase):
    def test_every_archive_reads_and_every_item_has_a_step(self):
        for name in relabel.ARCHIVES:
            with self.subTest(archive=name):
                items = relabel.items_of(name)
                self.assertTrue(items)
                self.assertTrue(all(parts["steps"] for _, parts in items))


if __name__ == "__main__":
    unittest.main()
