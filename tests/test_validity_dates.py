"""Torn dates (research/validity.md §16.5)."""
import unittest

from validity import dates


def moved(source, start, end, to):
    """The text with source[start:end] moved to `to` and its character map."""
    order = [i for i in range(len(source)) if not start <= i < end]
    at = next((n for n, i in enumerate(order) if i >= to), len(order))
    order[at:at] = range(start, end)
    runs = [{"source_start": i, "source_end": i + 1, "target_start": n} for n, i in enumerate(order)]
    return "".join(source[i] for i in order), {"runs": runs}


class DatesTest(unittest.TestCase):
    def test_expressions(self):
        for text, expected in (("Он правил с 20 ноября 284 по 1 мая 305.", ["с 20 ноября 284 по 1 мая 305"]), ("Это было 1 июня (по старому стилю) 1892 года в Киеве", ["1 июня (по старому стилю) 1892 года"]),
                               ("В 2009 году в 2008 году", ["2009 году", "2008 году"]), ("войны, длившейся с 1967 по 1970 годы.", ["с 1967 по 1970 годы"]), ("в V веке до н. э. и в июле 2012 года", ["V веке до н. э.", "июле 2012 года"]),
                               ("между 1914 и 1918 годами", ["между 1914 и 1918 годами"]), ("1941—1945 годы", ["1941—1945 годы"]), ("Купил 20 маек и 300 книг", []), ("в 1721 было 5 городов", []),
                               ("принят 22 октября (2 ноября) 1721 года", ["22 октября (2 ноября) 1721 года"])):
            self.assertEqual([text[a:b] for a, b in dates.expressions(text)], expected, text)

    def test_torn(self):
        text = "Скиф правил с 27 июля по 12 августа 2012 года в Крыму"
        a = text.index("июля")
        target, table = moved(text, a, a + 5, len(text))  # «июля» is carried to the end
        self.assertEqual(dates.torn_dates(text, target, table, (0, len(text))), ["с 27 июля по 12 августа 2012 года"])
        target, table = moved(text, 0, 5, text.index("августа"))  # a word is put inside
        self.assertEqual(len(dates.torn_dates(text, target, table, (0, len(text)))), 1)
        a, b = text.index("с 27"), text.index("в Крыму")
        target, table = moved(text, a, b, 0)  # the whole period is carried
        self.assertEqual(dates.torn_dates(text, target, table, (0, len(text))), [])

    def test_only_the_sentence_counts(self):
        text = "Было 5 мая. Он родился 7 июля 1900 года"
        target, table = moved(text, 7, 10, len(text))
        self.assertEqual(dates.torn_dates(text, target, table, (12, len(text))), [])


if __name__ == "__main__":
    unittest.main()
