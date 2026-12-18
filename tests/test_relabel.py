"""scripts/relabel.py — units of the relabelling (research/method.md §24.2); scripts/relabel_llm.py — the local
annotators A2, A3 (§24.5), without a server."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts import relabel, relabel_llm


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


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


STEP = {"id": "s1", "type": "step", "before": "В 1894 году Мария встретила Пьера.", "after": "Мария встретила Пьера в 1894 году."}
QUESTION = {"question": "Когда?", "answer_before": "1894", "answer_after": "1894"}


class LlmJobsTest(unittest.TestCase):
    """jobs(): one job per line of the input files, in their order, with the schema of the task."""

    def test_rucola_and_rublimp_read_the_judge_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            judge = Path(tmp)
            for n in range(1, 5):
                write_jsonl(judge / f"rucola_in_dev_{n}.jsonl",
                            [{"id": f"in_domain_dev:{n}{k}", "sentence": f"Предложение {n}{k}."} for k in range(n)])
            write_jsonl(judge / "rublimp_pairs.jsonl", [{"id": "p:1", "A": "Он пришёл.", "B": "Он пришла."},
                                                        {"id": "p:2", "A": "Они пришла.", "B": "Они пришли."}])
            with mock.patch.object(relabel_llm, "JUDGE", judge):
                rucola, rublimp = relabel_llm.jobs("rucola"), relabel_llm.jobs("rublimp")
        self.assertEqual([j[0] for j in rucola], [f"in_domain_dev:{n}{k}" for n in range(1, 5) for k in range(n)])
        self.assertIn("Предложение 10.", rucola[0][1])
        self.assertEqual(rucola[0][2]["properties"], {"acceptable": {"type": "integer", "enum": [0, 1]}})
        self.assertEqual([j[0] for j in rublimp], ["p:1", "p:2"])
        self.assertIn("A: Он пришёл.\nB: Он пришла.", rublimp[0][1])
        self.assertEqual(rublimp[0][2]["properties"], {"choice": {"type": "string", "enum": ["A", "B"]}})
        self.assertEqual(rublimp[0][2]["required"], ["choice"])

    def test_units_are_every_unit_of_the_packet(self):
        with tempfile.TemporaryDirectory() as tmp:
            units = [STEP, {"id": "q1", "type": "source", "question": "Когда?", "sentence": "В ⟦1894⟧ году.",
                            "answer": "1894"}]
            write_jsonl(Path(tmp) / "units.jsonl", units)
            with mock.patch.object(relabel_llm, "OUTPUT", Path(tmp)):
                jobs = relabel_llm.jobs("units")
        self.assertEqual([j[0] for j in jobs], ["s1", "q1"])
        self.assertEqual(jobs[0][2]["required"], ["grammar", "meaning"])
        self.assertEqual(jobs[1][2]["required"], ["source"])

    def test_the_real_files_when_they_are_here(self):
        packet = relabel_llm.OUTPUT / "units.jsonl"
        if packet.exists():
            ids = [r["id"] for r in read_jsonl(packet)]
            self.assertEqual([j[0] for j in relabel_llm.jobs("units")], ids)
            self.assertEqual(len(ids), 5975)
        if (relabel_llm.JUDGE / "rublimp_pairs.jsonl").exists():  # .cache/, not in git
            rucola = [r["id"] for n in range(1, 5) for r in read_jsonl(relabel_llm.JUDGE / f"rucola_in_dev_{n}.jsonl")]
            self.assertEqual([j[0] for j in relabel_llm.jobs("rucola")], rucola)
            self.assertEqual(len(rucola), 983)
            self.assertEqual(len(relabel_llm.jobs("rublimp")), 450)

    def test_an_unknown_task_is_refused(self):
        with self.assertRaises(ValueError):
            relabel_llm.jobs("other")


class LlmRequestTest(unittest.TestCase):
    """schema() and unit_request(): the fields of a unit by its type (§24.3)."""

    def test_the_schema_allows_only_the_values_of_the_rubric(self):
        schema = relabel_llm.schema(["grammar", "answer"])
        self.assertEqual(schema["required"], ["grammar", "answer"])
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(schema["properties"]["grammar"]["enum"], ["OK", "UNSURE", "MARKED", "BROKEN"])
        self.assertEqual(schema["properties"]["answer"]["enum"], ["CORRECT", "UNSURE", "WRONG"])
        for field, values in relabel_llm.VALUES.items():
            self.assertEqual(tuple(values), relabel.FIELD_VALUES[field])

    def test_fields_by_the_type_of_the_unit(self):
        cases = [(STEP, ["grammar", "meaning"]),
                 (STEP | QUESTION, ["grammar", "meaning", "answer"]),
                 (STEP | {"type": "swap"}, ["grammar", "meaning", "coherence"]),
                 (STEP | QUESTION | {"type": "swap"}, ["grammar", "meaning", "answer", "coherence"]),
                 (STEP | {"type": "ner", "mentions": ["Мария", "Пьер"]}, ["grammar", "meaning"]),
                 ({"id": "q1", "type": "source", "question": "Когда?", "sentence": "В ⟦1894⟧ году.", "answer": "1894"},
                  ["source"])]
        for unit, fields in cases:
            with self.subTest(type=unit["type"], question="question" in unit):
                prompt, got = relabel_llm.unit_request(unit)
                self.assertEqual(got, fields)
                self.assertEqual(sorted(got), sorted(relabel.fields_of(unit)))
                self.assertIn(", ".join(fields), prompt)
                self.assertEqual("answer — ответ на вопрос" in prompt, "answer" in fields)
                self.assertEqual("coherence — связность" in prompt, "coherence" in fields)
                if unit["type"] == "source":
                    self.assertIn("Текст: В ⟦1894⟧ году.", prompt)
                    self.assertNotIn("Было:", prompt)
                else:
                    self.assertIn(f"Было: {unit['before']}\nСтало: {unit['after']}", prompt)
                self.assertEqual("Вопрос: Когда?" in prompt, "question" in unit)
                self.assertEqual("Упоминания сущностей" in prompt, unit["type"] == "ner")
        self.assertIn("Мария, Пьер", relabel_llm.unit_request(cases[4][0])[0])

    def test_the_fields_of_every_unit_of_the_packet(self):
        packet = relabel_llm.OUTPUT / "units.jsonl"
        if not packet.exists():
            self.skipTest("no packet")
        for unit in read_jsonl(packet):
            self.assertEqual(sorted(relabel_llm.unit_request(unit)[1]), sorted(relabel.fields_of(unit)), unit["id"])


class LlmRunTest(unittest.TestCase):
    """output_of() and run(): the output goes on where it stopped; a line with `error` is asked again."""

    def test_output_paths(self):
        out = relabel_llm.OUTPUT
        self.assertEqual(relabel_llm.output_of("qwen", "rucola"), out / "external/qwen_rucola.jsonl")
        self.assertEqual(relabel_llm.output_of("yandex", "rublimp"), out / "external/yandex_rublimp.jsonl")
        self.assertEqual(relabel_llm.output_of("yandex", "units"), out / "yandex/units.jsonl")

    def run_with(self, existing, jobs, answers, **kwargs):
        """run() with the server and `ask` replaced; (result, the output rows, the prompts asked)."""
        asked = []

        def ask(prompt, schema):
            asked.append(prompt)
            answer = answers[prompt]
            if isinstance(answer, Exception):
                raise answer
            return answer

        server = mock.Mock()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.jsonl"
            if existing is not None:
                write_jsonl(path, existing)
            with mock.patch.object(relabel_llm, "jobs", lambda task: jobs), \
                    mock.patch.object(relabel_llm, "start_server", return_value=server) as start, \
                    mock.patch.object(relabel_llm, "ask", ask), \
                    mock.patch.object(relabel_llm, "LOGS", Path(tmp) / "logs"):
                result = relabel_llm.run("yandex", "units", output=path, **kwargs)
            rows = read_jsonl(path)
        start.assert_called_once()
        server.kill.assert_called_once()
        return result, rows, asked

    def test_done_ids_are_skipped_and_errors_asked_again(self):
        jobs = [(f"u{n}", f"p{n}", {}) for n in range(1, 5)]
        answers = {f"p{n}": {"grammar": "OK", "meaning": "SAME"} for n in range(1, 5)}
        existing = [{"id": "u1", "grammar": "MARKED", "meaning": "SAME"}, {"id": "u2", "error": "timeout"}]
        result, rows, asked = self.run_with(existing, jobs, answers)
        self.assertEqual(asked, ["p2", "p3", "p4"])
        self.assertEqual(result["done"], 3)
        self.assertEqual([r["id"] for r in rows], ["u1", "u2", "u3", "u4"])
        self.assertEqual(rows[0]["grammar"], "MARKED")  # a done answer is kept as it was
        self.assertTrue(all("error" not in r for r in rows))

    def test_a_failed_answer_is_written_as_error(self):
        jobs = [("u1", "p1", {}), ("u2", "p2", {})]
        answers = {"p1": ValueError("bad json " + "x" * 300), "p2": {"source": "OK"}}
        _, rows, _ = self.run_with(None, jobs, answers)
        self.assertEqual(rows[0]["id"], "u1")
        self.assertTrue(rows[0]["error"].startswith("bad json"))
        self.assertEqual(len(rows[0]["error"]), 200)
        self.assertEqual(rows[1], {"id": "u2", "source": "OK"})

    def test_only_and_limit(self):
        jobs = [(f"u{n}", f"p{n}", {}) for n in range(1, 6)]
        answers = {f"p{n}": {"source": "OK"} for n in range(1, 6)}
        _, rows, asked = self.run_with(None, jobs, answers, only={"u2", "u4", "u5"}, limit=2)
        self.assertEqual(asked, ["p2", "p4"])
        self.assertEqual([r["id"] for r in rows], ["u2", "u4"])


if __name__ == "__main__":
    unittest.main()
