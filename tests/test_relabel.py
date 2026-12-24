"""scripts/relabel.py — units of the relabelling (research/method.md §24.2); scripts/relabel_llm.py — the local
annotators A2, A3 (§24.5), without a server; scripts/relabel_external.py — ruGPT-3 files and the AUC of S1 (§24.13),
without the model."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts import relabel, relabel_classes, relabel_external, relabel_guards, relabel_llm, relabel_sensitivity
from tests import needs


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


class FakeLM:
    """Stands for ruGPT-3: log p = −(characters), tokens = words."""

    def score(self, texts, batch=16):
        return [(-float(len(t)), len(t.split())) for t in texts]


class ExternalLmTest(unittest.TestCase):
    def test_pairs_and_sentences_are_written_apart_from_the_judges(self):
        pairs = [{"id": f"p{k}:{n}", "paradigm": f"p{k}", "good": "а б", "bad": "а б в г"} for k in (1, 2) for n in (1, 2)]
        train = [{"id": f"in_domain_train:{n}", "sentence": "x" * n, "acceptable": n % 2, "error_type": "0"} for n in range(1, 7)]
        dev = [{"id": f"in_domain_dev:{n}", "sentence": "y" * n, "acceptable": n % 2, "error_type": "0"} for n in range(1, 4)]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(relabel_external, "OUTPUT", Path(tmp)), \
                mock.patch.object(relabel_external, "LM", FakeLM), \
                mock.patch.object(relabel_external, "rublimp", lambda n: pairs), \
                mock.patch.object(relabel_external, "rucola", lambda split="in_domain_dev": train if split == "in_domain_train" else dev):
            document = relabel_external.lm_external(limit_train=6)
            got = read_jsonl(Path(tmp) / "lm_rublimp_pairs.jsonl")
            sentences = read_jsonl(Path(tmp) / "lm_rucola_sentences.jsonl")
            self.assertEqual([r["id"] for r in got], [p["id"] for p in pairs])
            self.assertEqual((got[0]["good_lp"], got[0]["good_tokens"], got[0]["bad_lp"], got[0]["bad_tokens"]), (-3.0, 2, -7.0, 4))
            self.assertEqual(document["rublimp"]["accuracy"], 1.0)
            self.assertEqual(len(sentences), 9)
            self.assertEqual(sorted(r["id"] for r in sentences), sorted(r["id"] for r in train + dev))
            # score() reads the judges by *_rublimp.jsonl / *_rucola.jsonl: the ruGPT-3 files must not match
            self.assertEqual(list(Path(tmp).glob("*_rublimp.jsonl")) + list(Path(tmp).glob("*_rucola.jsonl")), [])

    def test_auc_of_the_signal(self):
        units = [{"id": "s1", "type": "step", "grammar": "OK"}, {"id": "s2", "type": "step", "grammar": "OK"},
                 {"id": "s3", "type": "step", "grammar": "BROKEN"}, {"id": "s4", "type": "step", "grammar": "MARKED"},
                 {"id": "s5", "type": "step", "grammar": "UNSURE"}, {"id": "w1", "type": "swap", "grammar": "OK"},
                 {"id": "q1", "type": "source", "source": "OK"}]
        delta = {"s1": 0.1, "s2": 0.0, "s3": -0.5, "s4": 0.05, "s5": -9.0, "w1": 0.0}
        with tempfile.TemporaryDirectory() as tmp:
            write_jsonl(Path(tmp) / "a1_units.jsonl", units)
            write_jsonl(Path(tmp) / "lm_delta.jsonl", [{"id": k, "delta_lp": v} for k, v in delta.items()])
            result = relabel_external.s1_auc(("a1",), relabel=Path(tmp), output=Path(tmp) / "auc.json")
            self.assertEqual(json.loads((Path(tmp) / "auc.json").read_text(encoding="utf8")), result)
        a1 = result["annotators"]["a1"]
        # positives −ΔLP 0.5, −0.05 against negatives −0.1, 0.0 and 0.0 of the swap: 4 of 6 pairs ordered
        self.assertEqual((a1["all"]["n"], a1["all"]["positive"], a1["all"]["unsure_left_out"]), (5, 2, 1))
        self.assertEqual(a1["all"]["auc"], round(4 / 6, 4))
        self.assertEqual(a1["step"]["auc"], 0.75)
        self.assertEqual(a1["step"]["auc_broken_vs_ok"], 1.0)
        self.assertEqual(a1["step"]["auc_marked_vs_ok"], 0.5)
        self.assertIsNone(a1["swap"]["auc"])  # one class
        self.assertEqual(a1["ner"]["n"], 0)


class ConsensusTest(unittest.TestCase):
    """§24.7, §24.12, §24.14: the consensus of the admitted annotators, agreement, К1 and К2."""

    def test_the_verdict_given_by_two(self):
        v = relabel.consensus_verdict
        self.assertEqual(v(["good", "good"]), "good")
        self.assertEqual(v(["bad", "bad"]), "bad")
        self.assertEqual(v(["unsure", "unsure"]), "unsure")
        self.assertEqual(v(["good", "bad"]), "unsure")  # two annotators disagree
        self.assertEqual(v(["bad", None]), "unsure")  # no label of A3: no verdict given by two (§24.12)
        self.assertEqual(v(["good", "bad", "bad"]), "bad")
        self.assertEqual(v(["good", "bad", "unsure"]), "unsure")

    def packet(self, tmp):
        units = [{"id": "q1", "type": "source"}, {"id": "s1", "type": "step"}, {"id": "s2", "type": "step"},
                 {"id": "s3", "type": "step"}]
        items = [{"item": "nir2_eval/A", "archive": "nir2_eval", "source": "q1", "steps": ["s1"]},
                 {"item": "nir2_eval/B", "archive": "nir2_eval", "source": "q1", "steps": ["s2"]},
                 {"item": "nir3_eval/C", "archive": "nir3_eval", "source": "q1", "steps": ["s1", "s3"]},
                 {"item": "nir2_eval/D", "archive": "nir2_eval", "source": "q1", "steps": ["s1"]}]
        a1 = {"q1": "good", "s1": "bad", "s2": "good", "s3": "good"}
        a3 = {"q1": "good", "s1": "bad", "s2": "bad"}  # s3 without a label of A3
        write_jsonl(tmp / "units.jsonl", units)
        write_jsonl(tmp / "items.jsonl", items)
        for name, given in (("a1", a1), ("yandex", a3)):
            write_jsonl(tmp / f"{name}_units.jsonl", [{"id": k, "type": "x", "verdict": v} for k, v in given.items()])

    def test_consensus_labels_of_the_items(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.packet(tmp)
            result = relabel.consensus(output=tmp)
            rows = {r["item"]: r for r in relabel.read_jsonl(tmp / "labels_consensus.jsonl")}
            units = {r["id"]: r for r in relabel.read_jsonl(tmp / "consensus_units.jsonl")}
            part = relabel.consensus(output=tmp, subset={"nir2_eval/A"})
            outside = {r["item"]: r for r in relabel.read_jsonl(tmp / "labels_consensus.jsonl")}
        self.assertEqual(units["s1"], {"id": "s1", "type": "step", "a1": "bad", "yandex": "bad", "verdict": "bad"})
        self.assertEqual(units["s2"]["verdict"], "unsure")  # good against bad
        self.assertEqual((units["s3"]["yandex"], units["s3"]["verdict"]), (None, "unsure"))
        self.assertEqual(rows["nir2_eval/A"]["label"], "transformation_defect")  # both bad
        self.assertEqual(rows["nir2_eval/B"]["label"], "ambiguous")
        self.assertEqual((rows["nir3_eval/C"]["label"], rows["nir3_eval/C"]["move"]), ("defective_move", 1))
        self.assertTrue(all(r["annotator"] == "consensus" and r["independent"] is False for r in rows.values()))
        self.assertNotIn("fields", rows["nir2_eval/A"])
        self.assertEqual((result["units_without_a_label"], result["items_missing"]), (1, 0))
        # a part labelled by the local model (§24.12): the items outside it are missing
        self.assertEqual((part["items_missing"], outside["nir2_eval/B"].get("missing")), (3, True))
        self.assertNotIn("missing", outside["nir2_eval/A"])

    def test_agreement_of_pairs(self):
        result = relabel.agreement_of([("a", "a"), ("a", "b"), ("b", "b"), ("b", "b")])
        # observed 3/4; by chance 1/2 · 1/4 + 1/2 · 3/4 = 1/2; kappa (3/4 − 1/2) / (1 − 1/2) = 1/2
        self.assertEqual((result["n"], result["agreement"], result["cohen_kappa"]), (4, 0.75, 0.5))
        self.assertEqual(result["confusion"], {"a / a": 1, "a / b": 1, "b / b": 2})
        self.assertIsNone(relabel.agreement_of([("a", "a")])["cohen_kappa"])  # chance agreement 1
        self.assertEqual(relabel.agreement_of([])["n"], 0)
        fields = relabel.field_agreement({"x": {"grammar": "OK"}, "y": {"grammar": "BROKEN", "meaning": "SAME"}},
                                         {"x": {"grammar": "OK"}, "y": {"grammar": "BROKEN"}, "z": {"grammar": "OK"}})
        self.assertEqual(set(fields), {"grammar"})  # meaning only on one side; z only on one side
        self.assertEqual((fields["grammar"]["n"], fields["grammar"]["agreement"]), (2, 1.0))

    def test_contradictions(self):
        old = {"nir2_eval/A": {"verdict": "good", "note": ""}, "nir2_eval/D": {"verdict": "bad", "note": ""},
               "nir2_eval/B": {"verdict": "good", "note": "Непривычный порядок, но понятно"},
               "nir3_eval/C": {"verdict": "unsure", "note": "глагол в конце"}}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(relabel, "old_labels", return_value=old):
            tmp = Path(tmp)
            self.packet(tmp)
            relabel.consensus(output=tmp)
            write_jsonl(tmp / "labels_strict.jsonl", [{"item": k, "verdict": v} for k, v in
                                                       (("nir2_eval/A", "bad"), ("nir2_eval/B", "good"),
                                                        ("nir3_eval/C", "bad"), ("nir2_eval/D", "bad"))])
            result = relabel.contradictions(output=tmp)
        k1, k2 = result["k1"], result["k2"]
        # A and D: the same units, the old verdicts good and bad
        self.assertEqual((k1["groups_same_units"], k1["groups"], k1["items"], k1["groups_good_against_bad"]), (1, 1, 2, 1))
        self.assertEqual(k1["list"][0]["items"], ["nir2_eval/A", "nir2_eval/D"])
        self.assertEqual(k1["a1_item_verdicts"], {"bad": 2})
        self.assertEqual(k1["units_in_two_or_more_items"], 2)  # q1 in four items, s1 in three
        # К2: only B (C has the words, but its old verdict is not «suitable»)
        self.assertEqual((k2["items"], k2["list"], k2["a1_verdicts"]), (1, ["nir2_eval/B"], {"good": 1}))
        self.assertEqual(k2["consensus_verdicts"], {"unsure": 1})

    def test_the_blind_check_before_reproduces_the_published_agreement(self):
        strict = relabel.OUTPUT / "labels_strict.jsonl"
        form = Path(relabel.ROOT / "outputs/blind_review_form/form.xlsx")
        if not (strict.exists() and form.exists()):
            self.skipTest("no labels of A1 or no form here")
        result = relabel.blind_agreement(relabel.read_jsonl(strict))
        self.assertTrue(result["before_reproduces_published"])
        self.assertEqual((result["n"], result["before"]["plausible_vs_not"]["cohen_kappa"]), (50, 0.56))
        self.assertEqual(set(result["after"]), set(result["before"]))
        self.assertEqual(sum(result["grammar_r2_a1_by_chatgpt"].values()), 50)

    def test_old_fields_are_in_the_scale_of_the_rubric(self):
        fields = relabel.old_fields()
        if not fields:
            self.skipTest("no archive here")
        self.assertEqual(len(fields), 878)  # НИР-1 main and locality 606, blind 50, sentence swaps 222 (§24.14)
        for values in fields.values():
            for field, value in values.items():
                self.assertIn(value, relabel.FIELD_VALUES[field], field)


# the suites of NIR-2 read by scripts/review2.py::main_review_inputs; not in git (tests/needs.py)
SENSITIVITY_SUITES = tuple(f"outputs/nir2/eval/suites/{corpus}/{suite}/suite.jsonl"
                           for corpus in ("sberquad_val_eval", "xquad_ru") for suite in ("S2", "S3"))


class SensitivityTest(unittest.TestCase):
    """scripts/relabel_sensitivity.py (§24.8, §24.15): labels put into the records in memory."""

    def test_holds(self):
        h = relabel_sensitivity.holds
        self.assertEqual(h("a", "a", "a"), "да")
        self.assertEqual(h("a", "a", "b"), "только строгая")
        self.assertEqual(h("a", "b", "a"), "только консенсусная")
        self.assertEqual(h("a", "b", "b"), "нет")

    def test_prior_label_on_a_labelling(self):
        p = relabel_sensitivity.prior_label
        self.assertEqual(p("bad", "PLAUSIBLE"), "source_defect")  # the source unit decides first
        self.assertEqual(p("good", "REJECT"), "transformation_defect")
        self.assertEqual(p("unsure", "REVIEW"), "ambiguous")
        self.assertEqual(p("good", "PLAUSIBLE"), "model_error")

    def test_labels_of_the_tests_by_their_origin(self):
        key = {"tests": {"t1": {"prior": None, "review_item": "R1"},
                         "t2": {"prior": {"from": "outputs/qa_pilot/review#V7"}},
                         "t3": {"prior": {"from": "outputs/main_experiment/xquad#R5"}},
                         "t4": {"prior": {"from": "outputs/nir2/eval/review#e9"}}}}
        old = {t: {"label": "model_error", "types": {"A": "x"}} for t in ("t1", "t2", "t3", "t4")}
        seen = []

        def of(uid, kind):
            seen.append((uid, kind))
            return {"nir2_eval/R1": "model_error", "nir1_qa_pilot/V7": "ambiguous",
                    "nir1_main_xquad/R5": "source_defect"}[uid]
        out = relabel_sensitivity.test_labels(key, old, "nir2_eval", of, resolved_eval={"e9": {"label": "ambiguous"}})
        self.assertEqual({t: v["label"] for t, v in out.items()},
                         {"t1": "model_error", "t2": "ambiguous", "t3": "source_defect", "t4": "ambiguous"})
        self.assertEqual(seen, [("nir2_eval/R1", "triage"), ("nir1_qa_pilot/V7", "triage"), ("nir1_main_xquad/R5", "nir1")])
        self.assertEqual((out["t1"]["types"], out["t2"]["types"]), ({"A": "x"}, {}))  # types only with model_error
        self.assertEqual((out["t1"]["origin"], out["t4"]["origin"]), ("new", "prior"))
        with self.assertRaises(ValueError):
            relabel_sensitivity.test_labels({"tests": {"t": {"prior": {"from": "outputs/other#X"}}}}, old, "a", of)

    def test_the_old_labels_reproduce_the_records(self):
        if not (relabel.OUTPUT / "labels_consensus.jsonl").exists():
            self.skipTest("no labels here")
        needs.require(*SENSITIVITY_SUITES)
        from scripts import review2
        recorded = json.loads((relabel.ROOT / "outputs/main_experiment/review_summary.json").read_text(encoding="utf8"))
        self.assertEqual(relabel_sensitivity.nir1_summary(), recorded)
        main_inputs, ext_inputs = review2.main_review_inputs(), relabel_sensitivity.extension_inputs()
        documents = relabel_sensitivity.nir2_documents(main_inputs[1], ext_inputs[1], main_inputs, ext_inputs)
        self.assertEqual(set(relabel_sensitivity.reproduce_old(*documents).values()), {True})
        of = relabel_sensitivity.labeller("old")
        mapped = relabel_sensitivity.test_labels(main_inputs[0], main_inputs[1], "nir2_eval", of)
        self.assertEqual({t: v["label"] for t, v in mapped.items()}, {t: v["label"] for t, v in main_inputs[1].items()})

    def test_items_of_one_archive(self):
        rows = {"nir4_guards/G1": {"label": "sound"}, "nir4_guards_x/G2": {"label": "x"}, "ner_eval/E1": {"label": "y"}}
        self.assertEqual(relabel_sensitivity.items_of(rows, "nir4_guards"), {"G1": {"label": "sound"}})

    def test_the_rule_of_verb_final_on_a_labelling(self):
        scan = relabel.ROOT / "outputs/nir4/verb_final/scan.json"
        if not scan.exists():
            self.skipTest("no scan here")
        items = json.loads(scan.read_text(encoding="utf8"))["items"]
        flagged = [i for i in items if i["allowed"] and i["flagged"]]
        rows = {f"nir1_main_{i['corpus']}/{i['item']}": {"suitable": True} for i in items}
        self.assertEqual(relabel_sensitivity.verb_final("strict", rows)["unfit_among_flagged_allowed"], 0)
        for i in flagged[:40]:  # 40 of 67 unfit: 0.597 < 0.6 — the threshold is not reached
            rows[f"nir1_main_{i['corpus']}/{i['item']}"]["suitable"] = False
        result = relabel_sensitivity.verb_final("strict", rows)
        self.assertEqual((result["flagged_allowed"], result["unfit_among_flagged_allowed"], result["accepted"]),
                         (len(flagged), 40, 40 / len(flagged) >= 0.6))

    def test_the_old_labels_reproduce_the_records_of_the_rest(self):
        if not (relabel.OUTPUT / "labels_consensus.jsonl").exists():
            self.skipTest("no labels here")
        needs.require(*SENSITIVITY_SUITES)
        from scripts import review2
        main_inputs, ext_inputs = review2.main_review_inputs(), relabel_sensitivity.extension_inputs()
        s = relabel_sensitivity
        docs = {"nir3": s.nir3_documents(s.nir3_labels("old", None), s.nir2_test_labels("old", main_inputs, ext_inputs)),
                "acceptance": s.acceptance("old", None), "guards": s.guards("old", None),
                "eval": {run: s.eval_packet(run, "old", None) for run in s.EVAL_RUNS},
                "verb_final": s.verb_final("old", None), "ner": s.ner("old", None)}
        found = s.rest_reproduction(docs)
        self.assertEqual(set(found.values()), {True}, found)


class ClassesTest(unittest.TestCase):
    """scripts/relabel_classes.py (§24.9, §24.17): classes of unfit admitted moves."""

    @staticmethod
    def row(unfit, **features):
        base = {"family": "argument_group_move", "position": "sentence_start", "side": "после→до", "relation": "obj",
                "verb_last": "нет", "length": "1"}
        return {"unfit": unfit, "a1": "bad" if unfit else "good", "consensus": "bad" if unfit else "good",
                "features": dict(base, **features)}

    def test_wilson(self):
        low, high = relabel_classes.wilson(15, 20)
        self.assertTrue(0.5 < low < 0.75 < high < 0.92)
        self.assertEqual(relabel_classes.wilson(0, 0), [None, None])

    def test_a_candidate_needs_15_unfit_and_half(self):
        rows = [self.row(True) for _ in range(15)] + [self.row(False) for _ in range(15)]  # 15 of 30: exactly 0.5
        rows += [self.row(True, relation="obl") for _ in range(14)]  # 14 unfit: too few
        table = {tuple(sorted(c["class"].items())): c for c in relabel_classes.classes(rows, base=0.3)}
        obj = table[(("relation", "obj"),)]
        self.assertEqual((obj["moves"], obj["unfit"], obj["share"], obj["candidate"], obj["large"]), (30, 15, 0.5, True, True))
        self.assertFalse(table[(("relation", "obl"),)]["candidate"])
        # a pair is large only when its lower Wilson bound is above the background
        pair = table[(("relation", "obj"), ("verb_last", "нет"))]
        self.assertTrue(pair["candidate"])
        high = {tuple(sorted(c["class"].items())): c for c in relabel_classes.classes(rows, base=0.6)}
        self.assertTrue(high[(("relation", "obj"),)]["large"])  # single values: every candidate
        self.assertFalse(high[(("relation", "obj"), ("verb_last", "нет"))]["large"])

    def test_coverage_of_the_guards(self):
        moves = ([{"id": f"a{i}", "a1": "bad", "family": "argument_group_move", "relation": "obj", "side": "после→до",
                   "verb_last": "нет", "position": "p", "length": "1"} for i in range(20)] +
                 [{"id": f"b{i}", "a1": "bad", "family": "argument_group_move", "relation": "nsubj", "side": "после→до",
                   "verb_last": "да", "position": "p", "length": "1"} for i in range(5)] +
                 [{"id": f"c{i}", "a1": "good", "family": "argument_group_move", "relation": "nsubj", "side": "до→до",
                   "verb_last": "нет", "position": "p", "length": "1"} for i in range(5)])
        document = {"base_unfit_share": 0.5, "moves": moves,
                    "classes": [{"class": {"family": "argument_group_move"}, "moves": 30, "unfit": 25, "large": True}]}
        entry = relabel_classes.coverage(document)[0]
        self.assertEqual(entry["covered_unfit"], {"verb_final": 5, "object_fronting": 20})
        self.assertEqual((entry["rest"]["moves"], entry["rest"]["unfit"], entry["rest_above_background"]), (5, 0, False))


class GuardsTest(unittest.TestCase):
    """scripts/relabel_guards.py (§24.19): the acceptance of object_fronting and verb_final on a fresh sample."""

    def test_unfit(self):
        item = {"step": "s", "source": "q"}
        self.assertFalse(relabel_guards.unfit(item, {"s": "good", "q": "good"}))
        self.assertFalse(relabel_guards.unfit(item, {"s": "good", "q": "unsure"}))  # as the chain label sound
        self.assertTrue(relabel_guards.unfit(item, {"s": "good", "q": "bad"}))
        self.assertTrue(relabel_guards.unfit(item, {"s": "unsure", "q": "good"}))
        self.assertTrue(relabel_guards.unfit(item, {"s": "bad", "q": "good"}))

    def test_the_key_of_the_reading(self):
        key = {"items": {"A": {"context_cluster": "c1", "codes": {"verb_final": ["x"], "object_fronting": []},
                               "step": "s1", "source": "q1"},
                         "B": {"context_cluster": "c2", "codes": {"verb_final": [], "object_fronting": []},
                               "step": "s2", "source": "q2"}},
               "halves": {"verb_final": {"flagged": ["A"], "unflagged": ["B"]},
                          "object_fronting": {"flagged": [], "unflagged": ["A", "B"]}},
               "frame": {"flagged_in_fresh": {"verb_final": 30, "object_fronting": 5}, "fresh_states": 100}}
        reading, labels = relabel_guards.reading_key(key, {"s1": "bad", "q1": "good", "s2": "good", "q2": "good"})
        self.assertEqual(labels, {"A": {"label": "defective_move"}, "B": {"label": "sound"}})
        self.assertEqual(reading["too_few"], {"verb_final": False, "object_fronting": True})  # fewer than 20 flagged
        self.assertEqual(reading["frame"]["unflagged_in_frame"], {"verb_final": 70, "object_fronting": 95})

    def test_the_units_of_a_view_are_those_of_the_archive(self):
        packet = relabel.ROOT / "outputs/nir4/detectors/acceptance/packet.jsonl"
        if not (packet.exists() and (relabel.OUTPUT / "items.jsonl").exists()):
            self.skipTest("no packet here")
        items = {i["item"]: i for i in relabel.read_jsonl(relabel.OUTPUT / "items.jsonl")}
        for row in relabel.read_jsonl(packet):
            source, steps = relabel_guards.units_of_view(row)
            item = items[f"nir4_acceptance/{row['item']}"]
            self.assertEqual((source["id"], [s["id"] for s in steps]), (item["source"], item["steps"]))


if __name__ == "__main__":
    unittest.main()
