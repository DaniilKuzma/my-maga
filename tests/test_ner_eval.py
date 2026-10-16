"""The command line of the NER experiment (PLAN_NER.md, Задача 1; scripts/ner_eval.py)."""
import contextlib
import io
import unittest

from scripts import ner_eval

PLANNED = ("data", "models", "suites", "runs", "analysis", "packet", "review", "chains", "minimize", "conclusions",
           "demo", "complex", "reference")


class CommandLineTest(unittest.TestCase):
    def test_every_planned_subcommand_has_help(self):
        self.assertEqual(tuple(ner_eval.COMMANDS), PLANNED)
        for name in PLANNED:
            with self.subTest(command=name):
                out = io.StringIO()
                with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as stop:
                    ner_eval.parser().parse_args([name, "--help"])
                self.assertEqual(stop.exception.code, 0)
                self.assertIn("PLAN_NER.md", out.getvalue())

    def test_a_subcommand_not_done_names_its_task(self):
        with self.assertRaises(SystemExit) as stop:
            ner_eval.main(["conclusions"])
        self.assertIn("Задача 12", str(stop.exception.code))

    def test_a_command_is_required(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
            ner_eval.parser().parse_args([])
        self.assertEqual(stop.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
