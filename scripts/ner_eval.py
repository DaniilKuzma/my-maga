"""NER — the second task (PLAN_NER.md; definitions, course and results research/NER.md).

Subcommands by the tasks of the plan; a subcommand not done yet stops with the task that brings it.
data        — Задача 2: windows of up to 4 sentences of FactRuEval-2016 (.cache/ner/factRuEval-2016 at the commit of the
              pilot): dev (devset), eval (testset without the 300 sentences of the pilot) -> outputs/ner/data/.
models      — Задача 3: candidates by the rule of research/NER.md §3, the chosen models with pinned versions and SHA-256
              of their files in .cache/ner_models/, their records -> outputs/ner/models/; the check on dev.
suites      — задачи 4 и 6: single-step tests of a window (moves of nir3/moves.py, the configuration S2), both checkers,
              the layers ALLOW, DEFER, B.
runs        — задачи 4 и 6: the models on the sources and the tests, the prediction cache outputs/ner/cache/.
analysis    — Задача 7: Н1 and Н3 by research/ner_protocol.md.
packet      — Задача 8: the review packet with hidden fields.
review      — Задача 8: the labels of the assistant (independent: false) -> Н2.
chains      — задачи 9 и 11: R1, profile P-base, strategies S0–S2 through the search of NIR-3.
minimize    — задачи 9 и 11: minimization of the violating chains (nir3/minimize.py).
conclusions — Задача 12: the verdicts of research/ner_protocol.md -> research/NER.md §12.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# subcommand -> (the task of PLAN_NER.md that brings it, its help)
COMMANDS = {
    "data": ("Задача 2", "windows dev and eval of FactRuEval-2016 -> outputs/ner/data/"),
    "models": ("Задача 3", "candidates, chosen models, their records and the check on dev -> outputs/ner/models/"),
    "suites": ("задачи 4 и 6", "single-step tests of the windows, both checkers, layers ALLOW / DEFER / B"),
    "runs": ("задачи 4 и 6", "the models on the sources and the tests (prediction cache outputs/ner/cache/)"),
    "analysis": ("Задача 7", "Н1 and Н3 by the protocol research/ner_protocol.md"),
    "packet": ("Задача 8", "the review packet with hidden fields"),
    "review": ("Задача 8", "the labels of the assistant -> Н2"),
    "chains": ("задачи 9 и 11", "chains: R1, P-base, strategies S0–S2"),
    "minimize": ("задачи 9 и 11", "minimization of the violating chains"),
    "conclusions": ("Задача 12", "the verdicts of the protocol"),
}


def parser():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest="command", required=True, metavar="command")
    for name, (task, text) in COMMANDS.items():
        commands.add_parser(name, help=f"{text} ({task})", description=f"{text} (PLAN_NER.md, {task}).")
    return cli


def main(argv=None):
    arguments = parser().parse_args(argv)
    task, _ = COMMANDS[arguments.command]
    raise SystemExit(f"{arguments.command}: not done yet — PLAN_NER.md, {task}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
