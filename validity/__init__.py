"""The error rate of a model on the valid tests of a partly broken test set (PLAN_VALIDITY.md; research/validity.md).

The definitions, the hypotheses, the seeds and the sampling rules are written in research/validity.md before any count.
The modules come with their tasks: estimate (Задача 3), risk (Задача 7). The code of the earlier stages is only imported.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT = ROOT / "research/validity.md"

LAYERS = ("ALLOW", "DEFER", "REJECT")  # the decision of the generator, disjoint (§2.1)
LOW_DATA = 20                          # §3
RESAMPLES = 10000                      # §3
SEEDS = {"bootstrap": 20261224, "simulation": 20261225, "shuffle": 20261226,
         "violations": "validity-violations-2026-12-24", "random": "validity-random-2026-12-24",
         "packet": "validity-packet-2026-12-24"}  # §3
