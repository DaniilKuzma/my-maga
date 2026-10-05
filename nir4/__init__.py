"""Semester 4: the software complex over the engines of NIR-1, NIR-2 and NIR-3 (PLAN_NIR4.md; research/NIR4.md).

One settings file drives the pipeline generate -> test -> search -> minimize -> packet -> read -> report; the command
line (scripts/nir4.py) and the local web interface (nir4/web/) call the same API. The engines nir1/, nir2/ and nir3/ are
called as they are; results go to outputs/nir4/. The contracts of the settings file, the queue job and the report are
written in research/NIR4.md §4 before the code that implements them.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/nir4"
DOCUMENT = ROOT / "research/NIR4.md"
FROZEN_TAG = "nir3-frozen"  # the commit on which NIR-1, NIR-2 and NIR-3 reproduce as they were (Задача 1)

# Record schemas of research/NIR4.md §4.
SCHEMAS = {"settings": "nir4_settings", "stage": "nir4_stage", "job": "nir4_job", "report": "nir4_report"}
# Stages of the pipeline in their order (research/NIR4.md §4.2).
STAGES = ("generate", "test", "search", "minimize", "packet", "read", "report")
