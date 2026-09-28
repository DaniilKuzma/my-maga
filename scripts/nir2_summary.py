"""Summary of NIR-2 model runs on test suites (PLAN_NIR2.md, Задача 6; research/NIR2.md §6, §14).

  python scripts/nir2_summary.py --run outputs/nir2/runs/<a> --run outputs/nir2/runs/<b> ... --output summary.json

Each --run is a complete run of scripts/nir2_run.py on a suite of scripts/nir2_suite.py. The output is written
atomically and is byte-identical for the same runs, seed and number of resamples.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir2 import metrics
from scripts.audit_sberquad import write_atomic


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--run", action="append", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--seed", type=int, default=metrics.SEED)
    cli.add_argument("--resamples", type=int, default=metrics.RESAMPLES)
    args = cli.parse_args()
    try:
        summary = metrics.summarize(args.run, seed=args.seed, count=args.resamples)
    except (ValueError, FileNotFoundError) as error:
        cli.error(str(error))
    write_atomic(args.output, metrics.dumps(summary))
    print(json.dumps({c: {s: {layer: {m: g["violation_rate"] and g["violation_rate"]["value"]
                                      for m, g in v["models"].items()} for layer, v in suite["layers"].items()}
                          for s, suite in corpus["suites"].items()} for c, corpus in summary["corpora"].items()},
                     ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    sys.stderr.reconfigure(encoding="utf8")
    main()
