"""Build a NIR-2 test suite from a generator run (PLAN_NIR2.md, Задача 5; research/NIR2.md §5, §6.1, §12).

  python scripts/nir2_suite.py --run <dir>/run.jsonl --corpus sberquad_val_eval --output outputs/nir2/suites/<name>

Reads run.jsonl, run.allowed.jsonl and run.manifest.json next to each other; writes suite.jsonl and suite.json.
The run must have the NIR-2 generator configuration (S2 or S3) unless --allow-other-config is given (demos, tests).
Stops on any break of the export/log join or of the certificate check of an ALLOW test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir2 import runner, suite


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--run", required=True, type=Path, help="generator run.jsonl")
    cli.add_argument("--corpus", required=True, choices=sorted(runner.CORPORA))
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--allow-other-config", action="store_true")
    args = cli.parse_args()
    if (args.output / "suite.json").exists():
        cli.error("suite exists; suites are built once into a new directory")
    try:
        tests, summary = suite.build(args.run, args.corpus, require_config=not args.allow_other_config)
    except suite.SuiteError as error:
        cli.error(str(error))
    summary = suite.write(tests, summary, args.output)
    print(json.dumps({"suite": summary["suite"], "tests": summary["tests"], "joined": summary["joined_export_log"],
                      "layers": {k: v["tests"] for k, v in summary["layers"].items()},
                      "build_errors": len(summary["build_errors"])}, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    sys.stderr.reconfigure(encoding="utf8")
    main()
