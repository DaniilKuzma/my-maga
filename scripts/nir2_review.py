"""Review of violations of NIR-2 runs (PLAN_NIR2.md, Задача 7; research/NIR2.md §15).

  python scripts/nir2_review.py packet --run <run dir> [--run ...] --output outputs/nir2/review/<name> [--cap 150]
  python scripts/nir2_review.py ingest --review outputs/nir2/review/<name>

packet writes packet.jsonl (what the reviewer reads), key.json (hidden: models, layers, corpora, selection,
prior labels) and reviews.template.json once. The reviewer fills reviews.json from the template reading only
packet.jsonl; ingest checks it against the packet and writes summary.json (false-alarm shares with intervals).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir2 import metrics, triage


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["packet", "ingest"])
    cli.add_argument("--run", action="append", type=Path, default=[])
    cli.add_argument("--output", type=Path)
    cli.add_argument("--review", type=Path)
    cli.add_argument("--cap", type=int, default=triage.CAP)
    cli.add_argument("--seed", default=triage.SEED)
    cli.add_argument("--resamples", type=int, default=metrics.RESAMPLES)
    args = cli.parse_args()
    try:
        if args.command == "packet":
            if not args.run or not args.output:
                cli.error("packet needs --run and --output")
            print(json.dumps(triage.build_packet(args.run, args.output, args.cap, args.seed), ensure_ascii=False))
        else:
            if not args.review:
                cli.error("ingest needs --review")
            summary = triage.write_summary(args.review, count=args.resamples)
            print(json.dumps({c: {g: r.get("false_alarm", {}).get("value") for g, r in v["groups"].items()}
                              for c, v in summary["corpora"].items()}, ensure_ascii=False))
    except (triage.ReviewError, ValueError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    sys.stderr.reconfigure(encoding="utf8")
    main()
