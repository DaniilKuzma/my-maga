"""Run one QA model on a NIR-2 test suite or on source QA rows (PLAN_NIR2.md, Задача 4; research/NIR2.md §7).

  python scripts/nir2_run.py --model mbert_squad1 --corpus sberquad_val_eval --kind sources \
      --input data/sberquad_val_eval.jsonl --output outputs/nir2/runs/<name>
  ... --kind suite --input outputs/nir2/suites/<name>/suite.jsonl

Predictions are cached per model in outputs/nir2/cache/ (shared by all runs); a stopped run is continued with
--resume. --time-budget / --max-memory stop between cache chunks. The GPU is used by default (--device cuda);
there is no silent fallback to the CPU. A model is run only on corpora it is admitted to (research/NIR2.md §9).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir1.resources import Budget
from nir2 import models, runner


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--model", required=True, choices=sorted([*models.MODELS, *models.DIAGNOSTIC, *models.TRAINED]))
    cli.add_argument("--input", required=True, type=Path)
    cli.add_argument("--kind", required=True, choices=["suite", "sources"])
    cli.add_argument("--corpus", required=True, choices=sorted(runner.CORPORA))
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    cli.add_argument("--time-budget", type=float, help="seconds; the run stops between cache chunks")
    cli.add_argument("--max-memory", type=float, help="MB of process RAM; the run stops between cache chunks")
    cli.add_argument("--cache-dir", type=Path, default=runner.CACHE)
    cli.add_argument("--allow-unadmitted", action="store_true",
                     help="diagnostics only: run a model on a corpus it is not admitted to")
    args = cli.parse_args()
    if not (args.allow_unadmitted or runner.admitted(args.model, args.corpus)):
        cli.error(f"{args.model} is not admitted to {args.corpus} (research/NIR2.md §9)")
    device = models.pick_device(args.device)
    try:
        manifest = runner.run(args.input, args.kind, args.output, runner.model_identity(args.model),
                              lambda: models.Reader(args.model, device), args.corpus, resume=args.resume,
                              budget=Budget(args.time_budget, args.max_memory), cache_dir=args.cache_dir,
                              device_info=models.device_info(device))
    except runner.RunError as error:
        cli.error(str(error))
    except KeyboardInterrupt:
        print("Interrupted; cached chunks are saved. Continue with --resume.", file=sys.stderr)
        sys.exit(130)
    last = manifest["invocations"][-1]
    print(json.dumps({"status": manifest["status"], "pairs": manifest.get("pairs"),
                      "model_calls": last["model_calls"], "seconds": last["seconds"],
                      "stopped_by": last["stopped_by"]}, ensure_ascii=False))
    if manifest["status"] != "complete":
        print("Stopped; continue with --resume.", file=sys.stderr)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    sys.stderr.reconfigure(encoding="utf8")
    main()
