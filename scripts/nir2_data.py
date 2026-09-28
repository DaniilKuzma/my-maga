"""NIR-2 data (PLAN_NIR2.md, Задача 2).

build  — SberQuAD validation of the NIR-1 revision without contexts shared with SberQuAD train or XQuAD ru,
         split by context hash into dev (~20%) and eval (~80%) -> data/sberquad_val*.jsonl,
         outputs/nir2/data/manifest.json. Written once. Only counts are printed.
verify — file hashes and a rebuild from the pinned sources; prints "intact" or the problems.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir2 import data


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["build", "verify"])
    if cli.parse_args().command == "build":
        print(json.dumps(data.build(), ensure_ascii=False, indent=1))
    else:
        problems = data.verify()
        print("intact" if not problems else "\n".join(problems))
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
