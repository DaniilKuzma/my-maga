"""Extension of NIR-2 (PLAN_NIR2.md, block 6; research/nir2_extension_protocol.md).

data        — Задача 20: corpus E (data/sberquad_train_free.jsonl), its split E_A / E_B, the data of the control
              model (data/ctrl_train.jsonl, data/ctrl_sanity.jsonl), the TyDi QA matches of E for mbert_tydiqa
              -> outputs/nir2/extension/data_manifest.json. Written once; only counts are printed.
verify-data — hashes, the split rule and the zero overlaps of the written data: "intact" when there are no problems.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir2 import extension


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["data", "verify-data"])
    command = cli.parse_args().command
    if command == "data":
        document = extension.build()
        print(json.dumps({"corpus_E": {k: document["corpus_E"][k] for k in ("contexts", "questions",
                                                                             "excluded_by_reference")},
                          "split": document["split"]["contexts"], "control_data": document["control_data"],
                          "tydiqa_on_E": document["tydiqa_on_E"]["matches"], "checks": document["checks"]},
                         ensure_ascii=False, indent=1))
        return
    problems = extension.verify()
    print("intact" if not problems else "\n".join(problems))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
