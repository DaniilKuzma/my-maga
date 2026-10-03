"""Moving the parse cache to compressed entries (PLAN_NIR3.md, rule 8 and Задача 14г; nir3/parse_cache.py).

migrate — every entry <sha>.json of nir1/parse_cache.py under .cache/parses/<fingerprint[:16]> (the fingerprint of
this environment) is compressed byte for byte, read back and compared with the original, then the original is
removed; leftovers *.tmp of interrupted writes are removed; unreadable entries and entries of another fingerprint or
text hash are left in place and counted. Running again moves only the entries written since by the scripts of NIR-1
and NIR-2. -> outputs/nir3/parse_cache/migration.json (counts only; one record per run).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir3 import moves as mv, parse_cache
from scripts.audit_sberquad import write_atomic

OUTPUT = ROOT / "outputs/nir3/parse_cache/migration.json"


def migrate(path=OUTPUT):
    fingerprint = parse_cache.fingerprint()
    started = time.time()
    record = {"fingerprint": fingerprint, "directory": mv.PARSE_CACHE.relative_to(ROOT).as_posix(),
              "suffix": parse_cache.SUFFIX, "zlib_level": parse_cache.LEVEL,
              "free_gb_before": round(parse_cache.free_gb(mv.PARSE_CACHE), 1)}
    record.update(parse_cache.migrate(mv.PARSE_CACHE, fingerprint))
    moved = record["bytes_after"]
    record["ratio"] = round(record["bytes_before"] / moved, 2) if moved else None
    record["free_gb_after"] = round(parse_cache.free_gb(mv.PARSE_CACHE), 1)
    record["seconds"] = round(time.time() - started, 1)
    report = json.loads(path.read_text(encoding="utf8")) if path.exists() else {"schema": "nir3_parse_cache_migration",
                                                                                "runs": []}
    report["runs"].append(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return record


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["migrate"])
    cli.parse_args(argv)
    print(json.dumps(migrate(), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
