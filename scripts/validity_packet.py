"""The labelling of Задача 4 (research/validity.md §12). No command prints a share of the labels.

  python scripts/validity_packet.py build                  -> outputs/validity/tydi/review/{units.jsonl, batches/, packet.json};
                                                              the key — .cache/validity_tydi/key.json, not in git until the labels are done
  python scripts/validity_packet.py show q001              the texts of a batch
  python scripts/validity_packet.py save q001 --transcript F   labels from stdin, «number values… [note]» -> review/a1/q001.jsonl;
                                                              refuses when the model of the session is not the one of §12.3
  python scripts/validity_packet.py reread q001 … q005     all negative labels and 10 random positive ones (§12.5)
  python scripts/validity_packet.py fix q001 --transcript F    corrected lines from stdin; every change goes to a1_changes.jsonl
  python scripts/validity_packet.py status                 which batches are labelled
  python scripts/validity_packet.py yandex [--timing N]    the second annotator, continues; --timing — N units of each kind
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import validity
from validity import packet as p

TYDI = ROOT / "outputs/validity/tydi"
REVIEW = TYDI / "review"
KEY = ROOT / ".cache/validity_tydi/key.json"


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows) if isinstance(rows, list) else json.dumps(rows, ensure_ascii=False, indent=1) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build(_):
    if any((REVIEW / "a1").glob("*.jsonl")):
        raise SystemExit("the packet has labels already")
    rows = [r for path in sorted((TYDI / "runs").glob("*/predictions.jsonl")) for r in read(path)]
    units, packet, key = p.build(rows, {r["test_id"]: r for r in read(TYDI / "suite/suite.jsonl")})
    for old in (REVIEW / "batches").glob("*.jsonl"):
        old.unlink()
    document = {"seeds": {k: validity.SEEDS[k] for k in ("violations", "random", "packet")}, "labels": p.LABELS, "annotator": p.MODEL,
                "pairs": {s: len(x) for s, x in key["samples"].items()}, "tests": len(key["tests"]),
                "units": {k: sum(u["id"][0] == k for u in units) for k in p.FIELDS}, "repeats": len(key["repeats"]), "batch": p.BATCH,
                "units_sha256": write(REVIEW / "units.jsonl", units),
                "batches_sha256": {name: write(REVIEW / f"batches/{name}.jsonl", x) for name, x in packet.items()}, "key_sha256": write(KEY, key)}
    write(REVIEW / "packet.json", document)
    print(json.dumps({k: v for k, v in document.items() if k != "batches_sha256"} | {"batches": len(packet)}, ensure_ascii=False, indent=1))


def batch(name):
    return read(REVIEW / f"batches/{name}.jsonl")


def show(args):
    print(p.show(batch(args.batch[0])))


def session_model(transcript):
    """The model of the last answer in the transcript of the session."""
    found = re.findall(r'"model":"(claude-[^"]+)"', Path(transcript).read_text(encoding="utf-8"))
    if not found or found[-1] != p.MODEL:
        raise SystemExit(f"the annotator is {p.MODEL}, the session runs {found[-1:]}: stop and tell the user (§12.3)")
    return found[-1]


def log(name, row):
    REVIEW.mkdir(parents=True, exist_ok=True)
    with open(REVIEW / name, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row | {"at": datetime.datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False) + "\n")


def save(args):
    name, model = args.batch[0], session_model(args.transcript)
    rows, path = batch(name), REVIEW / f"a1/{name}.jsonl"
    if path.exists():
        raise SystemExit(f"{name} is labelled; use fix")
    got = p.parse(name[0], rows, sys.stdin.read())
    missing = sorted(set(range(1, len(rows) + 1)) - set(got))
    if missing:
        raise SystemExit(f"no labels for {missing}; nothing is saved")
    write(path, [got[n] for n in sorted(got)])
    log("a1_log.jsonl", {"batch": name, "model": model})
    print(f"{name}: saved")


def reread(args):
    labelled = {b: read(REVIEW / f"a1/{b}.jsonl") for b in args.batch}
    for title, places in zip(("отрицательные", "случайные положительные"), p.to_reread(labelled)):
        print(f"== {title}")
        for b, n in places:
            row = labelled[b][n - 1]
            print(b, p.show([batch(b)[n - 1]]).replace("1. ", f"{n}. ", 1), "=>", *(v for k, v in row.items() if k != "id"))


def fix(args):
    name = args.batch[0]
    session_model(args.transcript)
    path = REVIEW / f"a1/{name}.jsonl"
    rows = read(path)
    for n, new in p.parse(name[0], batch(name), sys.stdin.read()).items():
        log("a1_changes.jsonl", {"batch": name, "number": n, "old": rows[n - 1], "new": new})
        rows[n - 1] = new
    write(path, rows)
    print(f"{name}: fixed")


def status(_):
    names = sorted(json.loads((REVIEW / "packet.json").read_text(encoding="utf-8"))["batches_sha256"])
    done = {x.stem for x in (REVIEW / "a1").glob("*.jsonl")}
    print(f"{len(done)} of {len(names)}; next: {next((n for n in names if n not in done), None)}")


def yandex(args):
    from scripts import relabel_llm
    relabel_llm.OUTPUT = REVIEW  # the units and the answers of this packet; the prompts and the model are the earlier ones
    if not args.timing:
        print(json.dumps(relabel_llm.run("yandex", "units")))
        return
    units, times = read(REVIEW / "units.jsonl"), {}
    for kind in p.FIELDS:
        some = sorted((u["id"] for u in units if u["id"][0] == kind), key=lambda i: p.digest(validity.SEEDS["packet"], i))[:args.timing]
        spent = relabel_llm.run("yandex", "units", only=set(some))
        times[kind] = spent["seconds"] / max(1, spent["done"])
    n = {k: sum(u["id"][0] == k for u in units) for k in p.FIELDS}
    document = {"units_of_each_kind": args.timing, "seconds_per_unit": times, "hours": sum(n[k] * times[k] for k in n) / 3600}
    write(REVIEW / "yandex_timing.json", document)
    print(json.dumps(document))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    for f in (build, show, save, reread, fix, status, yandex):
        c = commands.add_parser(f.__name__)
        if f in (show, save, reread, fix):
            c.add_argument("batch", nargs="+")
        if f in (save, fix):
            c.add_argument("--transcript", required=True)
        if f is yandex:
            c.add_argument("--timing", type=int, default=0)
        c.set_defaults(run=f)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
