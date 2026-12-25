"""Задача 4, the result (research/validity.md §12.9). The code was committed before the key was opened.

  python scripts/validity_tydi_result.py open        the key -> review/key.json, only when every batch is labelled and its SHA-256 is that of packet.json
  python scripts/validity_tydi_result.py main        -> result.json     У1 and У1б, once; the readings, the models, the controls
  python scripts/validity_tydi_result.py precision   -> result_precision.json  Т1–Т3 with the measured shares, 20 000 repetitions
  python scripts/validity_tydi_result.py agreement   -> agreement.json  the repeats of A1; A1 and A3, the main numbers with the labels of A3
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import validity_estimate as v  # sets one thread per process before numpy

import numpy as np

import validity
from scripts import validity_packet as c, validity_tydi_chance as chance
from scripts.validity_tydi import MODELS, write
from validity import estimate as e, packet as p, result, simulate as s

KEY = c.REVIEW / "key.json"


def document():
    return json.loads((c.REVIEW / "packet.json").read_text(encoding="utf-8"))


def labels_of_a1():
    """{unit id: row} of all batches, the repeats included; every batch complete and by one model."""
    names = document()["batches_sha256"]
    rows = {n: c.read(c.REVIEW / f"a1/{n}.jsonl") for n in names}
    if any([r["id"] for r in rows[n]] != [u["id"] for u in c.batch(n)] for n in names):
        raise SystemExit("a batch is not labelled as it was shown")
    log = c.read(c.REVIEW / "a1_log.jsonl")
    if {r["model"] for r in log} != {p.MODEL} or sorted(r["batch"] for r in log) != sorted(names):
        raise SystemExit("the log of the annotator does not match the batches")
    return {r["id"]: r for x in rows.values() for r in x}


def open_key(_):
    labels_of_a1()
    text = c.KEY.read_bytes()
    if hashlib.sha256(text).hexdigest() != document()["key_sha256"]:
        raise SystemExit("the key is not the one of the packet")
    KEY.write_bytes(text)
    print(f"the key is opened: {KEY.relative_to(ROOT).as_posix()}")


def read_key():
    text = KEY.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(text).hexdigest() != document()["key_sha256"]:
        raise SystemExit("the key is not the one of the packet")
    return json.loads(text)


def read_pairs(unit="article"):
    """{(model, test): (article, layer, violation)} of the pairs with a correct source."""
    article = json.loads(s.TYDI["units"].read_text(encoding="utf-8"))
    rows = (r for m in MODELS for r in c.read(s.TYDI["runs"] / m / "predictions.jsonl"))
    return {k: (article[x] if unit == "article" else x, g, broken) for k, (x, g, broken) in e.read_pairs(rows).items()}


def part(key, model):
    return {**key, "samples": {k: [x for x in pairs if x[0] == model] for k, pairs in key["samples"].items()}}


def main_result(_):
    if (c.TYDI / "result.json").exists():
        raise SystemExit("counted once already (§5.2)")
    chance.complete()
    key, pairs, rows = read_key(), read_pairs(), labels_of_a1()
    fields = result.fields_of_tests(key, rows)
    out = {"annotator": p.MODEL, "corrections_of_the_labels": len(c.read(c.REVIEW / "a1_changes.jsonl")),
           "readings": {r: result.report(pairs, key, fields, r) for r in result.READINGS}, "reasons": result.reasons(pairs, key, fields),
           "paragraphs": {k: result.report(read_pairs("paragraph"), key, fields)[k] for k in ("interval", "hypothesis")}, "by_model": {}}
    for m in MODELS:
        own = {k: x for k, x in pairs.items() if k[0] == m}
        r = result.report(own, part(key, m), fields)
        out["by_model"][m] = {k: r[k] for k in ("pairs", "violations", "labels", "shares", "point", "interval", "refused")}
    write("result.json", out)
    main = out["readings"]["main"]
    print(json.dumps({"hypothesis": {r: x["hypothesis"] for r, x in out["readings"].items()}, "shares": main["shares"], "labels": main["labels"],
                      **{k: (main["point"][k], main["interval"][k]) for k in ("theta_all", "theta_ALLOW", "naive_all", "naive_ALLOW", *e.GAPS)},
                      "refused": main["refused"], "blind_alone": main["blind_alone"], "shuffled": main["shuffled"]}, ensure_ascii=False, indent=1))


def precision(args):
    """The measured shares of the main reading and the recorded control of §5.5; both with 20 000 repetitions (§11.7)."""
    measured = json.loads((c.TYDI / "result.json").read_text(encoding="utf-8"))["readings"]["main"]["shares"]
    a, b = (np.array(measured[k]) for k in "ab")
    plan = s.precision_population(2, "real")  # the number of pairs of the tests that some model fails
    clean = plan.rest(a, b)
    used = (a * plan.any + np.clip(clean, 0, 1) * (plan.N - plan.any)) / plan.N
    cells = {"measured": (len(s.GRID), (tuple(a.tolist()), tuple(used.tolist()))), "control": (list(s.GRID).index("control"), s.GRID["control"])}
    tasks = [(number, x, y, 0, "real", 2000, shares) for number, shares in cells.values() for x, y in v.chunks(args.repetitions, 250)]
    rng, got = np.random.default_rng(validity.SEEDS["simulation"]), {number: [] for number, _ in cells.values()}
    for task, (_, _, out) in zip(tasks, v.run(s.precision, tasks)):
        got[task[0]].append(out[:, :, 0])
    rows = {k: {"shares": shares, **chance.widths(np.concatenate(got[number]), rng)} for k, (number, shares) in cells.items()}
    t, control = rows["measured"], rows["control"]["t2"]
    out = {"repetitions": args.repetitions, "labels": 2000, "measured_b": b.tolist(), "share_of_the_rest_before_clipping": clean.tolist(), **rows,
           "t1": t["t1"]["ratio"] >= 2, "t2": t["t2"]["ratio"] >= 1.05 and t["t2"]["interval"][0] > 1,
           "t3": control["interval"][0] <= 1 <= control["interval"][1] <= 1.05}
    write("result_precision.json", out)
    print(json.dumps(out, indent=1))


def agreement(_):
    key, a1 = read_key(), labels_of_a1()
    out = {"note": "agreement, not accuracy", "repeats_of_a1": result.agreement({i: a1[u] for i, u in key["repeats"].items()}, a1)}
    units = {u["id"] for u in c.read(c.REVIEW / "units.jsonl")}
    a3 = {r["id"]: r for r in c.read(c.REVIEW / "yandex/units.jsonl")}
    broken = sorted(i for i, r in a3.items() if "error" in r)
    if set(a3) != units or broken:
        raise SystemExit(f"A3 is not complete: {len(units - set(a3))} units without an answer, {len(broken)} errors")
    out["a1_a3"] = result.agreement({i: a1[i] for i in units}, a3)
    fields = result.fields_of_tests(key, a3)
    out["with_the_labels_of_a3"] = {r: result.report(read_pairs(), key, fields, r) for r in ("main", "second")}
    write("agreement.json", out)
    print(json.dumps({k: out[k] for k in ("repeats_of_a1", "a1_a3")}, ensure_ascii=False, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    for name, f in (("open", open_key), ("main", main_result), ("precision", precision), ("agreement", agreement)):
        x = commands.add_parser(name)
        if f is precision:
            x.add_argument("--repetitions", type=int, default=20000)
            x.add_argument("--workers", type=int, default=v.WORKERS)
        x.set_defaults(run=f)
    args = parser.parse_args()
    v.WORKERS = getattr(args, "workers", v.WORKERS)
    args.run(args)


if __name__ == "__main__":
    main()
