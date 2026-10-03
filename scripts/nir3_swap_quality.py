"""Quality of sentence_swap on the dev part (PLAN_NIR3.md, Задача 14в; the rule — research/NIR3.md §22.1).

select [--parity even|odd] — the sample: dev contexts whose SHA-256 ends in an even (odd: the one round of revision)
    hex digit, the first eligible question of each, its swaps with mapped answers; up to 80 ALLOW, then up to 40 DEFER
    in the hash order of each pool, at most one per context. Writes packet.jsonl (no decisions) and selection.json
    (decisions, reason codes, pools) under outputs/nir3/swaps/quality/<parity>; refuses to overwrite.
score [--parity even|odd] — labels.jsonl (written against the SHA-256 of the packet before selection.json is read)
    joined with selection.json: statuses (rubric of NIR-1 §7 + coherence), p_ALLOW and p_DEFER with bootstrap
    intervals, the difference, error types, the decision of the rule. -> result.json in the same directory.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir3 import context_moves as cm, moves as mv
from scripts.audit_sberquad import canonical, digest, write_atomic
from scripts.review_selection import ERROR_TYPES, FIELDS as NIR1_FIELDS

OUTPUT = ROOT / "outputs/nir3/swaps/quality"
DEV = "data/sberquad_val_dev.jsonl"
SEED = "nir3-swap-quality"
LIMITS = {"ALLOW": 80, "DEFER": 40}
FIELDS = {**NIR1_FIELDS, "coherence": ("OK", "UNSURE", "BROKEN")}
NEGATIVE = ("CHANGED", "WRONG", "BROKEN")
POSITIVE = ("SAME", "CORRECT", "OK")
RESAMPLES = 10000
THRESHOLDS = (0.80, 0.60)
EVEN, ODD = set("02468ace"), set("13579bdf")


def order_key(purpose, key):
    return digest(f"{SEED}/{purpose}\n{key}")


def rows_of(path):
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf8").splitlines() if line.strip()]


def select(parity="even", base=OUTPUT):
    directory = base / parity
    if (directory / "selection.json").exists():
        raise SystemExit(f"{directory}/selection.json exists: the sample is drawn once")
    digits = EVEN if parity == "even" else ODD
    parse = mv.parser()
    pools, seen = {"ALLOW": [], "DEFER": []}, set()
    for index, row in enumerate(rows_of(DEV)):
        context_sha = digest(row["context"])
        if context_sha[-1] not in digits or context_sha in seen:
            continue
        result = cm.enumerate_swaps(row, parse)
        if not result["eligible"]:
            continue
        seen.add(context_sha)
        for move in result["moves"]:
            status = move["decision"]["status"]
            if status in pools and move["answers"] is not None:
                pools[status].append((index, row, move, context_sha))
    chosen, used = [], set()
    for pool in ("ALLOW", "DEFER"):
        taken = 0
        for index, row, move, context_sha in sorted(pools[pool], key=lambda x: order_key(pool, x[2]["move_id"])):
            if taken >= LIMITS[pool]:
                break
            if context_sha in used:
                continue
            used.add(context_sha)
            chosen.append((pool, index, row, move))
            taken += 1
    chosen.sort(key=lambda x: order_key("packet", x[3]["move_id"]))
    packet, selection = [], []
    for number, (pool, index, row, move) in enumerate(chosen, 1):
        packet.append({"item": number, "context": row["context"], "question": row["question"],
                       "answers": row["answers"], "new_context": move["context"], "new_answers": move["answers"]})
        selection.append({"item": number, "pool": pool, "decision": move["decision"]["status"],
                          "reason_codes": move["decision"]["reason_codes"], "input_index": index,
                          "source_id": row.get("id"), "sentence_index": move["sentence_index"],
                          "move_id": move["move_id"], "context_sha256": digest(row["context"])})
    directory.mkdir(parents=True, exist_ok=True)
    text = "".join(canonical(p) + "\n" for p in packet)
    write_atomic(directory / "packet.jsonl", text)
    document = {"schema": "nir3_swap_quality_selection", "parity": parity, "input": DEV,
                "input_sha256": digest((ROOT / DEV).read_bytes()), "seed": SEED, "limits": LIMITS,
                "pool_sizes": {k: len(v) for k, v in pools.items()}, "contexts_with_eligible_question": len(seen),
                "packet_sha256": digest(text), "code_sha256": {p: digest((ROOT / p).read_bytes()) for p in
                                                             ("nir3/context_moves.py", "scripts/nir3_swap_quality.py")},
                "items": selection}
    write_atomic(directory / "selection.json", json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return document


def statuses(label):
    """(transformation, overall) — the rubric of NIR-1 §7 with coherence among the fields of the transformation."""
    for field, values in FIELDS.items():
        if label.get(field) not in values:
            raise ValueError(f"{field} must be one of {values}")
    parts = [label["meaning"], label["answer"], label["grammar"], label["coherence"]]
    if any(p in NEGATIVE for p in parts):
        transformation = "REJECT"
    elif all(p in POSITIVE for p in parts):
        transformation = "PLAUSIBLE"
    else:
        transformation = "REVIEW"
    if label["source"] == "DEFECT":
        overall = "REJECT"
    elif label["source"] == "QUESTIONABLE" and transformation == "PLAUSIBLE":
        overall = "REVIEW"
    else:
        overall = transformation
    return transformation, overall


def share(values, target):
    return sum(v == target for v in values) / len(values) if values else None


def bootstrap(values, rng):
    return [rng.choice(values) for _ in values]


def interval(estimates):
    ordered = sorted(e for e in estimates if e is not None)
    if not ordered:
        return None
    return [round(ordered[int(0.025 * (len(ordered) - 1))], 4), round(ordered[int(0.975 * (len(ordered) - 1))], 4)]


def decide(p_allow):
    if p_allow is None:
        return "no_allow_items"
    if p_allow >= THRESHOLDS[0]:
        return "allow_in_all_profiles"
    if p_allow >= THRESHOLDS[1]:
        return "allow_in_p_wide_only"
    return "not_in_experiment"


def score(parity="even", base=OUTPUT):
    directory = base / parity
    packet_text = (directory / "packet.jsonl").read_text(encoding="utf8")
    packet_sha = digest(packet_text)
    labels = [json.loads(line) for line in (directory / "labels.jsonl").read_text(encoding="utf8").splitlines()
              if line.strip()]
    items = {json.loads(line)["item"] for line in packet_text.splitlines() if line.strip()}
    if {label["item"] for label in labels} != items or len(labels) != len(items):
        raise SystemExit("every item of the packet must have exactly one label")
    if any(label.get("packet_sha256") != packet_sha for label in labels):
        raise SystemExit("a label was written against another packet")
    for label in labels:
        if label.get("error_type") is not None and label["error_type"] not in ERROR_TYPES:
            raise SystemExit(f"unknown error type {label['error_type']}")
    selection = json.loads((directory / "selection.json").read_text(encoding="utf8"))
    pool_of = {s["item"]: s for s in selection["items"]}
    by_pool = {"ALLOW": [], "DEFER": []}
    errors = {"ALLOW": Counter(), "DEFER": Counter()}
    fields = {"ALLOW": {f: Counter() for f in FIELDS}, "DEFER": {f: Counter() for f in FIELDS}}
    for label in sorted(labels, key=lambda l: l["item"]):
        pool = pool_of[label["item"]]["pool"]
        transformation, overall = statuses(label)
        by_pool[pool].append((transformation, overall))
        if overall != "PLAUSIBLE":
            errors[pool][label.get("error_type") or "none"] += 1
        for field in FIELDS:
            fields[pool][field][label[field]] += 1
    rng = random.Random(SEED)
    result = {"schema": "nir3_swap_quality_result", "parity": parity, "packet_sha256": packet_sha,
              "labels_sha256": digest((directory / "labels.jsonl").read_bytes()),
              "reviewer": "assistant", "independent": False, "resamples": RESAMPLES, "pools": {}}
    samples = {}
    for pool, values in by_pool.items():
        overall = [o for _, o in values]
        transformation = [t for t, _ in values]
        boots = [bootstrap(overall, rng) for _ in range(RESAMPLES)] if overall else []
        samples[pool] = boots
        result["pools"][pool] = {
            "items": len(values), "plausible": share(overall, "PLAUSIBLE"), "review": share(overall, "REVIEW"),
            "reject": share(overall, "REJECT"),
            "bounds": [share(overall, "PLAUSIBLE"),
                       None if not overall else share(overall, "PLAUSIBLE") + share(overall, "REVIEW")],
            "plausible_interval": interval([share(b, "PLAUSIBLE") for b in boots]),
            "transformation_plausible": share(transformation, "PLAUSIBLE"),
            "overall": dict(Counter(overall)), "transformation": dict(Counter(transformation)),
            "fields": {f: dict(c) for f, c in fields[pool].items()}, "error_types": dict(errors[pool])}
    if samples["ALLOW"] and samples["DEFER"]:
        diffs = [share(d, "PLAUSIBLE") - share(a, "PLAUSIBLE") for a, d in zip(samples["ALLOW"], samples["DEFER"])]
        upper = interval(diffs)[1]
        result["defer_minus_allow"] = {
            "estimate": result["pools"]["DEFER"]["plausible"] - result["pools"]["ALLOW"]["plausible"],
            "interval": interval(diffs), "detectors_separate": "separate" if upper < 0 else "not_shown"}
    result["decision"] = decide(result["pools"]["ALLOW"]["plausible"])
    write_atomic(directory / "result.json", json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["select", "score"])
    cli.add_argument("--parity", default="even", choices=["even", "odd"])
    args = cli.parse_args(argv)
    if args.command == "select":
        document = select(args.parity)
        print(json.dumps({k: document[k] for k in ("pool_sizes", "contexts_with_eligible_question", "packet_sha256")}))
        print(Counter(i["pool"] for i in document["items"]))
    else:
        print(json.dumps(score(args.parity), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
