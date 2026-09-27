"""Selection of QA candidates for the main-experiment review (research/main_experiment_protocol.md).

Frozen with the protocol in З16: every choice is a SHA-256 order under a fixed seed, sizes and caps
are fixed, nothing is replaced after viewing. The packet hides methods, families and decisions; the
key that links packet items to methods is written to a separate file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

METHODS = ("M0", "M1", "M2", "M2+S", "M2+L")
HISTORICAL_FAMILIES = ("time_group_move", "argument_group_move")
SEED = "nir1-main-2026-09-24"
MAIN_SIZE = 150
STRATUM_CAPS = {"lexicon": 30, "new_families": 15, "subtree": 15}
CONTROL_SIZES = {"DEFER": 25, "REJECT": 25}

# Rubric (protocol, section «Рубрика»): three-valued fields, statuses derived mechanically.
FIELDS = {"source": ("OK", "QUESTIONABLE", "DEFECT"),
          "meaning": ("SAME", "UNSURE", "CHANGED"),
          "answer": ("CORRECT", "UNSURE", "WRONG"),
          "grammar": ("OK", "UNSURE", "BROKEN")}
ERROR_TYPES = ("meaning_shift", "scope", "attachment", "answer_boundary", "proper_name_case", "punctuation",
               "agreement", "discourse", "source_defect", "other")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def order(purpose, key):
    return (digest(f"{SEED}/{purpose}\n{key}"), key)


def test_key(record, candidate):
    """One QA test: source QA (question and annotations) + transformed context + mapped answer starts."""
    starts = ",".join(str(a.get("start")) for a in candidate.get("mapped_answers") or [])
    return f"{record['source_sha256']}:{candidate['context_sha256']}:{starts}"


RANK = {"ALLOW": 0, "DEFER": 1, "REJECT": 2}


def read_run(path):
    """{key: summary} for every test of one run; context = cluster for dependence.

    Two derivations of one method can give the same test (e.g. a time group moved to the predicate
    and the adjacent place group moved to the sentence start). The test is one; the method provides
    it when any derivation is ALLOW, and the best derivation describes it."""
    tests = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            source = record["source"]
            for candidate in record.get("candidates") or []:
                key = test_key(record, candidate)
                status = candidate["decision"]["status"]
                if key in tests:
                    tests[key]["derivations"] += 1
                    if RANK[status] >= RANK[tests[key]["status"]]:
                        continue
                derivations = tests[key]["derivations"] if key in tests else 1
                tests[key] = {"status": status, "derivations": derivations,
                              "reason_codes": candidate["decision"]["reason_codes"],
                              "family": candidate.get("family"), "position": candidate.get("position"),
                              "context_cluster": digest(source["context"]), "source_id": source.get("id"),
                              "input_index": record["input_index"],
                              "item": {"context": source["context"], "question": source["question"],
                                       "answers": [{"text": t, "start": s} for t, s in
                                                   zip(source["answers"]["text"], source["answers"]["answer_start"])],
                                       "new_context": candidate["context"],
                                       "new_answers": [{"text": a.get("text"), "start": a.get("start")}
                                                       for a in candidate["mapped_answers"]]}}
    return tests


def select(runs):
    """runs: {method: {key: summary}} for all METHODS on one corpus. Returns the selection document."""
    if set(runs) != set(METHODS):
        raise ValueError(f"Need runs for {METHODS}")
    allowed = {m: {k for k, t in runs[m].items() if t["status"] == "ALLOW"} for m in METHODS}
    union = set().union(*allowed.values())
    info = {}
    for m in METHODS:
        for k, t in runs[m].items():
            info.setdefault(k, t)
    strata = {"lexicon": allowed["M2+L"] - allowed["M2"],
              "new_families": {k for k in union if info[k]["family"] not in HISTORICAL_FAMILIES},
              "subtree": allowed["M2"] - allowed["M2+S"]}
    chosen = {"main": sorted(union, key=lambda k: order("main", k))[:MAIN_SIZE]}
    for name, pool in strata.items():
        chosen[name] = sorted(pool, key=lambda k: order(name, k))[:STRATUM_CAPS[name]]
    never = {k for k in info if k not in union}
    pools = {"DEFER": {k for k in never if any(runs[m].get(k, {}).get("status") == "DEFER" for m in METHODS)}}
    pools["REJECT"] = never - pools["DEFER"]
    used, controls = set(), {"DEFER": [], "REJECT": []}
    for kind in ("DEFER", "REJECT"):  # at most one control per context, DEFER first
        for k in sorted(pools[kind], key=lambda k: order(f"controls/{kind}", k)):
            if len(controls[kind]) == CONTROL_SIZES[kind]:
                break
            if info[k]["context_cluster"] not in used:
                controls[kind].append(k)
                used.add(info[k]["context_cluster"])
    shortfall = sum(CONTROL_SIZES.values()) - sum(map(len, controls.values()))
    for kind in ("DEFER", "REJECT"):  # a short pool is filled from the other one, still one per context
        for k in sorted(pools[kind], key=lambda k: order(f"controls/{kind}", k)):
            if shortfall == 0:
                break
            if k not in controls[kind] and info[k]["context_cluster"] not in used:
                controls[kind].append(k)
                used.add(info[k]["context_cluster"])
                shortfall -= 1
    chosen["controls_defer"], chosen["controls_reject"] = controls["DEFER"], controls["REJECT"]
    selected = sorted(set().union(*map(set, chosen.values())), key=lambda k: order("order", k))
    items = []
    for number, k in enumerate(selected, 1):
        items.append({"item": f"R{number:03d}", "key": k,
                      "samples": [name for name, keys in chosen.items() if k in keys],
                      "methods": {m: runs[m][k]["status"] if k in runs[m] else None for m in METHODS},
                      "family": info[k]["family"], "position": info[k]["position"],
                      "context_cluster": info[k]["context_cluster"], "source_id": info[k]["source_id"],
                      "input_index": info[k]["input_index"]})
    sizes = {"candidates": len(info), "union_allowed": len(union), "never_allowed": len(never),
             **{f"allowed_{m}": len(allowed[m]) for m in METHODS},
             **{f"stratum_{name}": len(pool) for name, pool in strata.items()},
             **{f"control_pool_{kind}": len(pool) for kind, pool in pools.items()},
             "selected_items": len(items)}
    probabilities = {"main": min(1.0, MAIN_SIZE / len(union)) if union else None,
                     **{name: min(1.0, STRATUM_CAPS[name] / len(pool)) if pool else None
                        for name, pool in strata.items()}}
    packet = [{"item": it["item"], **info[it["key"]]["item"]} for it in items]
    return {"seed": SEED, "sizes": sizes, "inclusion_probabilities": probabilities,
            "samples": {name: sorted(keys) for name, keys in chosen.items()}, "items": items}, packet


def statuses(review):
    """(transformation_status, overall_status) from the four rubric fields."""
    for field, values in FIELDS.items():
        if review.get(field) not in values:
            raise ValueError(f"{field} must be one of {values}")
    parts = [review["meaning"], review["answer"], review["grammar"]]
    if any(p in ("CHANGED", "WRONG", "BROKEN") for p in parts):
        transformation = "REJECT"
    elif all(p in ("SAME", "CORRECT", "OK") for p in parts):
        transformation = "PLAUSIBLE"
    else:
        transformation = "REVIEW"
    if review["source"] == "DEFECT":
        overall = "REJECT"
    elif review["source"] == "QUESTIONABLE" and transformation == "PLAUSIBLE":
        overall = "REVIEW"
    else:
        overall = transformation
    return transformation, overall


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", action="append", required=True, metavar="METHOD=PATH",
                     help="Result JSONL of one method; give all of " + ", ".join(METHODS))
    cli.add_argument("--output", required=True, type=Path, help="Directory for selection.json and packet.jsonl")
    args = cli.parse_args()
    paths = dict(item.split("=", 1) for item in args.run)
    selection, packet = select({m: read_run(p) for m, p in paths.items()})
    selection["runs"] = {m: {"path": p, "sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()}
                         for m, p in sorted(paths.items())}
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("selection.json", "packet.jsonl"):
        if (args.output / name).exists():
            cli.error(f"{args.output / name} exists; a selection is never redrawn")
    (args.output / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=1) + "\n",
                                                encoding="utf-8", newline="\n")
    (args.output / "packet.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in packet),
                                              encoding="utf-8", newline="\n")
    print(json.dumps(selection["sizes"], ensure_ascii=False))


if __name__ == "__main__":
    main()
