"""Re-derivation of the subchains of R2 by the current state, measured on the interacting chains of the review of NIR-3
(PLAN_NIR4.md, Задача 14; research/method.md §19.3). Descriptive: the verdicts of NIR-3 are not revised.

prepare     — copies of the prediction caches of NIR-3 of the models concerned in outputs/nir4/cache/minimize/ (the
              directories of NIR-3 are only read; new answers are added to the copies).
interaction — for each of the 442 reviewed interacting minimal states of NIR-3: its origin (the least (model,
              combination, violating state, kept moves) among the minimization records, as the packet of NIR-3 rebuilt
              the chain); the path of the violating state derived again by the current core from its export (R1 by
              move id; R2 by sentence, family, position, group and insertion); the chain minimized with the rule of
              NIR-3 (nir3/minimize.py) and with the rule of §19 (nir4/minimize.py), K_int = 4, the same model on the
              GPU with the copied cache. → outputs/nir4/minimize/interaction.json (no texts).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nir4.pipeline import dump, write_atomic  # noqa: E402
from scripts.audit_sberquad import digest  # noqa: E402

OUTPUT = ROOT / "outputs/nir4/minimize"
CACHE = ROOT / "outputs/nir4/cache/minimize"
NIR3_CACHE = ROOT / "outputs/nir3/cache"
RUNS = ROOT / "outputs/nir3/eval/runs"
REGRESSION = ROOT / "outputs/nir3/recase_regression.json"
K_INT = 4
MIN_FREE_VRAM_MIB = 3072


def reviewed_interacting():
    """The reviewed minimal states of length >= 2 (the 442 interacting ones) with their labels and the item of the
    packet of NIR-3 (class, fully_checked of its first record, origin)."""
    from scripts import nir3_eval
    regression = json.loads(REGRESSION.read_text(encoding="utf-8"))
    items = nir3_eval.review_items()
    states = []
    for state in regression["casing"] + regression["unchanged"]:
        if state["length"] < 2:
            continue
        item = items[(state["corpus"], state["state_id"])]
        model, combo, violation, indices = item["origin"]
        states.append({"corpus": state["corpus"], "state_id": state["state_id"], "input_index": state["input_index"],
                       "length": state["length"], "label": state["label"], "class": item["class"],
                       "fully_checked": item["fully_checked"],
                       "origin": {"model": model, "combo": combo, "violation_state_id": violation,
                                  "indices": list(indices)}})
    return sorted(states, key=lambda s: (s["origin"]["model"], s["corpus"], s["state_id"]))


def prepare(models):
    """Copy the cache directories of the models (every identity) into CACHE; files are added, never overwritten."""
    document = {"schema": "nir4_minimize_cache", "target": CACHE.relative_to(ROOT).as_posix(), "models": {}}
    for model in sorted(models):
        for directory in sorted(p for p in (NIR3_CACHE / model).iterdir() if p.is_dir()):
            destination = CACHE / model / directory.name
            destination.mkdir(parents=True, exist_ok=True)
            files = sorted(directory.glob("chunk-*.jsonl"))
            for file in files:
                target = destination / file.name
                if not target.exists():
                    shutil.copy2(file, target)
                elif digest(target.read_bytes()) != digest(file.read_bytes()):
                    raise SystemExit(f"{target} differs from its source")
            document["models"].setdefault(model, {})[directory.name] = {
                "from": directory.relative_to(ROOT).as_posix(), "files": len(files),
                "sha256": digest("".join(digest(f.read_bytes()) for f in files))}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_atomic(OUTPUT / "cache.json", dump(document))
    return document


def exports_and_records(corpus, model, wanted):
    """{(violation state id, combo): export} from states.jsonl and {(violation state id, combo, indices): min record}
    from minimizations.jsonl of one corpus and model."""
    directory = RUNS / corpus / model
    exports, records = {}, {}
    keys = {(w["violation_state_id"], w["combo"]) for w in wanted}
    with (directory / "states.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            export = json.loads(line)
            key = (export["chain"]["state_id"], f"{export['chain']['mode']}|{export['chain']['profile']}")
            if key in keys and key not in exports:
                exports[key] = export
    with (directory / "minimizations.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["type"] != "min":
                continue
            key = (record["violation_state_id"], record["combo"], tuple(record["minimal"]["indices"]))
            records.setdefault(key, record)
    return exports, records


def derive_violation(space, export):
    """The violating state of an export derived again on `space` by the current core (its path registered as the
    representatives); (state, None) or (None, reason)."""
    from nir3 import chain
    record = export["chain"]
    state = space.root
    for old in record["moves"]:
        if space.mode == "R1":
            move = next((m for m in space.source_moves if m["move_id"] == old["move_id"]), None)
        else:
            move = next((m for m in space.moves_of(state)
                         if (m["sentence_index"], m["family"], m["position"], m["group"]["start"], m["group"]["end"],
                             m["destination_original_offset"])
                         == (old["sentence_index"], old["family"], old["position"], old["group"]["start"],
                             old["group"]["end"], old["insertion"])), None)
        if move is None:
            return None, f"step {old['step']}: the move is not enumerated any more"
        try:
            state = chain.apply(state, move, space.max_per_sentence)
        except chain.ChainError as error:
            return None, f"step {old['step']}: {error}"
        space.representative.setdefault(state.state_id, state)
    if state.state_id != record["state_id"]:
        return None, "the derived state differs (the core after the casing patch)"
    return state, None


def summary_of(result):
    minimal = result["minimal"]
    return {"class": result["class"], "fully_checked": result["fully_checked"], "state_id": minimal["state_id"],
            "length": minimal["length"], "indices": minimal["indices"], "restarts": result["restarts"],
            "interaction_tested": result["interaction_tested"], "inapplicable": result["tests"]["inapplicable"],
            "deletions_inapplicable": result["deletions_inapplicable"]}


def measure(item, export, record, row, parse, second, oracle):
    from nir3 import minimize as nir3_minimize, search
    from nir4 import minimize as nir4_minimize
    corpus, origin = item["corpus"], item["origin"]
    mode, profile = origin["combo"].split("|")
    out = {"corpus": corpus, "state_id": item["state_id"], "label": item["label"], "origin": origin,
           "nir3_item": {"class": item["class"], "fully_checked": item["fully_checked"]},
           "nir3_record": None if record is None else {"class": record["class"],
                                                       "fully_checked": record["fully_checked"],
                                                       "state_id": record["minimal"]["state_id"]}}
    if export is None:
        out["reproduced"], out["reason"] = False, "no export of the violating state"
        return out
    space = search.Space(row, corpus, item["input_index"], mode, profile, parse,
                         [search.sentence_moves(profile, second if profile == "P-strict" else None)])
    state, reason = derive_violation(space, export)
    if state is None:
        out["reproduced"], out["reason"] = False, reason
        return out
    results = {}
    for name, minimizer in (("nir3_rule", nir3_minimize.Minimizer(space, oracle, set(), K_INT)),
                            ("nir4_rule", nir4_minimize.Minimizer(space, oracle, set(), K_INT))):
        try:
            result, _ = minimizer.minimize(state)
        except ValueError as error:  # the chain does not violate any more
            out["reproduced"], out["reason"] = False, str(error)[:120]
            return out
        results[name] = (result, minimizer)
    out["reproduced"] = True
    out["nir3_rule"] = summary_of(results["nir3_rule"][0])
    new, minimizer = results["nir4_rule"]
    out["nir4_rule"] = {**summary_of(new), "inapplicable_reasons": new["inapplicable_reasons"],
                        "inapplicable_subchains": new["inapplicable_subchains"],
                        "rules": dict(sorted(minimizer.rules.items()))}
    return out


def counts_of(items):
    done = [i for i in items if i["reproduced"]]
    def tally(rule, test):
        return sum(1 for i in done if test(i[rule]))
    fully = lambda r: r["class"] == "interaction" and r["fully_checked"] is True  # noqa: E731
    same_state = lambda i, rule: i[rule]["state_id"] == i["state_id"]  # noqa: E731
    result = {"items": len(items), "reproduced": len(done),
              "not_reproduced": dict(sorted(Counter(i["reason"] for i in items if not i["reproduced"]).items())),
              "by_mode": {m: sum(1 for i in done if i["origin"]["combo"].startswith(m)) for m in ("R1", "R2")}}
    for rule in ("nir3_rule", "nir4_rule"):
        result[rule] = {
            "interaction": tally(rule, lambda r: r["class"] == "interaction"),
            "single_step": tally(rule, lambda r: r["class"] == "single_step"),
            "fully_checked": tally(rule, fully),
            "same_minimal_state": sum(1 for i in done if same_state(i, rule)),
            "fully_checked_same_state_sound": sum(1 for i in done if fully(i[rule]) and same_state(i, rule)
                                                  and i["label"] == "sound"),
            "fully_checked_by_mode": {m: sum(1 for i in done if fully(i[rule]) and i["origin"]["combo"].startswith(m))
                                      for m in ("R1", "R2")},
            "inapplicable_subchains": sum(i[rule]["inapplicable"] for i in done)}
    new_reasons = Counter()
    for i in done:
        new_reasons.update(i["nir4_rule"]["inapplicable_reasons"])
    result["nir4_rule"]["inapplicable_reasons"] = dict(sorted(new_reasons.items()))
    rules = Counter()
    for i in done:
        rules.update(i["nir4_rule"]["rules"])
    result["nir4_rule"]["moves_by_rule"] = dict(sorted(rules.items()))
    result["nir3_item_fully_checked"] = sum(1 for i in items if i["nir3_item"]["fully_checked"])
    result["nir3_item_fully_checked_sound"] = sum(1 for i in items if i["nir3_item"]["fully_checked"]
                                                 and i["label"] == "sound")
    changed = [i for i in done if i["nir4_rule"]["class"] != i["nir3_rule"]["class"]]
    result["class_changed"] = {"items": len(changed),
                               "to": dict(sorted(Counter(i["nir4_rule"]["class"] for i in changed).items())),
                               "labels": dict(sorted(Counter(i["label"] for i in changed).items()))}
    result["minimal_changed"] = sum(1 for i in done if i["nir4_rule"]["state_id"] != i["nir3_rule"]["state_id"])
    result["became_fully_checked"] = sum(1 for i in done if fully(i["nir4_rule"]) and not fully(i["nir3_rule"]))
    result["became_fully_checked_sound"] = sum(1 for i in done if fully(i["nir4_rule"]) and not fully(i["nir3_rule"])
                                               and same_state(i, "nir4_rule") and i["label"] == "sound")
    result["lost_fully_checked"] = sum(1 for i in done if fully(i["nir3_rule"]) and not fully(i["nir4_rule"]))
    return result


def interaction():
    from nir3 import moves as mv, profiles
    from nir4 import pipeline, registry
    from scripts import nir3_eval
    from nir3.parse_cache import require_free
    require_free(ROOT)
    states = reviewed_interacting()
    groups = defaultdict(list)
    for item in states:
        groups[(item["corpus"], item["origin"]["model"])].append(item)
    prepare({model for _, model in groups})
    parse, second = mv.parser(), profiles.SecondParser()
    rows = {c: nir3_eval.rows_of(c) for c in {corpus for corpus, _ in groups}}
    started, measured, calls = time.time(), [], {}
    for (corpus, model), items in sorted(groups.items()):
        exports, records = exports_and_records(corpus, model, [i["origin"] for i in items])
        check = lambda m=model: pipeline.require_gpu({"model": m, "device": "cuda"}, MIN_FREE_VRAM_MIB)  # noqa: E731
        oracle = registry.oracle(model, "cuda", CACHE, before_load=check)
        for item in items:
            origin = item["origin"]
            export = exports.get((origin["violation_state_id"], origin["combo"]))
            record = records.get((origin["violation_state_id"], origin["combo"], tuple(origin["indices"])))
            measured.append(measure(item, export, record, rows[corpus][item["input_index"]], parse, second, oracle))
        oracle.flush()
        calls[f"{corpus}|{model}"] = {"items": len(items), "model_calls": oracle.calls, "cache_hits": oracle.hits}
        del oracle
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 — a missing torch or CUDA does not matter here
            pass
    from nir4.pipeline import code_hashes
    document = {"schema": "nir4_minimize_interaction", "rule": "research/method.md §19", "k_int": K_INT,
                "independent": False, "note": "descriptive; the verdicts of NIR-3 are not revised; labels are those "
                "of the review of NIR-3 (assistant) and belong to the reviewed states",
                "sources": {p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in (REGRESSION,)},
                "code": code_hashes(["nir3/minimize.py", "nir4/minimize.py", "scripts/nir4_minimize.py"]),
                "seconds": round(time.time() - started, 1), "oracle": calls, "counts": counts_of(measured),
                "items": measured}
    write_atomic(OUTPUT / "interaction.json", dump(document))
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(description="Повторный вывод подцепочек R2 (research/method.md §19)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="копии кэшей предсказаний НИР-3 → outputs/nir4/cache/minimize/")
    commands.add_parser("interaction", help="измерение на 442 взаимодействующих цепочках → outputs/nir4/minimize/")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        models = {s["origin"]["model"] for s in reviewed_interacting()}
        print(json.dumps({m: len(v) for m, v in prepare(models)["models"].items()}, ensure_ascii=False))
    else:
        document = interaction()
        print(json.dumps({k: v for k, v in document["counts"].items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
