"""Приёмка стражей object_fronting и verb_final на свежей выборке (research/method.md §24.9, §24.18, §24.19).

  python scripts/relabel_guards.py frame    -> outputs/relabel/guards/layer1.jsonl, frame.json (слой 1 R1 / P-strict
                                               sberquad_val_eval с кодами двух стражей; сверка с зарегистрированным)
  python scripts/relabel_guards.py sample   -> outputs/relabel/guards/units.jsonl, key.json, batches/g*.jsonl
  python scripts/relabel_guards.py check    -> проверка файлов меток a1/ (как check_a1)
  python scripts/relabel_guards.py a3       -> outputs/relabel/guards/yandex/units.jsonl (A3, описательно; llama-server)
  python scripts/relabel_guards.py read     -> outputs/relabel/guards/acceptance.json (правило §24.9, цена охвата)

Зарегистрированные файлы семестра 4 (outputs/nir4/detectors/) не меняются. Пакеты — только тексты (вслепую): ни
стража, ни половины, ни пометки. Ключ половин (key.json) до конца меток A1 не открывается.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import multiprocessing
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import relabel

OUTPUT = relabel.OUTPUT / "guards"
CORPUS = "sberquad_val_eval"
GUARDS = ("verb_final", "object_fronting")
SEED = "20261218-guards"
HALF = 60
HALVES = ("flagged", "unflagged")
BOOTSTRAP = {"seed": 20260924, "resamples": 10000}


def digest(text):
    return relabel.digest(text)


# ---- the frame -----------------------------------------------------------------------------------------------------

def frame(workers=10):
    """Layer 1 of R1 / P-strict with the codes of the two guards (scripts/nir4_detectors.py::frame_item, unchanged)."""
    from scripts import nir4_detectors as nd
    rows = relabel.read_jsonl(nd.FRAMES[CORPUS][1])
    started = time.time()
    with multiprocessing.Pool(workers, initializer=nd.init_worker, initargs=(GUARDS,)) as pool:
        records = pool.map(nd.frame_item, [(CORPUS, i, row) for i, row in enumerate(rows)], chunksize=4)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "layer1.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records),
                    encoding="utf-8", newline="\n")
    registered = relabel.read_jsonl(nd.layer_path(CORPUS))
    states = lambda recs: {(r["input_index"], s["state_id"]) for r in recs for s in r.get("layer1", [])}
    same = states(records) == states(registered)
    states_all = [s for r in records for s in r.get("layer1", [])]
    document = {"schema": "relabel_guards_frame", "definitions": "research/method.md §24.19", "corpus": CORPUS,
                "guards": list(GUARDS), "questions": len(records), "states": len(states_all),
                "same_states_as_registered": same, "seconds": round(time.time() - started, 1),
                "records": {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path.read_text(encoding="utf-8"))},
                "flagged": {g: sum(bool(s["codes"][g]) for s in states_all) for g in GUARDS},
                "flagged_any": sum(any(s["codes"][g] for g in GUARDS) for s in states_all)}
    relabel.write_json(OUTPUT / "frame.json", document)
    if not same:
        raise SystemExit("состояния слоя 1 не совпали с зарегистрированной совокупностью: остановиться и разобраться")
    return document


# ---- fresh contexts and the halves ---------------------------------------------------------------------------------

CONTEXT_FIELDS = ("context", "new_context", "transformed_context", "context_before")


def archive_contexts():
    """SHA-256 of every context text of the packets of the archive and every context_cluster of their keys (§24.19)."""
    found = set()

    def walk(value):
        if isinstance(value, dict):
            for k, v in value.items():
                if k in CONTEXT_FIELDS and isinstance(v, str):
                    found.add(digest(v))
                elif k == "context_cluster" and isinstance(v, str):
                    found.add(v)
                else:
                    walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)
    for packet, labels, _ in relabel.ARCHIVES.values():
        for row in relabel.read_jsonl(packet):
            walk(row)
        key = (ROOT / packet).parent / "key.json"
        if key.exists():
            walk(json.loads(key.read_text(encoding="utf-8")))
    return found


def order(value):
    from scripts.nir4_detectors import order as nd_order
    return nd_order(SEED, value)


def halves(records):
    """The halves of every guard from the fresh contexts in the hash order (as select_halves)."""
    from scripts import nir4_detectors as nd
    excluded = archive_contexts()
    rows = relabel.read_jsonl(nd.FRAMES[CORPUS][1])
    contexts = {digest(r["context"]) for r in rows}
    fresh = sorted(contexts - excluded, key=order)
    states = {}
    for record in records:
        for state in record.get("layer1", []):
            states.setdefault(record["context_cluster"], []).append(
                {**state, "input_index": record["input_index"], "context_cluster": record["context_cluster"]})
    chosen = {g: {h: [] for h in HALVES} for g in GUARDS}
    for context in fresh:
        if all(len(x) >= HALF for g in GUARDS for x in chosen[g].values()):
            break
        candidates = sorted(states.get(context, []), key=lambda x: order(x["state_id"]))
        for g in GUARDS:
            for h in HALVES:
                if len(chosen[g][h]) >= HALF:
                    continue
                pick = next((x for x in candidates if bool(x["codes"][g]) == (h == "flagged")), None)
                if pick is not None:
                    chosen[g][h].append(pick)
    fresh_states = [x for c in fresh for x in states.get(c, [])]
    frame_ = {"contexts": len(contexts), "excluded": len(contexts & excluded), "fresh_contexts": len(fresh),
              "fresh_states": len(fresh_states),
              "flagged_in_fresh": {g: sum(bool(x["codes"][g]) for x in fresh_states) for g in GUARDS}}
    return chosen, frame_


# ---- the units of a state (as the packets of the acceptance of semester 4 and relabel.items_of, schema chain) ---------

def units_of_view(view):
    """(source unit, [step units]) of a packet view of nir4/review.py — the branch «chain» of relabel.items_of."""
    gold_b, gold_a = view["gold_before"][0], view["gold_after"][0]
    sentence = view.get("answer_sentence_before") or f"{relabel.OPEN}{gold_b}{relabel.CLOSE}"
    source = relabel.source_unit(view["question"], relabel.mark_first(sentence, gold_b)[0]
                                 if relabel.OPEN not in sentence else sentence, gold_b)
    steps = []
    for step in view["steps"]:
        mb, found = relabel.mark_first(step["before"], gold_b)
        if found:
            ma, _ = relabel.mark_first(step["after"], gold_a)
            steps.append(relabel.step_unit(mb, ma, view["question"], gold_b, gold_a))
        else:
            steps.append(relabel.step_unit(step["before"], step["after"]))
    return source, steps


def view_job(job):
    from scripts import nir4_detectors as nd
    return nd.view_item(job)


def sample():
    """The halves, the units and the blind batches (§24.19); the key of the halves in key.json."""
    from scripts import nir4_detectors as nd
    records = relabel.read_jsonl(OUTPUT / "layer1.jsonl")
    if digest((OUTPUT / "layer1.jsonl").read_text(encoding="utf-8")) != \
            json.loads((OUTPUT / "frame.json").read_text(encoding="utf-8"))["records"]["sha256"]:
        raise SystemExit("layer1.jsonl не совпадает с frame.json")
    chosen, frame_ = halves(records)
    rows = relabel.read_jsonl(nd.FRAMES[CORPUS][1])
    states = {}
    for g in GUARDS:
        for h in HALVES:
            for x in chosen[g][h]:
                states.setdefault(x["state_id"], x)
    with multiprocessing.Pool(min(10, len(states)), initializer=nd.init_worker, initargs=(GUARDS,)) as pool:
        views = pool.map(view_job, [(x["input_index"], rows[x["input_index"]], sid) for sid, x in sorted(states.items())])
    archive_units = {u["id"]: u for u in relabel.read_jsonl(relabel.OUTPUT / "units.jsonl")}
    units, items = {}, {}
    for (sid, x), view in zip(sorted(states.items()), views):
        source, steps = units_of_view(view)
        if len(steps) != 1:
            raise SystemExit(f"состояние {sid[:12]}…: шагов {len(steps)}, ожидался один")
        for unit in (source, steps[0]):
            units.setdefault(unit["id"], unit)
        items[sid] = {"state_id": sid, "input_index": x["input_index"], "context_cluster": x["context_cluster"],
                      "source": source["id"], "step": steps[0]["id"], "family": x["family"],
                      "codes": {g: x["codes"][g] for g in GUARDS}}
    in_archive = sorted(u for u in units if u in archive_units)
    to_label = sorted((u for u in units if u not in archive_units), key=relabel.order_key)
    batches = [to_label[i:i + relabel.BATCH_SIZE] for i in range(0, len(to_label), relabel.BATCH_SIZE)]
    (OUTPUT / "batches").mkdir(parents=True, exist_ok=True)
    for n, batch in enumerate(batches, 1):  # the whole unit, as scripts/relabel.py::build_packet writes it
        relabel.write_jsonl(OUTPUT / "batches" / f"g{n:03d}.jsonl", [units[u] for u in batch])
    relabel.write_jsonl(OUTPUT / "units.jsonl", [units[u] for u in sorted(units)])
    key = {"schema": "relabel_guards_key", "definitions": "research/method.md §24.19", "seed": SEED, "half": HALF,
           "frame": frame_, "halves": {g: {h: [x["state_id"] for x in chosen[g][h]] for h in HALVES} for g in GUARDS},
           "items": items, "units_in_archive": in_archive,
           "batches": {f"g{n:03d}": len(b) for n, b in enumerate(batches, 1)}}
    relabel.write_json(OUTPUT / "key.json", key)
    return {"states": len(states), "units": len(units), "in_archive": len(in_archive), "to_label": len(to_label),
            "batches": key["batches"], "halves": {g: {h: len(v) for h, v in key["halves"][g].items()} for g in GUARDS},
            "frame": frame_}


# ---- the labels and the reading ------------------------------------------------------------------------------------

def guard_units():
    return {u["id"]: u for u in relabel.read_jsonl(OUTPUT / "units.jsonl")}


def check():
    """The files of the labels of A1 (a1/g*.jsonl): ids of the batches, values of the rubric, no repeats."""
    units = guard_units()
    labels, repeats, problems, missing = relabel.read_annotator(OUTPUT / "a1", units)
    key = json.loads((OUTPUT / "key.json").read_text(encoding="utf-8"))
    missing = [u for u in missing if u not in key["units_in_archive"]]
    return {"labelled": len(labels), "missing": len(missing), "problems": problems[:20], "problem_count": len(problems),
            "verdicts": dict(Counter(relabel.unit_verdict(units[u], e) for u, e in labels.items()))}


def verdicts(name="a1"):
    """{unit id: verdict} of the units of the sample: the labels of the batches and, for the units of the archive, the
    labels of the archive (§24.19)."""
    units = guard_units()
    labels, _, problems, missing = relabel.read_annotator(OUTPUT / name, units)
    archive = {r["id"]: r["verdict"] for r in relabel.read_jsonl(relabel.OUTPUT / f"{name}_units.jsonl")}
    out = {u: relabel.unit_verdict(units[u], e) for u, e in labels.items()}
    for u in units:
        if u not in out and u in archive:
            out[u] = archive[u]
    if problems or set(out) != set(units):
        raise SystemExit(f"метки неполны или с ошибками: {len(problems)} ошибок, нет {len(set(units) - set(out))}")
    return out


def unfit(item, verdict):
    """§24.19: the move not «good» or the source «bad»."""
    return verdict[item["step"]] != relabel.GOOD or verdict[item["source"]] == relabel.BAD


def reading_key(key, verdict):
    """The key and the labels in the form of scripts/nir4_detectors.py::acceptance_reading (§24.19)."""
    from scripts import nir4_detectors as nd
    items = [{"item": sid, "context_cluster": x["context_cluster"], "codes": x["codes"]} for sid, x in key["items"].items()]
    fresh = key["frame"]["flagged_in_fresh"]
    reading = {"detectors": list(GUARDS), "halves": key["halves"],
               "too_few": {g: fresh[g] < nd.MIN_FLAGGED for g in GUARDS},
               "frame": {"flagged_in_frame": fresh,
                         "unflagged_in_frame": {g: key["frame"]["fresh_states"] - fresh[g] for g in GUARDS}},
               "items": items}
    labels = {sid: {"label": "defective_move" if unfit(x, verdict) else "sound"} for sid, x in key["items"].items()}
    return reading, labels


def read():
    from scripts import nir4_detectors as nd
    key = json.loads((OUTPUT / "key.json").read_text(encoding="utf-8"))
    frame_ = json.loads((OUTPUT / "frame.json").read_text(encoding="utf-8"))
    out = {"schema": "relabel_guards_acceptance", "definitions": "research/method.md §24.9, §24.18, §24.19",
           "independent": False, "rule": "p1 >= 0.5 and the lower bound of the interval of p1 - p0 above 0", "labellings": {}}
    given = {name: verdicts(name) for name in ("a1", "yandex") if (OUTPUT / name).exists()}
    if len(given) == 2:  # the consensus of A1 and A3 (§24.7, §24.12), descriptive
        given["consensus"] = {u: relabel.consensus_verdict([given["a1"][u], given["yandex"][u]]) for u in given["a1"]}
    for name, verdict in given.items():
        reading, labels = reading_key(key, verdict)
        result = json.loads(json.dumps(nd.acceptance_reading(reading, labels)))
        out["labellings"][name] = {g: {"p1": result[g]["main"]["flagged"]["share"],
                                       "p0": result[g]["main"]["unflagged"]["share"],
                                       "difference": result[g]["main"]["difference"],
                                       "interval": result[g]["main"]["interval"], "accepted": result[g]["accepted"],
                                       "flagged": result[g]["main"]["flagged"], "unflagged": result[g]["main"]["unflagged"]}
                                   for g in GUARDS}
    states = frame_["states"]
    out["cost"] = {g: {"deferred_states": frame_["flagged"][g], "share_of_layer1": round(frame_["flagged"][g] / states, 4),
                       "fit_among_deferred": round(1 - out["labellings"]["a1"][g]["p1"], 4)} for g in GUARDS}
    out["cost"]["both"] = {"deferred_states": frame_["flagged_any"],
                           "share_of_layer1": round(frame_["flagged_any"] / states, 4)}
    out["accepted"] = [g for g in GUARDS if out["labellings"]["a1"][g]["accepted"]]
    relabel.write_json(OUTPUT / "acceptance.json", out)
    return out


def a3():
    """A3 (YandexGPT-5-Lite-8B, as scripts/relabel_llm.py run --model yandex --task units) on the units of the sample ->
    outputs/relabel/guards/yandex/units.jsonl; the run itself is unchanged, only its list of jobs is these units."""
    from unittest import mock
    from scripts import relabel_llm as llm
    def jobs(task):
        out = []
        for unit in relabel.read_jsonl(OUTPUT / "units.jsonl"):
            prompt, fields = llm.unit_request(unit)
            out.append((unit["id"], prompt, llm.schema(fields)))
        return out
    with mock.patch.object(llm, "jobs", jobs):
        return llm.run("yandex", "units", output=OUTPUT / "yandex" / "units.jsonl")


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="command", required=True)
    for name in ("frame", "sample", "check", "a3", "read"):
        sub.add_parser(name)
    args = cli.parse_args()
    result = {"frame": frame, "sample": sample, "check": check, "a3": a3, "read": read}[args.command]()
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
