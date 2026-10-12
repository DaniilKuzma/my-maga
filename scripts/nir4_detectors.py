"""Risk detectors of semester 4 for the defect classes of the review of NIR-3 (PLAN_NIR4.md, задачи 9–13;
research/method.md §18).

classes   — the reproduction sets of the classes A, B and V among the 198 labels "defective move" of the review of
            NIR-3 (outputs/nir3/eval/review/labels.jsonl), fixed before any detector is written (Задача 9). Each label
            is assigned to the classes by the mechanism of its first defective step as the note describes it
            (method.md §18.3–18.5); a note naming two mechanisms enters both classes; the class "casing" is the
            regression set of the casing rule (outputs/nir3/recase_regression.json). The assignment is the assistant's
            (independent: false); the notes themselves are not copied (they quote the evaluation corpora).
dev       — the counters of the detectors on the development part (задачи 10–12): the states of length 1 of the space
            S(D) in R1 with the profile P-strict (nir3/search.py::Space, layer 1) for all 773 questions of
            data/sberquad_val_dev.jsonl — how many the detectors move from ALLOW to DEFER, by code, family and position;
            the codes on every move of the source by its profile status. Records without texts:
            outputs/nir4/detectors/dev/layer1.jsonl (not in git, reproducible), summary — dev.json.
reproduce — the reproduction on the 748 labelled states of the review of NIR-3 (descriptive, method.md §18.1): every
            state is derived again by the current core (as scripts/nir4_patch.py::rederive, one export per mode it
            was found in), every step is checked on the parses of the text its move was enumerated on (R1: the
            source; R2: the state before the step); counted — flagged at the first defective step of the class
            states, at any step of the sound ones. Summary — outputs/nir4/detectors/reproduction.json.
No model is called: only the parsers (CPU).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nir4.pipeline import dump, write_atomic  # noqa: E402
from scripts.audit_sberquad import digest  # noqa: E402

OUTPUT = ROOT / "outputs/nir4/detectors"
LABELS = ROOT / "outputs/nir3/eval/review/labels.jsonl"
KEY = ROOT / "outputs/nir3/eval/review/key.json"
REGRESSION = ROOT / "outputs/nir3/recase_regression.json"
CLASSES = ("A", "B", "V")
NAMES = {"A": "predicate_attachment", "B": "group_integrity", "V": "coordination"}
# Assigned by the assistant from the notes of the review of NIR-3, by the mechanism of the first defective step
# (research/method.md §18.1); written on 06.10.2026 before any detector code.
ASSIGNMENT = {
    "A": ("N0009 N0031 N0034 N0040 N0041 N0053 N0059 N0087 N0096 N0098 N0104 N0127 N0181 N0195 N0226 N0230 N0237 "
          "N0250 N0274 N0290 N0310 N0315 N0320 N0337 N0343 N0347 N0362 N0374 N0408 N0464 N0468 N0490 N0492 N0500 "
          "N0506 N0572 N0576 N0597"),
    "B": ("N0008 N0010 N0065 N0102 N0149 N0156 N0162 N0167 N0168 N0174 N0182 N0189 N0222 N0228 N0234 N0261 N0294 "
          "N0301 N0302 N0308 N0324 N0348 N0354 N0355 N0385 N0387 N0394 N0395 N0399 N0401 N0407 N0431 N0483 N0488 "
          "N0498 N0514 N0526 N0527 N0568 N0574"),
    "V": ("N0023 N0029 N0051 N0097 N0122 N0141 N0160 N0185 N0186 N0198 N0202 N0205 N0214 N0221 N0238 N0276 N0306 "
          "N0313 N0322 N0365 N0403 N0432 N0452 N0477 N0480 N0532 N0538 N0539 N0545 N0598 N0599"),
}
RULE = ("each label 'defective move' of the review of NIR-3 is assigned to the classes A, B, V by the mechanism of its "
        "first defective step as its note describes it (research/method.md §18.3–18.5); a note naming two mechanisms "
        "enters both classes; 'casing' is the regression set of the casing rule; the rest is 'other'")


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_classes():
    labels = read_jsonl(LABELS)
    key = json.loads(KEY.read_text(encoding="utf-8"))
    regression = json.loads(REGRESSION.read_text(encoding="utf-8"))
    states = {i["review_item"]: i for i in key["items"] if i.get("review_item")}
    defective = {r["item"]: r for r in labels if r["label"] == "defective_move"}
    assigned = {name: sorted(ids.split()) for name, ids in ASSIGNMENT.items()}
    casing = sorted(r["review_item"] for r in regression["casing"])
    for name, ids in [*assigned.items(), ("casing", casing)]:
        unknown = [i for i in ids if i not in defective]
        if unknown or len(set(ids)) != len(ids):
            raise ValueError(f"class {name}: not a defective label or repeated: {unknown}")
    members = {name: set(ids) for name, ids in [*assigned.items(), ("casing", casing)]}
    items = []
    for item in sorted(defective):
        state = states[item]
        classes = [name for name in ("casing", *CLASSES) if item in members[name]] or ["other"]
        items.append({"review_item": item, "state_id": state["state_id"], "corpus": state["corpus"],
                      "input_index": state["input_index"], "length": state["length"],
                      "first_defective_move": defective[item]["move"], "classes": classes})
    counts = {name: len(members[name]) for name in ("casing", *CLASSES)}
    counts.update(defective=len(items), other=sum(i["classes"] == ["other"] for i in items),
                  several=sum(len(i["classes"]) > 1 for i in items))
    pairs = {f"{a}+{b}": len(members[a] & members[b]) for a in ("casing", *CLASSES) for b in ("casing", *CLASSES)
             if a < b and members[a] & members[b]}
    return {"schema": "nir4_detector_classes", "task": "Задача 9", "independent": False, "rule": RULE,
            "detectors": NAMES,
            "sources": {path.relative_to(ROOT).as_posix(): digest(path.read_bytes())
                        for path in (LABELS, KEY, REGRESSION)},
            "counts": counts, "overlaps": pairs,
            "classes": {name: sorted(members[name]) for name in ("casing", *CLASSES)}, "items": items}


# ---- the workers (one parser and one second parser per process, as scripts/nir3_eval.py) -------------------------

WORKER = {}
WORKERS = 10
DEV = "sberquad_val_dev"
DEV_FILE = ROOT / "data/sberquad_val_dev.jsonl"
LAYER = OUTPUT / "dev" / "layer1.jsonl"


def init_worker(names):
    from nir3 import moves as mv, profiles
    WORKER["parse"], WORKER["second"], WORKER["names"] = mv.parser(), profiles.SecondParser(), tuple(names)


def detector_names(requested=None):
    from nir4.detectors import detectors
    available = tuple(detectors())
    names = tuple(requested) if requested else available
    unknown = [n for n in names if n not in available]
    if unknown:
        raise SystemExit(f"неизвестные детекторы: {', '.join(unknown)}; есть: {', '.join(available)}")
    return names


def codes_of(text, moves):
    """{move_id: {detector: [codes]}} of moves enumerated on `text`, with the parses of the worker."""
    from nir4.detectors import check_move, shared_segmentation
    parsed, secondary = WORKER["parse"].parse(text), WORKER["second"].parse(text)
    if not shared_segmentation(parsed, secondary):
        raise ValueError("Shared segmentation differs; detectors aborted")
    return {m["move_id"]: check_move(parsed, secondary, m, WORKER["names"]) for m in moves}


def frame_item(job):
    """The layer 1 of S(D) in R1 / P-strict of one question and the codes of the detectors on its moves; for every
    move also the decision of the generator, for the question the sentence of its first annotation (the tests of the
    generator S2 are the moves of that sentence, nir3/moves.py)."""
    from nir3 import moves as mv, search
    corpus, index, row = job
    space = search.Space(row, corpus, index, "R1", "P-strict", WORKER["parse"],
                         [search.sentence_moves("P-strict", WORKER["second"])])
    record = {"input_index": index, "context_cluster": digest(row["context"]), "eligible": space.root is not None}
    if space.root is None:
        return record
    layer = space.traverse(1)[0]
    moves = {m["move_id"]: m for m in space.source_moves}
    codes = codes_of(row["context"], space.source_moves)
    checks = mv.source_checks(row, WORKER["parse"].parse(row["context"]))
    record["first_sentence"] = checks[0]["sentence_index"] if checks and checks[0]["status"] == "ELIGIBLE" else None
    record["moves"] = [{"move_id": m["move_id"], "family": m["family"], "position": m["position"],
                        "sentence_index": m["sentence_index"], "status": m["profile_status"],
                        "generator_status": m["decision"]["status"], "codes": codes[m["move_id"]]}
                       for m in space.source_moves]
    record["layer1"] = []
    for state in layer:
        move = moves[state.moves[0]["move_id"]]
        record["layer1"].append({"state_id": state.state_id, "move_id": move["move_id"], "family": move["family"],
                                 "position": move["position"], "sentence_index": move["sentence_index"],
                                 "answer_sentence": move["answer_sentence"],
                                 "generator_status": move["decision"]["status"], "codes": codes[move["move_id"]]})
    return record


def share(part, whole):
    return round(part / whole, 4) if whole else None


def dev_summary(records, names):
    """Counters of dev.json: layer 1 (the coverage of method.md §18.7) and all moves of the sources."""
    eligible = [r for r in records if r["eligible"]]
    states = [s for r in eligible for s in r["layer1"]]
    with_states = [r for r in eligible if r["layer1"]]
    summary = {"questions": len(records), "eligible": len(eligible), "questions_with_layer1": len(with_states),
               "layer1_states": len(states), "detectors": {}}
    for name in (*names, "together"):
        fired = (lambda s: any(s["codes"][n] for n in names)) if name == "together" else (lambda s: bool(s["codes"][name]))
        flagged = [s for s in states if fired(s)]
        by = lambda key: {k: {"states": n, "flagged": sum(1 for s in flagged if s[key] == k),  # noqa: E731
                              "share": share(sum(1 for s in flagged if s[key] == k), n)}
                          for k, n in sorted(Counter(s[key] for s in states).items())}
        pairs = Counter(f"{s['family']}|{s['position']}" for s in states)
        flagged_pairs = Counter(f"{s['family']}|{s['position']}" for s in flagged)
        entry = {"flagged": len(flagged), "share": share(len(flagged), len(states)),
                 "by_family": by("family"), "by_position": by("position"),
                 "by_family_position": {k: {"states": n, "flagged": flagged_pairs[k], "share": share(flagged_pairs[k], n)}
                                        for k, n in sorted(pairs.items())},
                 "answer_sentence": {str(v): {"states": n, "flagged": sum(1 for s in flagged if s["answer_sentence"] == v)}
                                     for v, n in sorted(Counter(s["answer_sentence"] for s in states).items())},
                 "questions_losing_all": sum(1 for r in with_states if all(fired(s) for s in r["layer1"])),
                 "questions_with_flagged": sum(1 for r in with_states if any(fired(s) for s in r["layer1"]))}
        if name != "together":
            entry["by_code"] = dict(sorted(Counter(c for s in states for c in s["codes"][name]).items()))
            moves = [m for r in eligible for m in r["moves"]]
            entry["all_moves_by_status"] = {
                status: {"moves": n, "flagged": sum(1 for m in moves if m["status"] == status and m["codes"][name])}
                for status, n in sorted(Counter(m["status"] for m in moves).items())}
        summary["detectors"][name] = entry
    # descriptive (method.md §18.7): the ALLOW tests of the generator S2 — the moves of the sentence of the first
    # annotation with the generator decision ALLOW (before the checks of P-strict)
    tests = [m for r in eligible for m in r["moves"]
             if m["sentence_index"] == r["first_sentence"] and m["generator_status"] == "ALLOW"]
    summary["generator_s2_allow"] = {"tests": len(tests), "questions": len({r["input_index"] for r in eligible if any(
        m["sentence_index"] == r["first_sentence"] and m["generator_status"] == "ALLOW" for m in r["moves"])}),
        "flagged": {name: sum(1 for m in tests if (any(m["codes"][n] for n in names) if name == "together"
                                                   else m["codes"][name])) for name in (*names, "together")}}
    return summary


FRAMES = {DEV: ("dev", DEV_FILE), "sberquad_val_eval": ("eval", ROOT / "data/sberquad_val_eval.jsonl")}


def layer_path(corpus):
    return OUTPUT / FRAMES[corpus][0] / "layer1.jsonl"


def frame(corpus, names, workers=WORKERS):
    """Layer 1 of R1 / P-strict with the codes of the detectors for every question of a corpus: the counters of the
    development part (dev.json) or the frame and the coverage of the evaluation part (eval.json; counts only)."""
    from nir3.parse_cache import require_free
    from nir4.pipeline import code_hashes
    require_free(ROOT)
    label, path = FRAMES[corpus]
    rows = read_jsonl(path)
    started = time.time()
    with multiprocessing.Pool(workers, initializer=init_worker, initargs=(names,)) as pool:
        records = pool.map(frame_item, [(corpus, i, row) for i, row in enumerate(rows)], chunksize=4)
    layer = layer_path(corpus)
    layer.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(layer, "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records))
    document = {"schema": f"nir4_detectors_{label}", "corpus": corpus, "corpus_sha256": digest(path.read_bytes()),
                "frame": "layer 1 of S(D), R1, P-strict (research/method.md §18.7)", "detectors": list(names),
                "code": code_hashes(["nir4/detectors/*.py", "scripts/nir4_detectors.py"]),
                "records": {"path": layer.relative_to(ROOT).as_posix(), "sha256": digest(layer.read_bytes())},
                "seconds": round(time.time() - started, 1), "counts": dev_summary(records, names)}
    write_atomic(OUTPUT / f"{label}.json", dump(document))
    return document


# ---- reproduction on the labelled states of NIR-3 ------------------------------------------------------------------

def labelled_states():
    """The 748 labelled states of the review of NIR-3 with their labels (the regression set of Задача 23 lists them
    all) and the classes of classes.json."""
    regression = json.loads(REGRESSION.read_text(encoding="utf-8"))
    classes = json.loads((OUTPUT / "classes.json").read_text(encoding="utf-8"))
    by_item = {i["review_item"]: i["classes"] for i in classes["items"]}
    states = []
    for state in regression["casing"] + regression["unchanged"]:
        states.append({**{k: state[k] for k in ("review_item", "corpus", "input_index", "state_id", "length", "found",
                                                "label", "first_defective_move")},
                       "classes": by_item.get(state["review_item"], []) if state["label"] == "defective_move" else []})
    return states


def derive_steps(export, rows):
    """The full moves of the steps of a minimal state of NIR-3, enumerated again by the current core on the text of
    each step (R1: by move id on the source; R2: by sentence, family, position, group and insertion on the state
    before the step), and the texts they are enumerated on; (None, reason) if a step is not enumerated any more."""
    from nir3 import chain, moves as mv
    record = export["chain"]
    row = rows[record["corpus"]][export["input_index"]]
    state = chain.State.initial(row, record["corpus"], export["input_index"], record["mode"], record["profile"])
    steps = []
    for old in record["moves"]:
        text_row, base = (row, state.source_sha256) if record["mode"] == "R1" else (state.row(), state.state_id)
        enumerated = mv.enumerate_moves(text_row, WORKER["parse"], sentences=[old["sentence_index"]], base=base)["moves"]
        if record["mode"] == "R1":
            move = next((m for m in enumerated if m["move_id"] == old["move_id"]), None)
        else:
            move = next((m for m in enumerated if (m["sentence_index"], m["family"], m["position"], m["group"]["start"],
                                                   m["group"]["end"], m["destination_original_offset"])
                         == (old["sentence_index"], old["family"], old["position"], old["group"]["start"],
                             old["group"]["end"], old["insertion"])), None)
        if move is None:
            return None, f"step {old['step']}: the move is not enumerated any more"
        steps.append((text_row["context"], move, old))
        try:
            state = chain.apply(state, move)
        except chain.ChainError as error:
            return None, f"step {old['step']}: {error}"
    return steps, None


def reproduce_item(job):
    state, exports = job
    rows = WORKER.setdefault("rows", {})
    if not rows:
        from scripts import nir3_eval
        rows.update({c: nir3_eval.rows_of(c) for c in ("sberquad_val_eval", "xquad_ru", "sberquad_train_free")})
    result = {"state_id": state["state_id"], "modes": {}}
    for mode, export in exports.items():
        steps, error = derive_steps(export, rows)
        if error:
            result["modes"][mode] = {"error": error}
            continue
        result["modes"][mode] = {"steps": [{"step": old["step"], "family": move["family"], "position": move["position"],
                                            "generator_status": move["decision"]["status"],
                                            "codes": codes_of(text, [move])[move["move_id"]]}
                                           for text, move, old in steps]}
    return result


def reproduction_summary(states, results, names):
    def fired_at(result, step, name):
        """Flagged at a step in at least one mode / in every mode the state was derived in."""
        flags = [any(s["codes"][name] for s in m["steps"] if step is None or s["step"] == step)
                 for m in result["modes"].values() if "steps" in m]
        return (any(flags), bool(flags) and all(flags))

    groups = {"A": lambda s: "A" in s["classes"], "B": lambda s: "B" in s["classes"], "V": lambda s: "V" in s["classes"],
              "casing": lambda s: "casing" in s["classes"], "other": lambda s: s["classes"] == ["other"],
              "defective": lambda s: s["label"] == "defective_move", "sound": lambda s: s["label"] == "sound",
              "ambiguous": lambda s: s["label"] == "ambiguous"}
    by_id = {r["state_id"]: r for r in results}
    summary = {"states": len(states),
               "derived": sum(1 for r in results if any("steps" in m for m in r["modes"].values())),
               "errors": sorted({m["error"] for r in results for m in r["modes"].values() if "error" in m}),
               "detectors": {}}
    for name in names:
        entry = {}
        for group, member in groups.items():
            chosen = [s for s in states if member(s)]
            at_step = [fired_at(by_id[s["state_id"]], s["first_defective_move"], name) for s in chosen
                       if s["first_defective_move"] is not None]
            any_step = [fired_at(by_id[s["state_id"]], None, name) for s in chosen]
            row = {"states": len(chosen),
                   "flagged_any_step": sum(a for a, _ in any_step), "flagged_any_step_every_mode": sum(b for _, b in any_step),
                   "by_length": {str(k): {"states": n, "flagged_any_step": sum(
                       fired_at(by_id[s["state_id"]], None, name)[0] for s in chosen if min(s["length"], 3) == k)}
                       for k, n in sorted(Counter(min(s["length"], 3) for s in chosen).items())}}
            if at_step:
                row["flagged_first_defective_step"] = sum(a for a, _ in at_step)
                row["flagged_first_defective_step_every_mode"] = sum(b for _, b in at_step)
                statuses = Counter()
                flagged_statuses = Counter()
                codes = Counter()
                for s in chosen:
                    for mode in by_id[s["state_id"]]["modes"].values():
                        step = next((x for x in mode.get("steps", []) if x["step"] == s["first_defective_move"]), None)
                        if step is not None:
                            statuses[step["generator_status"]] += 1
                            flagged_statuses[step["generator_status"]] += bool(step["codes"][name])
                            codes.update(step["codes"][name])
                            break
                row["first_defective_step_by_generator_status"] = {
                    k: {"states": n, "flagged": flagged_statuses[k]} for k, n in sorted(statuses.items())}
                row["codes_at_first_defective_step"] = dict(sorted(codes.items()))
            entry[group] = row
        summary["detectors"][name] = entry
    return summary


def reproduce(names, workers=WORKERS):
    from scripts.nir4_patch import exports_of
    states = labelled_states()
    exports = exports_of(states)
    jobs = []
    for state in states:
        chosen = {}
        for found in state["found"]:
            combo = found.split("|", 1)[1]
            mode = combo.split("|")[0]
            if mode not in chosen and (state["state_id"], combo) in exports:
                chosen[mode] = exports[(state["state_id"], combo)]
        jobs.append((state, chosen))
    started = time.time()
    with multiprocessing.Pool(workers, initializer=init_worker, initargs=(names,)) as pool:
        results = pool.map(reproduce_item, jobs, chunksize=2)
    from nir4.pipeline import code_hashes
    document = {"schema": "nir4_detectors_reproduction", "independent": False,
                "note": "descriptive: the definitions were written after reading the notes of the review "
                        "(research/method.md §18.1); not an evaluation of the detectors",
                "detectors": list(names), "sources": {**json.loads((OUTPUT / "classes.json").read_text(
                    encoding="utf-8"))["sources"], "outputs/nir4/detectors/classes.json":
                    digest((OUTPUT / "classes.json").read_bytes())},
                "code": code_hashes(["nir4/detectors/*.py", "scripts/nir4_detectors.py"]),
                "seconds": round(time.time() - started, 1), "counts": reproduction_summary(states, results, names),
                "states": sorted(results, key=lambda r: r["state_id"])}
    write_atomic(OUTPUT / "reproduction.json", dump(document))
    return document


# ---- acceptance (Задача 13; research/method.md §18.7) --------------------------------------------------------------

EVAL = "sberquad_val_eval"
ACCEPTANCE = OUTPUT / "acceptance"
# the review packets of NIR-2: the main experiment and the extension (its review covered sberquad_val_eval too); the
# number of fresh contexts of method.md §18.7 (2132 of 2468) was counted with both (refinement of §18.6, 06.10.2026)
NIR2_PACKETS = (ROOT / "outputs/nir2/eval/review/packet.jsonl", ROOT / "outputs/nir2/extension/review/packet.jsonl")
SEED, REVIEW_SEED = "nir4-detectors", "nir4-detectors-review"
HALF, MIN_FLAGGED, LABELS_LIMIT = 60, 20, 360
HALVES = ("flagged", "unflagged")
BOOTSTRAP = {"resamples": 10000, "seed": 20260924}
DETECTOR_CODE = ["nir4/detectors/*.py"]


def order(seed, value):
    from scripts.audit_sberquad import canonical
    return digest(canonical([seed, value]))


def reviewed_contexts():
    """Contexts of the review packets of NIR-2 (sberquad_val_eval) and NIR-3 (the selected items): not fresh."""
    nir2 = {digest(r["context"]) for path in NIR2_PACKETS for r in read_jsonl(path)}
    key = json.loads(KEY.read_text(encoding="utf-8"))
    nir3 = {i["context_cluster"] for i in key["items"] if i["selected"] and i["corpus"] == EVAL}
    return nir2, nir3


DECISION = ACCEPTANCE / "key_opened.json"  # the decision on the detectors: the key of the acceptance opened
MANIFEST = ROOT / "research/nir4_manifest.json"


def revisions_after_decision():
    """{path: {SHA-256}} of the code revisions of the manifest of semester 4 recorded after the key of the acceptance was
    opened (method.md §18.6, second review Задача 11): before it the code of the detectors does not change."""
    from datetime import datetime
    opened = datetime.fromisoformat(json.loads(DECISION.read_text(encoding="utf-8"))["opened_utc"])
    found = {}
    for entry in json.loads(MANIFEST.read_text(encoding="utf-8")).get("addenda", []):
        if entry.get("kind") == "code_revision" and datetime.fromisoformat(entry["recorded_at_utc"]) > opened:
            found.setdefault(entry["path"], set()).add(entry["revised_sha256"])
    return found


def code_changes(recorded, current):
    """The paths whose current SHA-256 differs from the recorded one (a new or a removed file included) and that no
    code revision after the decision accepts with the current hash (method.md §18.6); [] — the code of the record."""
    accepted = revisions_after_decision()
    return sorted(path for path in set(recorded) | set(current)
                  if recorded.get(path) != current.get(path) and current.get(path) not in accepted.get(path, set()))


def eval_frame():
    """The records of eval.json, checked: the file hash and the detectors unchanged since the frame was built, but for
    the code revisions after the decision on the detectors (code_changes)."""
    from nir4.pipeline import code_hashes
    document = json.loads((OUTPUT / "eval.json").read_text(encoding="utf-8"))
    layer = layer_path(EVAL)
    if digest(layer.read_bytes()) != document["records"]["sha256"]:
        raise SystemExit("записи слоя 1 eval не совпадают с eval.json: пересоберите командой eval-frame")
    current = code_hashes(DETECTOR_CODE)
    if code_changes({k: v for k, v in document["code"].items() if k.startswith("nir4/detectors/")}, current):
        raise SystemExit("детекторы изменились после построения совокупности без записи code_revision после решения "
                         "по детекторам: правило §18.6 это запрещает")
    return document, read_jsonl(layer), current


def select_halves(records, names):
    """The halves of method.md §18.7 from the fresh contexts in the hash order."""
    nir2, nir3 = reviewed_contexts()
    rows = read_jsonl(FRAMES[EVAL][1])
    all_contexts = {digest(r["context"]) for r in rows}
    fresh = sorted(all_contexts - nir2 - nir3, key=lambda c: order(SEED, c))
    states = {}
    for record in records:
        for state in record.get("layer1", []):
            states.setdefault(record["context_cluster"], []).append({**state, "input_index": record["input_index"],
                                                                     "context_cluster": record["context_cluster"]})
    fresh_states = [x for c in fresh for x in states.get(c, [])]
    halves = {name: {half: [] for half in HALVES} for name in names}
    for context in fresh:
        if all(len(h) >= HALF for name in names for h in halves[name].values()):
            break
        candidates = sorted(states.get(context, []), key=lambda x: order(SEED, x["state_id"]))
        for name in names:
            for half in HALVES:
                if len(halves[name][half]) >= HALF:
                    continue
                pick = next((x for x in candidates if bool(x["codes"][name]) == (half == "flagged")), None)
                if pick is not None:
                    halves[name][half].append(pick)
    frame = {"contexts": len(all_contexts), "excluded_nir2": len(all_contexts & nir2),
             "excluded_nir3": len(all_contexts & nir3), "excluded": len(all_contexts & (nir2 | nir3)),
             "fresh_contexts": len(fresh), "fresh_contexts_with_states": sum(1 for c in fresh if states.get(c)),
             "fresh_states": len(fresh_states),
             "flagged_in_frame": {n: sum(1 for x in fresh_states if x["codes"][n]) for n in names},
             "unflagged_in_frame": {n: sum(1 for x in fresh_states if not x["codes"][n]) for n in names}}
    return halves, frame


def view_item(job):
    """The packet view of a state of length 1 (the view of nir4/review.py): the source and the state rebuilt."""
    from nir3 import search
    from nir4 import review
    from scripts import nir3_eval
    index, row, state_id = job
    space = search.Space(row, EVAL, index, "R1", "P-strict", WORKER["parse"],
                         [search.sentence_moves("P-strict", WORKER["second"])])
    state = next((x for x in space.traverse(1)[0] if x.state_id == state_id), None)
    if state is None:
        raise ValueError(f"состояние {state_id[:12]}… не восстановилось")
    root, parse = space.root, WORKER["parse"]
    before, after = nir3_eval.changed_sentences(parse, root.context, state.context)
    moved_after = [list(span) for span in search.group_images(state)]
    inverse = {target: original for original, target in state.mapping.items()}
    moved_before = review.spans(inverse[q] for a, b in moved_after for q in range(a, b) if q in inverse)
    return review.view(root.source["question"], root.context, state.context, [{"before": before, "after": after}],
                       root.source["answers"]["text"], root.source["answers"]["answer_start"], state.mapped_answers(),
                       moved_before, moved_after, parse)


def sample(names, workers=WORKERS):
    from scripts.audit_sberquad import canonical
    if (ACCEPTANCE / "packet.jsonl").exists():
        raise SystemExit("пакет приёмки уже построен: выборка делается один раз")
    document, records, detector_code = eval_frame()
    halves, frame = select_halves(records, names)
    chosen = {}
    for name in names:
        for half in HALVES:
            for x in halves[name][half]:
                chosen.setdefault(x["state_id"], x)
    if len(chosen) > LABELS_LIMIT:
        raise SystemExit(f"новых меток {len(chosen)} — больше предела {LABELS_LIMIT}")
    ordered = sorted(chosen, key=lambda k: order(REVIEW_SEED, k))
    numbers = {k: f"D{n + 1:04d}" for n, k in enumerate(ordered)}
    rows = read_jsonl(FRAMES[EVAL][1])
    jobs = [(chosen[k]["input_index"], rows[chosen[k]["input_index"]], k) for k in ordered]
    with multiprocessing.Pool(workers, initializer=init_worker, initargs=(names,)) as pool:
        views = pool.map(view_item, jobs, chunksize=2)
    ACCEPTANCE.mkdir(parents=True, exist_ok=True)
    text = "".join(canonical({"item": numbers[k], **v}) + "\n" for k, v in zip(ordered, views))
    write_atomic(ACCEPTANCE / "packet.jsonl", text)
    packet_sha256 = digest(text)
    key = {"schema": "nir4_detectors_acceptance_key", "rule": "research/method.md §18.7", "independent": False,
           "detectors": list(names), "detector_code": detector_code,
           "frame": {"eval.json": digest((OUTPUT / "eval.json").read_bytes()),
                     "records_sha256": document["records"]["sha256"], **frame},
           "seeds": {"order": SEED, "review": REVIEW_SEED, "bootstrap": BOOTSTRAP}, "half": HALF,
           "min_flagged": MIN_FLAGGED, "new_labels": len(ordered), "packet_sha256": packet_sha256,
           "halves": {n: {h: [numbers[x["state_id"]] for x in halves[n][h]] for h in HALVES} for n in names},
           "too_few": {n: frame["flagged_in_frame"][n] < MIN_FLAGGED for n in names},
           "items": [{"item": numbers[k], "state_id": k, "input_index": chosen[k]["input_index"],
                      "context_cluster": chosen[k]["context_cluster"], "move_id": chosen[k]["move_id"],
                      "family": chosen[k]["family"], "position": chosen[k]["position"],
                      "generator_status": chosen[k]["generator_status"], "codes": chosen[k]["codes"],
                      "halves": [f"{n}|{h}" for n in names for h in HALVES
                                 if any(x["state_id"] == k for x in halves[n][h])]} for k in ordered]}
    write_atomic(ACCEPTANCE / "key.json", dump(key))
    template = "".join(canonical({"item": numbers[k], "label": None, "move": None, "note": "", "reviewer": None,
                                  "independent": None, "packet_sha256": packet_sha256}) + "\n" for k in ordered)
    write_atomic(ACCEPTANCE / "labels.template.jsonl", template)
    return {"items": len(ordered), "halves": {n: {h: len(halves[n][h]) for h in HALVES} for n in names},
            "frame": frame}


def acceptance_reading(key, labels):
    """The reading of method.md §18.7 for every detector: p1, p0, the interval of p1 − p0, the decision; descriptive
    shares with «неоднозначно» as defective and by code in the flagged half."""
    import numpy as np
    from nir2 import metrics
    by_number = {i["item"]: i for i in key["items"]}
    result = {}
    for name in key["detectors"]:
        halves = key["halves"][name]
        entry = {"too_few": key["too_few"][name], "frame_flagged": key["frame"]["flagged_in_frame"][name],
                 "frame_unflagged": key["frame"]["unflagged_in_frame"][name]}
        contexts = sorted({by_number[n]["context_cluster"] for h in HALVES for n in halves[h]})
        weights = metrics.resamples(contexts, BOOTSTRAP["seed"], BOOTSTRAP["resamples"])
        position = {c: i for i, c in enumerate(contexts)}
        for reading, defective in (("main", ("defective_move",)),
                                   ("ambiguous_as_defective", ("defective_move", "ambiguous"))):
            shares, draws = {}, {}
            for half in HALVES:
                numbers = halves[half]
                counts, hits = np.zeros(len(contexts)), np.zeros(len(contexts))
                for n in numbers:
                    counts[position[by_number[n]["context_cluster"]]] += 1
                    hits[position[by_number[n]["context_cluster"]]] += labels[n]["label"] in defective
                shares[half] = {"states": len(numbers), "defective": int(hits.sum()),
                                "share": round(float(hits.sum() / counts.sum()), 4) if counts.sum() else None,
                                "labels": dict(sorted(Counter(labels[n]["label"] for n in numbers).items()))}
                with np.errstate(divide="ignore", invalid="ignore"):
                    draws[half] = (weights @ hits) / (weights @ counts)
            p1, p0 = shares["flagged"]["share"], shares["unflagged"]["share"]
            entry[reading] = {"flagged": shares["flagged"], "unflagged": shares["unflagged"],
                              "difference": None if p1 is None or p0 is None else round(p1 - p0, 4),
                              "interval": metrics.interval(draws["flagged"] - draws["unflagged"])}
        main = entry["main"]
        low = main["interval"][0] if main["interval"] else None
        entry["accepted"] = bool(not entry["too_few"] and main["flagged"]["share"] is not None
                                 and main["flagged"]["share"] >= 0.5 and low is not None and low > 0)
        codes, defective_codes = Counter(), Counter()
        for n in halves["flagged"]:
            for code in by_number[n]["codes"][name]:
                codes[code] += 1
                defective_codes[code] += labels[n]["label"] == "defective_move"
        entry["flagged_by_code"] = {c: {"states": k, "defective": defective_codes[c],
                                        "share": round(defective_codes[c] / k, 4)} for c, k in sorted(codes.items())}
        result[name] = entry
    return result


def read_acceptance():
    from nir4 import review
    from nir4.pipeline import code_hashes
    key = json.loads((ACCEPTANCE / "key.json").read_text(encoding="utf-8"))
    marker_path = ACCEPTANCE / "key_opened.json"
    if not marker_path.exists():
        raise SystemExit("ключ не открыт: сначала все метки, затем open-key")
    labels, missing = review.read_labels(ACCEPTANCE)
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if missing or marker["labels_sha256"] != digest((ACCEPTANCE / "labels.jsonl").read_bytes()):
        raise SystemExit("метки изменились после открытия ключа")
    if code_hashes(DETECTOR_CODE) != key["detector_code"]:
        raise SystemExit("детекторы изменились после выборки: правило §18.6 это запрещает")
    reading = acceptance_reading(key, labels)
    accepted = [n for n in key["detectors"] if reading[n]["accepted"]]
    document = {"schema": "nir4_detectors_acceptance", "rule": "research/method.md §18.7", "independent": False,
                "key_sha256": digest((ACCEPTANCE / "key.json").read_bytes()),
                "labels_sha256": marker["labels_sha256"], "packet_sha256": key["packet_sha256"],
                "labels": dict(sorted(Counter(l["label"] for l in labels.values()).items())),
                "reviewers": marker["reviewers"], "detectors": reading, "accepted": accepted,
                "default_profile": "P-guard" if accepted else "P-strict"}
    write_atomic(ACCEPTANCE / "acceptance.json", dump(document))
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(description="Детекторы риска семестра 4 (research/method.md §18)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("classes", help="состав классов А, Б, В для воспроизведения → outputs/nir4/detectors/classes.json")
    for name, text in (("dev", "счётчики на dev: слой 1 R1 / P-strict → outputs/nir4/detectors/dev.json"),
                       ("eval-frame", "совокупность приёмки и покрытие на sberquad_val_eval → eval.json (счётчики)"),
                       ("sample", "половины приёмки, пакет и ключ → outputs/nir4/detectors/acceptance/ (один раз)"),
                       ("reproduce", "воспроизведение на 748 состояниях НИР-3 → outputs/nir4/detectors/reproduction.json")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--detectors", nargs="*", help="по умолчанию — все написанные")
        command.add_argument("--workers", type=int, default=WORKERS)
    commands.add_parser("open-key", help="открыть ключ приёмки — только после всех меток")
    commands.add_parser("read", help="чтение приёмки по правилу §18.7 → acceptance/acceptance.json")
    args = parser.parse_args(argv)
    if args.command == "classes":
        document = build_classes()
        OUTPUT.mkdir(parents=True, exist_ok=True)
        write_atomic(OUTPUT / "classes.json", dump(document))
        print(json.dumps({"counts": document["counts"], "overlaps": document["overlaps"]}, ensure_ascii=False))
    elif args.command == "dev":
        document = frame(DEV, detector_names(args.detectors), args.workers)
        counts = document["counts"]
        print(json.dumps({"layer1_states": counts["layer1_states"], "seconds": document["seconds"],
                          **{n: {"flagged": d["flagged"], "share": d["share"]} for n, d in counts["detectors"].items()}},
                         ensure_ascii=False))
    elif args.command == "eval-frame":
        document = frame(EVAL, detector_names(args.detectors), args.workers)
        counts = document["counts"]
        print(json.dumps({"layer1_states": counts["layer1_states"], "seconds": document["seconds"],
                          **{n: {"flagged": d["flagged"], "share": d["share"]} for n, d in counts["detectors"].items()}},
                         ensure_ascii=False))
    elif args.command == "sample":
        print(json.dumps(sample(detector_names(args.detectors), args.workers), ensure_ascii=False))
    elif args.command == "open-key":
        from nir4 import review
        marker = review.open_key(ACCEPTANCE)
        print(json.dumps({"labels": marker["labels"], "reviewers": marker["reviewers"]}, ensure_ascii=False))
    elif args.command == "read":
        document = read_acceptance()
        print(json.dumps({"accepted": document["accepted"], "default_profile": document["default_profile"],
                          **{n: {"p1": d["main"]["flagged"]["share"], "p0": d["main"]["unflagged"]["share"],
                                 "interval": d["main"]["interval"], "accepted": d["accepted"]}
                             for n, d in document["detectors"].items()}}, ensure_ascii=False))
    elif args.command == "reproduce":
        document = reproduce(detector_names(args.detectors), args.workers)
        counts = document["counts"]
        print(json.dumps({"derived": counts["derived"], "errors": len(counts["errors"]), "seconds": document["seconds"],
                          **{n: {g: [r["states"], r.get("flagged_first_defective_step"), r["flagged_any_step"]]
                                 for g, r in d.items()} for n, d in counts["detectors"].items()}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
