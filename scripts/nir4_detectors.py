"""Risk detectors of semester 4 for the defect classes of the review of NIR-3 (PLAN_NIR4.md, задачи 9–13;
research/method.md §18).

classes — the reproduction sets of the classes A, B and V among the 198 labels "defective move" of the review of
NIR-3 (outputs/nir3/eval/review/labels.jsonl), fixed before any detector is written (Задача 9). Each label is assigned
to the classes by the mechanism of its first defective step as the note describes it (method.md §18.3–18.5); a note
naming two mechanisms enters both classes; the class "casing" is the regression set of the casing rule
(outputs/nir3/recase_regression.json). The assignment is the assistant's (independent: false); the notes themselves
are not copied (they quote the evaluation corpora).
"""
from __future__ import annotations

import argparse
import json
import sys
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="Детекторы риска семестра 4 (research/method.md §18)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("classes", help="состав классов А, Б, В для воспроизведения → outputs/nir4/detectors/classes.json")
    args = parser.parse_args(argv)
    if args.command == "classes":
        document = build_classes()
        OUTPUT.mkdir(parents=True, exist_ok=True)
        write_atomic(OUTPUT / "classes.json", dump(document))
        print(json.dumps({"counts": document["counts"], "overlaps": document["overlaps"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
