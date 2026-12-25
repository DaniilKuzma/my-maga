"""The labelling of Задача 5 (research/validity.md §14): the packet of Задача 4 (scripts/validity_packet.py) with other tests.
No command prints a share of the labels.

  python scripts/validity_models.py build        -> outputs/validity/models/review/{units.jsonl, batches/, packet.json}; the key —
                                                    .cache/validity_models/key.json, not in git until the labels are done
  python scripts/validity_models.py show | save | reread | fix | status …      as in scripts/validity_packet.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import validity
from scripts import validity_models_plan as plan, validity_packet as c
from validity import packet as p

REVIEW = plan.OUT / "review"
KEY = ROOT / ".cache/validity_models/key.json"


def suite_of(corpus):
    name = "sberquad_train_free" if corpus == "E" else corpus
    return ROOT / f"outputs/nir2/{plan.SUITES[corpus]}/suites/{name}/S2/suite.jsonl"


def ner_units(tests):
    """{test: unit}: the changed sentence of the window and all mentions of the window, as in the packet of НИР-2."""
    from scripts import ner_eval, relabel
    windows, out = {w["id"]: w for w in ner_eval.part_rows("eval")}, {}
    for t in plan.rows(ROOT / "outputs/ner/eval/suites/suite.jsonl"):
        if t["test_id"] in tests:
            w, i = windows[t["window"]], t["primary"]["sentence_index"]
            (a, b), (x, y) = w["sentences"][i], t["sentences"][i]
            u = relabel.step_unit(w["context"][a:b], t["context"][x:y], mentions=[m["text"] for m in t["entities"]], kind="ner")
            out[t["test_id"]] = dict(u, id="n" + u["id"][1:])
    return out


def build(_=None):
    if any((REVIEW / "a1").glob("*.jsonl")):
        raise SystemExit("the packet has labels already")
    units, key, count = {}, {"seed": plan.SEED, "corpora": {}}, {}
    for corpus in plan.LABELS:
        of_tests = plan.strata(plan.pairs_of(corpus))
        chosen = plan.select(corpus, of_tests)
        tests = {t for x in chosen.values() for t in x}
        if corpus == "NER":
            seen = {t: (None, u) for t, u in ner_units(tests).items()}
        else:
            seen = {r["test_id"]: p.units_of(r) for r in plan.rows(suite_of(corpus)) if r["test_id"] in tests}
        if set(seen) != tests:
            raise SystemExit(f"{corpus}: no texts for {len(tests - set(seen))} tests")
        units.update({u["id"]: u for x in seen.values() for u in x if u})
        key["corpora"][corpus] = {f"{s}/{g}": {"size": sum(x == (g, s == "broken") for x in of_tests.values()),
                                              "tests": {t: {"source": seen[t][0] and seen[t][0]["id"], "step": seen[t][1]["id"]} for t in x}} for (s, g), x in chosen.items()}
        count[corpus] = len(tests)
    units = [units[i] for i in sorted(units)]
    packet, key["repeats"] = p.batches(units, plan.SEED)
    for old in (REVIEW / "batches").glob("*.jsonl"):
        old.unlink()
    document = {"seed": plan.SEED, "annotator": p.MODEL, "tests": count, "units": {k: sum(u["id"][0] == k for u in units) for k in p.FIELDS},
                "repeats": len(key["repeats"]), "batch": p.BATCH, "units_sha256": c.write(REVIEW / "units.jsonl", units),
                "batches_sha256": {name: c.write(REVIEW / f"batches/{name}.jsonl", x) for name, x in packet.items()}, "key_sha256": c.write(KEY, key)}
    c.write(REVIEW / "packet.json", document)
    print(json.dumps({k: v for k, v in document.items() if k != "batches_sha256"} | {"batches": len(packet)}, ensure_ascii=False, indent=1))


def main():
    c.REVIEW, c.KEY, c.build = REVIEW, KEY, build  # the commands of the packet of Задача 4 on this one
    c.main()


if __name__ == "__main__":
    main()
