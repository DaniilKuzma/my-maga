"""Вариант разметки «маркированный порядок — не брак» (research/method.md §24.20).

  python scripts/relabel_marked.py labels       -> outputs/relabel/labels_marked_ok.jsonl, a1_marked_ok_units.jsonl,
                                                   labels_consensus_marked_ok.jsonl, consensus_marked_ok_units.jsonl
  python scripts/relabel_marked.py sensitivity  -> outputs/relabel/sensitivity_marked_ok.json
  python scripts/relabel_marked.py guards       -> outputs/relabel/guards/acceptance_marked_ok.json

Метки не ставятся заново: значения полей A1 и A3 те же, меняется только чтение значения MARKED поля `grammar` —
оно считается положительным, как OK (§24.20). Остальной код (scripts/relabel.py, scripts/relabel_sensitivity.py,
scripts/relabel_guards.py) не меняется и вызывается с подменой. Без подмены те же функции обязаны воспроизвести
записанные labels_strict.jsonl, labels_consensus.jsonl и вердикты стражей точно — иначе ошибка, а не результат.
Описательно: вердикты и решения §24 не пересматриваются.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import sys
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import relabel

OUTPUT = relabel.OUTPUT
ANNOTATORS = ("a1", "yandex")
FILES = {"strict": ("labels_marked_ok.jsonl", "a1_marked_ok_units.jsonl"),
         "consensus": ("labels_consensus_marked_ok.jsonl", "consensus_marked_ok_units.jsonl")}
RECORDED = {"strict": "labels_strict.jsonl", "consensus": "labels_consensus.jsonl"}
SENSITIVITY = OUTPUT / "sensitivity_marked_ok.json"
GUARDS = OUTPUT / "guards" / "acceptance_marked_ok.json"


class NotReproduced(RuntimeError):
    """Without the substitution the code does not give the recorded files (§24.20): stop and find out why."""


@contextmanager
def marked_ok():
    """MARKED of `grammar` read as positive, like OK (§24.20); the other values unchanged."""
    with mock.patch.object(relabel, "NEGATIVE", relabel.NEGATIVE - {"MARKED"}), \
            mock.patch.object(relabel, "POSITIVE", relabel.POSITIVE | {"MARKED"}):
        yield


def entries(name, output=OUTPUT):
    """{unit id: {field: value, note}} of the recorded units of an annotator (<name>_units.jsonl)."""
    return {r["id"]: {k: v for k, v in r.items() if k not in ("id", "type", "verdict")}
            for r in relabel.read_jsonl(output / f"{name}_units.jsonl")}


def fix_fields(label):
    """item_label writes grammar MARKED as BROKEN (the strict reading); in this variant it is OK."""
    fields = (label or {}).get("fields")
    if fields and fields.get("grammar_r2") == "MARKED":
        fields["grammar"] = "OK"
    return label


def build(lenient, output=OUTPUT):
    """(strict rows, strict unit rows, consensus rows, consensus unit rows) with or without the variant."""
    units = {u["id"]: u for u in relabel.read_jsonl(output / "units.jsonl")}
    items = relabel.read_jsonl(output / "items.jsonl")
    given = {name: entries(name, output) for name in ANNOTATORS}
    with marked_ok() if lenient else nullcontext():
        verdicts = {name: {u: relabel.unit_verdict(units[u], e) for u, e in given[name].items()} for name in ANNOTATORS}
        strict, cons = [], []
        consensus = {u: relabel.consensus_verdict([verdicts[n].get(u) for n in ANNOTATORS]) for u in sorted(units)}
        for item in items:
            schema = relabel.ARCHIVES[item["archive"]][2]
            head = {"item": item["item"], "archive": item["archive"], "schema": schema, "independent": False}
            label = relabel.item_label(item, schema, units, given["a1"])
            strict.append({**head, "annotator": "a1", **((fix_fields(label) if lenient else label) or {"missing": True})})
            label = relabel.item_label(item, schema, units, {}, consensus)
            cons.append({**head, "annotator": "consensus", **(label or {"missing": True})})
    strict_units = [{"id": u, "type": units[u]["type"], **e, "verdict": verdicts["a1"][u]}
                    for u, e in sorted(given["a1"].items())]
    cons_units = [{"id": u, "type": units[u]["type"], **{n: verdicts[n].get(u) for n in ANNOTATORS},
                   "verdict": consensus[u]} for u in sorted(units)]
    return strict, strict_units, cons, cons_units


def labels(output=OUTPUT):
    strict, strict_units, cons, cons_units = build(False, output)
    found = {"strict": strict == relabel.read_jsonl(output / RECORDED["strict"]),
             "strict_units": strict_units == relabel.read_jsonl(output / "a1_units.jsonl"),
             "consensus": cons == relabel.read_jsonl(output / RECORDED["consensus"]),
             "consensus_units": cons_units == relabel.read_jsonl(output / "consensus_units.jsonl")}
    if not all(found.values()):
        raise NotReproduced(f"without the variant the code does not give the recorded files: {found}")
    strict, strict_units, cons, cons_units = build(True, output)
    relabel.write_jsonl(output / FILES["strict"][0], strict)
    relabel.write_jsonl(output / FILES["strict"][1], strict_units)
    relabel.write_jsonl(output / FILES["consensus"][0], cons)
    relabel.write_jsonl(output / FILES["consensus"][1], cons_units)

    def counts(rows):
        return dict(sorted(Counter(r.get("verdict") for r in rows if "missing" not in r).items()))
    return {"reproduced": found, "items": len(strict),
            "item_verdicts": {"strict": counts(strict), "consensus": counts(cons)},
            "unit_verdicts": {"strict": counts(strict_units), "consensus": counts(cons_units)}}


def sensitivity(output=SENSITIVITY):
    """scripts/relabel_sensitivity.py with the files of the variant in place of the strict and consensus files."""
    from scripts import relabel_sensitivity as rs
    temporary = output.with_name(output.stem + ".partial.json")
    if temporary.exists():
        temporary.unlink()
    with mock.patch.dict(rs.FILES, {k: v[0] for k, v in FILES.items()}), \
            mock.patch.dict(rs.UNITS, {k: v[1] for k, v in FILES.items()}):
        rs.nir1_nir2(output=temporary)
        rs.rest(output=temporary)
    variant = json.loads(temporary.read_text(encoding="utf8"))
    temporary.unlink()
    recorded = json.loads((OUTPUT / "sensitivity.json").read_text(encoding="utf8"))
    old_rows = {r["conclusion"]: r for r in recorded["table_all"]}
    table = []
    for row in variant["table_all"]:
        base = old_rows[row["conclusion"]]
        if base["old"] != row["old"]:
            raise NotReproduced(f"{row['conclusion']}: the old value differs from sensitivity.json")
        values = {"old": base["old"], "strict": base["strict"], "strict_marked_ok": row["strict"],
                  "consensus": base["consensus"], "consensus_marked_ok": row["consensus"]}
        table.append({"conclusion": row["conclusion"], **values,
                      "holds_marked_ok": rs.holds(row["old"], row["strict"], row["consensus"]),
                      "holds_all_four": all(values[k] == values["old"] for k in values)})
    document = {"schema": "relabel_sensitivity_marked_ok", "definitions": "research/method.md §24.20",
                "independent": False,
                "labellings": {"strict_marked_ok": f"{FILES['strict'][0]} (A1, MARKED read as OK)",
                               "consensus_marked_ok": f"{FILES['consensus'][0]} (A1 and A3, MARKED read as OK)",
                               "strict, consensus, old": "outputs/relabel/sensitivity.json"},
                "variant": variant, "table": table,
                "holds": dict(Counter(r["holds_marked_ok"] for r in table)),
                "holds_all_four": sum(r["holds_all_four"] for r in table), "conclusions": len(table)}
    relabel.write_json(output, document)
    return document


def guard_verdicts(name, lenient):
    """{unit id: verdict} of the units of the guard sample (scripts/relabel_guards.py::verdicts), with the variant."""
    from scripts import relabel_guards as rg
    units = rg.guard_units()
    archive = entries(name)
    with marked_ok() if lenient else nullcontext():
        given, _, problems, _ = relabel.read_annotator(rg.OUTPUT / name, units)
        out = {u: relabel.unit_verdict(units[u], e) for u, e in given.items()}
        for u in units:
            if u not in out and u in archive:
                out[u] = relabel.unit_verdict(units[u], archive[u])
    if problems or set(out) != set(units):
        raise NotReproduced(f"the labels of the guard sample are not complete: {len(problems)} problems")
    return out


def guards(output=GUARDS):
    """The acceptance of §24.19 repeated with the variant (descriptive: the decision of §24.19 stands)."""
    from scripts import nir4_detectors as nd
    from scripts import relabel_guards as rg
    key = json.loads((rg.OUTPUT / "key.json").read_text(encoding="utf-8"))
    recorded = json.loads((rg.OUTPUT / "acceptance.json").read_text(encoding="utf-8"))
    out = {"schema": "relabel_guards_acceptance_marked_ok", "definitions": "research/method.md §24.19, §24.20",
           "independent": False, "rule": recorded["rule"], "labellings": {}, "reproduced": {}}
    for lenient in (False, True):
        given = {name: guard_verdicts(name, lenient) for name in ANNOTATORS}
        given["consensus"] = {u: relabel.consensus_verdict([given["a1"][u], given["yandex"][u]]) for u in given["a1"]}
        for name, verdict in given.items():
            reading, labels_ = rg.reading_key(key, verdict)
            result = json.loads(json.dumps(nd.acceptance_reading(reading, labels_)))
            view = {g: {"p1": result[g]["main"]["flagged"]["share"], "p0": result[g]["main"]["unflagged"]["share"],
                        "difference": result[g]["main"]["difference"], "interval": result[g]["main"]["interval"],
                        "accepted": result[g]["accepted"], "flagged": result[g]["main"]["flagged"],
                        "unflagged": result[g]["main"]["unflagged"]} for g in rg.GUARDS}
            if not lenient:
                out["reproduced"][name] = view == recorded["labellings"][name]
            else:
                out["labellings"][name] = view
    if not all(out["reproduced"].values()):
        raise NotReproduced(f"without the variant the acceptance differs from acceptance.json: {out['reproduced']}")
    relabel.write_json(output, out)
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="command", required=True)
    for name in ("labels", "sensitivity", "guards"):
        sub.add_parser(name)
    args = cli.parse_args()
    result = {"labels": labels, "sensitivity": sensitivity, "guards": guards}[args.command]()
    if args.command == "sensitivity":
        for row in result["table"]:
            print(f"{row['conclusion']}: {row['old']} | {row['strict']} / {row['strict_marked_ok']} | "
                  f"{row['consensus']} / {row['consensus_marked_ok']} | {row['holds_marked_ok']}")
        print(json.dumps({k: result[k] for k in ("holds", "holds_all_four", "conclusions")}, ensure_ascii=False))
    else:
        print(json.dumps({k: v for k, v in result.items() if k != "labellings"} | (
            {"labellings": result["labellings"]} if args.command == "guards" else {}), ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main()
