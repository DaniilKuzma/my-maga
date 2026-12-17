"""The measurement of the guard verb_final by the rule written before it (research/method.md §23.4).

  python scripts/verb_final_scan.py  ->  outputs/nir4/verb_final/scan.json

The set: the items of the main experiment of NIR-1 reviewed by the assistant (outputs/main_experiment/<corpus>/
selection.json, reviews.json; SberQuAD and XQuAD, every sample) of the family argument_group_move. The move of an item
is the candidate of the run records (M0, M1, M2, M2_S, M2_L) with the context_sha256 of the second part of the item key;
the source is parsed by the first parser (nir3/moves.py::parser); sigma is the sentence of h. Unfit by the strict
measure: the grammar of the review is not OK, or its note holds «marked», «маркир», «непривыч» or «глагол в конце».
Accepted into the recommended settings if, among the flagged items allowed by at least one method, the share unfit by
the strict measure is at least 0.6. Only counts and item ids are written, never texts.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CORPORA = ("sberquad", "xquad")
RUNS = ("M0", "M1", "M2", "M2_S", "M2_L")
FAMILY = "argument_group_move"
MARKED = re.compile(r"marked|маркир|непривыч|глагол в конце", re.IGNORECASE)
THRESHOLD = 0.6
OUTPUT = ROOT / "outputs/nir4/verb_final/scan.json"


def strict_unfit(review):
    """method.md §23.4: the grammar is not OK, or the note names a marked word order."""
    return review["grammar"] != "OK" or bool(MARKED.search(review.get("note", "")))


def candidates(corpus):
    """context_sha256 -> (candidate, source context) of every candidate of the family in the run records."""
    found = {}
    for run in RUNS:
        with open(ROOT / "outputs/main_experiment" / corpus / run / "run.jsonl", encoding="utf8") as lines:
            for line in lines:
                record = json.loads(line)
                for c in record.get("candidates", []):
                    if c.get("family") == FAMILY:
                        found.setdefault(c["context_sha256"], (c, record["source"]["context"]))
    return found


def flag(candidate, source, parse):
    """The codes of the guard on the move of a candidate, or None when it cannot be placed in the parse."""
    from nir4.detectors import Context, verb_final
    parsed = parse.parse(source)
    head = candidate["group"]["head_id"]
    index = next((i for i, s in enumerate(parsed["sentences"]) if head in s["token_ids"]), None)
    if index is None:
        return None
    ctx = Context(parsed, {"tokens": []}, dict(candidate, sentence_index=index))
    if ctx.head is None or ctx.parent is None:
        return None
    return verb_final.check(ctx)


def share(numerator, denominator):
    return round(numerator / denominator, 3) if denominator else None


def measure():
    from nir3.moves import parser
    parse = parser()
    items, missing = [], {"not_found": 0, "not_placed": 0}
    for corpus in CORPORA:
        base = ROOT / "outputs/main_experiment" / corpus
        selection = json.loads((base / "selection.json").read_text(encoding="utf8"))
        reviews = json.loads((base / "reviews.json").read_text(encoding="utf8"))["reviews"]
        found = candidates(corpus)
        for item in selection["items"]:
            if item["family"] != FAMILY or item["item"] not in reviews:
                continue
            review = reviews[item["item"]]
            entry = {"corpus": corpus, "item": item["item"], "samples": item["samples"],
                     "allowed": any(v == "ALLOW" for v in item["methods"].values()),
                     "allowed_m2": item["methods"].get("M2") == "ALLOW", "strict_unfit": strict_unfit(review),
                     "assistant_plausible": review["overall_status"] == "PLAUSIBLE", "flagged": False, "placed": True}
            hit = found.get(item["key"].split(":")[1])
            if hit is None:
                missing["not_found"] += 1
                entry["placed"] = False
            else:
                codes = flag(*hit, parse)
                if codes is None:
                    missing["not_placed"] += 1
                    entry["placed"] = False
                else:
                    entry["flagged"] = bool(codes)
            items.append(entry)
    return items, missing


def main_sample_shares(items_by_key):
    """Descriptive (§23.4): the share of fit among the M2 ALLOW items of the main sample, every family, by the
    assistant and by the strict measure, without and with the guard (flagged ALLOW deferred)."""
    result = {}
    for corpus in CORPORA:
        base = ROOT / "outputs/main_experiment" / corpus
        selection = json.loads((base / "selection.json").read_text(encoding="utf8"))
        reviews = json.loads((base / "reviews.json").read_text(encoding="utf8"))["reviews"]
        rows = [(item, reviews[item["item"]]) for item in selection["items"]
                if "main" in item["samples"] and item["methods"].get("M2") == "ALLOW" and item["item"] in reviews]
        kept = [(i, r) for i, r in rows if not items_by_key.get((corpus, i["item"]), {}).get("flagged")]
        fit = lambda rs: sum(r["overall_status"] == "PLAUSIBLE" for _, r in rs)
        strict = lambda rs: sum(r["overall_status"] == "PLAUSIBLE" and not strict_unfit(r) for _, r in rs)
        result[corpus] = {"without_guard": {"n": len(rows), "assistant": share(fit(rows), len(rows)),
                                            "strict": share(strict(rows), len(rows))},
                          "with_guard": {"n": len(kept), "deferred": len(rows) - len(kept),
                                         "assistant": share(fit(kept), len(kept)), "strict": share(strict(kept), len(kept))}}
    return result


def blind_items(parse_found):
    """The argument items of the blind review: flagged or not, and the author's statuses (consistency, not a test)."""
    from scripts import blind_review_xlsx as form
    from scripts import review_selection as rs
    key = json.loads((ROOT / "outputs/blind_review/key.json").read_text(encoding="utf8"))["items"]
    path = form.OUTPUT / "form.xlsx"
    filled = form.ingest.parse_form(form.to_packet_text(form.read_rows(path))) if path.exists() else {}
    from nir3.moves import parser
    parse = parser()
    rows = []
    for bid, k in sorted(key.items()):
        if k["family"] != FAMILY:
            continue
        hit = parse_found.get(k["corpus"], {}).get(k["key"].split(":")[1])
        codes = flag(*hit, parse) if hit else None
        answers = filled.get(bid)
        complete = answers and all(answers[f] is not None for f in form.FIELDS)
        rows.append({"item": bid, "stratum": k["stratum"], "flagged": None if codes is None else bool(codes),
                     "author_overall": rs.statuses({f: answers[f] for f in form.FIELDS})[1] if complete else None,
                     "author_grammar": answers["grammar"] if complete else None,
                     "assistant_overall": k["assistant_review"]["overall_status"]})
    return rows


def main():
    items, missing = measure()
    allowed = [i for i in items if i["allowed"]]
    flagged_allowed = [i for i in allowed if i["flagged"]]
    unfit = sum(i["strict_unfit"] for i in flagged_allowed)
    rule_share = share(unfit, len(flagged_allowed))
    accepted = rule_share is not None and rule_share >= THRESHOLD
    flagged_other = [i for i in allowed if not i["flagged"]]
    document = {
        "schema": "verb_final_scan", "definitions": "research/method.md §23", "threshold": THRESHOLD,
        "items_reviewed": len(items), "items_allowed": len(allowed), "unplaced": missing,
        "rule": {"flagged_allowed": len(flagged_allowed), "strict_unfit_among_flagged_allowed": unfit,
                 "share": rule_share, "accepted": accepted,
                 "decision": "принят в рекомендуемые настройки" if accepted else "не принят, остаётся опцией generator.guards"},
        "descriptive": {
            "flagged_share_among_allowed": share(len(flagged_allowed), len(allowed)),
            "strict_unfit_among_not_flagged_allowed": share(sum(i["strict_unfit"] for i in flagged_other), len(flagged_other)),
            "assistant_plausible_among_flagged_allowed": share(sum(i["assistant_plausible"] for i in flagged_allowed),
                                                               len(flagged_allowed)),
            "flagged_among_not_allowed": share(sum(i["flagged"] for i in items if not i["allowed"]),
                                               sum(not i["allowed"] for i in items)),
            "m2_main_sample": main_sample_shares({(i["corpus"], i["item"]): i for i in items}),
        },
        "items": [{k: i[k] for k in ("corpus", "item", "allowed", "flagged", "strict_unfit", "placed")} for i in items],
    }
    document["blind_review"] = blind_items({c: candidates(c) for c in CORPORA})
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: document[k] for k in ("items_reviewed", "items_allowed", "unplaced", "rule")}, ensure_ascii=False))
    print(json.dumps(document["descriptive"], ensure_ascii=False))
    print(OUTPUT.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
