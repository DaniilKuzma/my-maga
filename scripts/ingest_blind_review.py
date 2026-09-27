"""Agreement of a filled blind review form with the assistant's reviews (PLAN.md, З25).

Reads outputs/blind_review/packet.md after a person has filled it (one word from the brackets after
each colon), maps the words to rubric codes, derives the statuses with the same rules as the
assistant (review_selection.statuses) and reports, on the items filled completely:
percent agreement and Cohen's kappa per field, for the overall status and for PLAUSIBLE vs not,
plus agreement per stratum and the person's own plausibility shares by stratum.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import prepare_blind_review as blind
from scripts import review_selection as rs

FIELDS = tuple(blind.FORM)


def normalize(word):
    word = " ".join(word.strip().strip(".,;`'\"«»").lower().replace("ё", "е").split())
    return {"ok": "ок"}.get(word, word)  # Latin "ok" is accepted too


def parse_form(text):
    """{item: {field: code or None}}; unknown words raise ValueError naming the item and field."""
    options = {f: {normalize(w): code for w, code in blind.FORM[f][1].items()} for f in FIELDS}
    items = {}
    blocks = re.split(r"^### (B\d{2})\s*$", text, flags=re.M)
    for bid, block in zip(blocks[1::2], blocks[2::2]):
        answers = {}
        for field in FIELDS:
            label = blind.FORM[field][0]
            match = re.search(rf"^{label} \([^)]*\):[ \t]*(.*)$", block, flags=re.M)
            if match is None:
                raise ValueError(f"{bid}: line for {label} is missing")
            value = normalize(match.group(1))
            if not value:
                answers[field] = None
            elif value in options[field]:
                answers[field] = options[field][value]
            else:
                raise ValueError(f"{bid}: {label}: unknown answer {match.group(1).strip()!r}")
        comment = re.search(r"^Комментарий:[ \t]*(.*)$", block, flags=re.M)
        answers["comment"] = comment.group(1).strip() if comment else ""
        items[bid] = answers
    if not items:
        raise ValueError("No items found: is this the packet.md form?")
    return items


def cohen_kappa(a, b):
    """Cohen's kappa for two equal-length label lists; None when chance agreement is 1."""
    n = len(a)
    if n == 0:
        return None
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def agreement(pairs):
    human, assistant = [p[0] for p in pairs], [p[1] for p in pairs]
    kappa = cohen_kappa(human, assistant)
    return {"n": len(pairs), "percent_agreement": round(100 * sum(h == a for h, a in pairs) / len(pairs), 1) if pairs else None,
            "cohen_kappa": round(kappa, 3) if kappa is not None else None,
            "confusion_human_by_assistant": dict(sorted(Counter(f"{h} / {a}" for h, a in pairs).items()))}


def compare(form, key):
    complete = {bid: f for bid, f in form.items() if all(f[k] is not None for k in FIELDS)}
    rows = []
    for bid, f in sorted(complete.items()):
        transformation, overall = rs.statuses(f)
        rows.append({"item": bid, "stratum": key[bid]["stratum"], "corpus": key[bid]["corpus"],
                     "human": dict({k: f[k] for k in FIELDS}, overall_status=overall, transformation_status=transformation),
                     "assistant": key[bid]["assistant_review"]})
    result = {"items_in_form": len(form), "items_complete": len(complete), "items_missing_answers": len(form) - len(complete),
              "independent": True, "reviewer": "person who filled the form (not the rule author)"}
    if not rows:
        return result | {"note": "No completely filled items: agreement not computed"}
    fields = list(FIELDS) + ["overall_status", "transformation_status"]
    result["agreement"] = {f: agreement([(r["human"][f], r["assistant"][f]) for r in rows]) for f in fields}
    binary = lambda s: "PLAUSIBLE" if s == "PLAUSIBLE" else "NOT"
    result["agreement"]["plausible_vs_not"] = agreement([(binary(r["human"]["overall_status"]),
                                                          binary(r["assistant"]["overall_status"])) for r in rows])
    by_stratum = {}
    for r in rows:
        by_stratum.setdefault(r["stratum"], []).append(r)
    result["by_stratum"] = {s: {"n": len(rs_),
                                "human_plausible_share": round(sum(r["human"]["overall_status"] == "PLAUSIBLE" for r in rs_) / len(rs_), 3),
                                "assistant_plausible_share": round(sum(r["assistant"]["overall_status"] == "PLAUSIBLE" for r in rs_) / len(rs_), 3),
                                "overall_status_agreement_percent": round(100 * sum(r["human"]["overall_status"] == r["assistant"]["overall_status"] for r in rs_) / len(rs_), 1)}
                            for s, rs_ in sorted(by_stratum.items())}
    result["disagreements"] = [{"item": r["item"], "human": r["human"]["overall_status"], "assistant": r["assistant"]["overall_status"],
                                "comment": form[r["item"]]["comment"]}
                               for r in rows if r["human"]["overall_status"] != r["assistant"]["overall_status"]]
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("form", type=Path, nargs="?", default=blind.OUTPUT / "packet.md", help="Filled packet.md")
    cli.add_argument("--key", type=Path, default=blind.OUTPUT / "key.json")
    cli.add_argument("--output", type=Path, default=blind.OUTPUT / "agreement.json")
    args = cli.parse_args()
    try:
        form = parse_form(args.form.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError) as error:
        cli.error(str(error))
    key = json.loads(args.key.read_text(encoding="utf8"))["items"]
    if set(form) != set(key):
        cli.error("Form items differ from key.json")
    result = compare(form, key)
    if result["items_complete"] == 0:
        print(json.dumps(result, ensure_ascii=False))
        raise SystemExit(1)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: result[k] for k in ("items_complete", "agreement")}, ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main()
