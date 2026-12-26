"""Второй способ Задачи 6 (research/validity.md §16.6): прямо из меток, ключей, ответов моделей и журналов генератора, без пакета
`validity`. Интервалы — линеаризацией по контекстам, без перевыборки.

  python scripts/validity_selection_recount.py    -> outputs/validity/selection/recount.json и сверка с result.json

Коды и повторный разбор читаются из журналов генератора заново (в NER — из signals.jsonl: там журнала нет), UDPipe и стражи — из signals.jsonl.
"""
from collections import defaultdict
import glob
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.validity_models_recount import CTRL, LLM, table  # the pairs read from the predictions, no package `validity`

OUT = ROOT / "outputs/validity/selection"
LOGS = {"sberquad_val_eval": "outputs/nir2/eval/{}/sberquad_val_eval/S2/", "xquad_ru": "outputs/nir2/eval/{}/xquad_ru/S2/",
        "E": "outputs/nir2/extension/{}/sberquad_train_free/S2/"}
LAYERS = ("ALLOW", "DEFER", "REJECT")


def rows(path):
    with open(ROOT / path, encoding="utf-8") as f:
        for x in f:
            if x.strip():
                yield json.loads(x)


def labels(folder):
    return {r["id"]: r for p in glob.glob(str(ROOT / folder / "review/a1/*.jsonl")) for r in rows(p)}


def fits(a1, unit):
    step, source = a1[unit["step"]], a1.get(unit["source"], {"source": "OK"}) if unit["source"] else {"source": "OK"}
    return source["source"] == "OK" and step["grammar"] in ("OK", "MARKED") and step["meaning"] == "SAME" and step.get("answer", "CORRECT") == "CORRECT"


def tests_of(corpus):
    """{test: (context, weight, valid, [weights of its labelled violations])}."""
    pairs = [r for r in table(corpus) if r[4] and r[0] != LLM and not (corpus == "E" and r[0] == CTRL)]
    of = defaultdict(list)
    for m, t, x, g, _, broken, *_ in pairs:
        of[t].append((m, x, g, broken))
    out = {}
    if corpus == "TyDi QA":
        key, a1 = json.loads((ROOT / "outputs/validity/tydi/review/key.json").read_text(encoding="utf-8")), labels("outputs/validity/tydi")
        cell = {(m, t): (g, broken) for t, x in of.items() for m, _, g, broken in x}
        for sample, broken in (("violations", True), ("random", False)):
            for g in range(3):
                drawn = [tuple(p) for p in key["samples"][sample] if cell[tuple(p)] == (g, broken)]
                w = sum(x == (g, broken) for x in cell.values()) / len(drawn)
                for m, t in drawn:
                    x = out.setdefault(t, [of[t][0][1], 0., fits(a1, key["tests"][t]), []])
                    x[1] += w / len(of[t])
                    if broken:
                        x[3].append(w)
        return out
    key, a1 = json.loads((ROOT / "outputs/validity/models/review/key.json").read_text(encoding="utf-8")), labels("outputs/validity/models")
    for group in key["corpora"][corpus].values():
        w = group["size"] / len(group["tests"])
        for t, unit in group["tests"].items():
            if t in of:
                out[t] = [of[t][0][1], w, fits(a1, unit), [w for x in of[t] if x[3]]]
    return out


def decisions(corpus, wanted, saved):
    """{test: (status, codes, the second parse agrees)} from the log of the generator."""
    if corpus == "NER":
        return {t: (saved[t]["layer"], saved[t]["codes"], saved[t]["reparse"]) for t in wanted}
    if corpus == "TyDi QA":
        suite, log = "outputs/validity/tydi/suite/suite.jsonl", "outputs/validity/tydi/gen/run.jsonl"
    else:
        suite, log = LOGS[corpus].format("suites") + "suite.jsonl", LOGS[corpus].format("gen") + "run.jsonl"
    need = {}
    for r in rows(suite):
        if r["test_id"] in wanted:
            need[r["primary"]["candidate_id"]] = r["test_id"]
    out = {}
    for r in rows(log):
        for x in r["candidates"]:
            t = need.get(f"{r['input_index']}:{x['family']}:{x['context_sha256']}")
            if t:
                out[t] = x["decision"]["status"], x["decision"]["reason_codes"], x["reparse"]["group_attachment_agrees"]
    return out


def share(data, top, bottom):
    """The ratio Σ top / Σ bottom over the tests with its interval by the contexts."""
    a, b = defaultdict(float), defaultdict(float)
    for x in data:
        a[x[0]] += top(x)
        b[x[0]] += bottom(x)
    contexts, A, B = {x[0] for x in data}, sum(a.values()), sum(b.values())
    if not B:
        return None
    z = [(a[c] - A / B * b[c]) / B for c in contexts]
    mean, m = sum(z) / len(z), len(z)
    half = 1.96 * math.sqrt(sum((v - mean) ** 2 for v in z) * m / (m - 1))
    return [A / B, A / B - half, A / B + half]


def main():
    saved = defaultdict(dict)
    for r in rows("outputs/validity/selection/signals.jsonl"):
        saved[r["corpus"]][r["test"]] = r
    project = json.loads((OUT / "result.json").read_text(encoding="utf-8"))
    path = OUT / "delta_lp.jsonl"
    delta = {r["id"]: r["delta_lp"] for r in rows(path)} if path.exists() else {}
    models, tydi = (json.loads((ROOT / f"outputs/validity/{k}/review/key.json").read_text(encoding="utf-8")) for k in ("models", "tydi"))
    units = {k: {t: u["step"] for g in groups.values() for t, u in g["tests"].items()} for k, groups in models["corpora"].items()}
    units["TyDi QA"] = {t: u["step"] for t, u in tydi["tests"].items()}
    out, worst, everything = {}, defaultdict(float), []

    def compare(kind, mine, theirs):
        if theirs is not None:
            for name, a, b in zip(("value", "bound", "bound"), mine, theirs):
                worst[f"{kind}: {name}"] = max(worst[f"{kind}: {name}"], abs(a - b))

    for corpus in (*LOGS, "TyDi QA", "NER"):
        tests = tests_of(corpus)
        found = decisions(corpus, set(tests), saved[corpus])
        if any((found[t][0], sorted(found[t][1]), found[t][2]) != (saved[corpus][t]["layer"], sorted(saved[corpus][t]["codes"]), saved[corpus][t]["reparse"]) for t in tests):
            raise SystemExit(f"{corpus}: the signals differ from the log")
        data = [(x[0], x[1], x[2], sum(x[3]), *found[t], saved[corpus][t]) for t, x in tests.items()]
        chosen = {"all": lambda x: True, "ALLOW": lambda x: x[4] == "ALLOW", "ALLOW+DEFER": lambda x: x[4] != "REJECT", "rules": lambda x: x[4] == "ALLOW" or x[5] == ["parser_disagreement"],
                  "reparse": lambda x: x[6], "udpipe": lambda x: x[7]["udpipe"], "ALLOW&udpipe": lambda x: x[4] == "ALLOW" and x[7]["udpipe"], "ALLOW&guards": lambda x: x[4] == "ALLOW" and not x[7]["guards"]}
        for border in ("ALLOW", "ALLOW+DEFER") if delta else ():  # the tests with the greatest ΔLP, as many by weight as the layers keep
            left, best = sum(x[1] for x in data if chosen[border](x)), set()
            for x in sorted(data, key=lambda x: (-delta[units[corpus][x[7]["test"]]], x[7]["test"])):
                if left < x[1] / 2:
                    break
                best.add(x[7]["test"])
                left -= x[1]
            chosen[f"delta={border}"] = lambda x, best=best: x[7]["test"] in best
        out[corpus] = {}
        for name, yes in chosen.items():
            mine = {"coverage": share(data, lambda x: x[1] * yes(x), lambda x: x[1]), "test_precision": share(data, lambda x: x[1] * x[2] * yes(x), lambda x: x[1] * yes(x)),
                    "test_recall": share(data, lambda x: x[1] * x[2] * yes(x), lambda x: x[1] * x[2]), "error_precision": share(data, lambda x: x[3] * x[2] * yes(x), lambda x: x[3] * yes(x)),
                    "error_recall": share(data, lambda x: x[3] * x[2] * yes(x), lambda x: x[3] * x[2])}
            out[corpus][name] = mine
            for q, value in mine.items():
                compare("table", value, project["readings"]["main"][corpus][name][q])
        everything += [(f"{corpus}:{x[0]}", *x[1:]) for x in data] if corpus != "NER" else []
        if corpus == "NER":
            ner = data
    for kind, data in (("QA", everything), ("NER", ner)):
        out[f"codes {kind}"] = {}
        for code, theirs in project["codes_main"][kind]["codes"].items():
            groups = {"any": [x for x in data if code in x[5]], "sole": [x for x in data if x[5] == [code] and (x[6] or code == "parser_disagreement")]}
            for g, some in groups.items():
                if len(some) != theirs[g]["tests"]:
                    raise SystemExit(f"{kind} {code} {g}: {len(some)} tests, the project has {theirs[g]['tests']}")
                if theirs[g]["share"]:
                    mine = share(some, lambda x: x[1] * (not x[2]), lambda x: x[1])
                    out[f"codes {kind}"][f"{code} {g}"] = mine
                    compare("codes", mine, theirs[g]["share"])
    out["largest_disagreement"] = dict(worst)
    (OUT / "recount.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("наибольшее расхождение, п. п.:", {k: round(100 * x, 3) for k, x in sorted(worst.items())})


if __name__ == "__main__":
    main()
