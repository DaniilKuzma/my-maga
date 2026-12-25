"""Второй способ Задачи 5 (research/validity.md §14.8): прямо из меток, ключа и ответов моделей, без пакета `validity` и без
перевыборки. Дисперсия — линеаризацией по контекстам, p и поправка Холма — своим кодом.

  python scripts/validity_models_recount.py       -> outputs/validity/models/recount.json и сверка с result.json
"""
import glob
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
FOLDER = ROOT / "outputs/validity/models"
LAYERS = ("ALLOW", "DEFER", "REJECT")
SETS = {"all": (0, 1, 2), "ALLOW": (0,)}
LLM, CTRL = "qwen2.5-7b-instruct-nf4", "mdeberta_ctrl"
QA = "outputs/nir2/*/runs/{0}/*/S2/predictions.jsonl", "outputs/nir4/review2/llm/predictions/{0}.jsonl"
FILES = {"sberquad_val_eval": [x.format("sberquad_val_eval") for x in QA], "xquad_ru": [x.format("xquad_ru") for x in QA],
         "E": [x.format(n) for n in ("sberquad_train_free", "sberquad_train_free_a") for x in QA], "NER": ["outputs/ner/eval/runs/*/records.jsonl"],
         "TyDi QA": ["outputs/validity/tydi/runs/*/predictions.jsonl"]}


def lines(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def table(corpus):
    """[(model, test, context, layer, source right, violation, changed, loss, denominator)] of every pair."""
    from nir4 import registry
    article = json.loads((ROOT / "outputs/validity/tydi/units.json").read_text(encoding="utf-8")) if corpus == "TyDi QA" else None
    out = []
    for pattern in FILES[corpus]:
        for path in sorted(glob.glob(str(ROOT / pattern))):
            name = next((n for n in ("sberquad_train_free_a", "sberquad_train_free", corpus) if n in path), corpus)
            left_out = {}
            for r in lines(path):
                m, g = r["model"], LAYERS.index(r["status"])
                if corpus == "NER":
                    x = r["soft"]
                    out.append((m, r["test_id"], r["document"], g, x["found_source"] > 0, x["violations"] > 0, x["violations"] + x["reverse"] > 0,
                                x["violations"] - x["reverse"], len(r["entities"])))
                    continue
                if m == "rubert_sberquad":
                    continue
                if article is None and m not in left_out:
                    left_out[m] = registry.excluded_contexts(m, name)
                context = r["context_cluster"]
                if article is None and context in left_out[m]:
                    continue
                right, after = r["source_correct"], r["test_correct"]
                out.append((m, r["test_id"], article[context] if article else context, g, right, right and not after, not r["consistent"], int(right) - int(after), 1))
    return out


class Part:
    """The pairs of some models as columns, the deviations are over all contexts of the corpus."""

    def __init__(self, rows, contexts):
        self.m = len(contexts)
        self.unit = np.array([contexts[r[2]] for r in rows])
        self.test = [r[1] for r in rows]
        self.layer, self.right, self.broken, self.changed, self.loss, self.whole = (np.array([r[k] for r in rows]) for k in range(3, 9))
        self.right, self.broken = self.right.astype(bool), self.broken.astype(bool)

    def by_context(self, x):
        return np.bincount(self.unit, weights=np.asarray(x, float), minlength=self.m)

    def ratio(self, top, bottom, layers):
        """(share, its contributions by contexts)."""
        inside = np.isin(self.layer, layers)
        a, b = self.by_context(top * inside), self.by_context(bottom * inside)
        return a.sum() / b.sum(), (a - a.sum() / b.sum() * b) / b.sum()

    def valid(self, weight, good, layers):
        """Violations on valid tests and all pairs on valid tests with their contributions by contexts."""
        w = np.array([weight.get(t, 0.) for t in self.test]) * self.right
        g = np.array([bool(good.get(t)) for t in self.test], float)
        sums, parts = [], []
        for violation in (True, False):
            total, part = 0., np.zeros(self.m)
            for layer in layers:
                cell = self.right & (self.layer == layer) & (self.broken == violation)
                if not cell.any():
                    continue
                size, used = cell.sum(), (w * cell).sum()
                share = (w * cell * g).sum() / used
                total += size * share
                part += share * self.by_context(cell) + size / used * self.by_context(w * cell * (g - share))
            sums.append(total)
            parts.append(part)
        return sums[0], parts[0], sums[0] + sums[1], parts[0] + parts[1]


def deviation(z):
    return math.sqrt(((z - z.mean()) ** 2).sum() * len(z) / (len(z) - 1))


def share_interval(x, z):
    half = 1.96 * deviation(z) / x if x > 0 else float("nan")
    return [float(x), float(x * math.exp(-half)), float(x * math.exp(half))]


def line_interval(x, z):
    return [float(x), float(x - 1.96 * deviation(z)), float(x + 1.96 * deviation(z))]


def main():
    key = json.loads((FOLDER / "review/key.json").read_text(encoding="utf-8"))
    label = {r["id"]: r for path in glob.glob(str(FOLDER / "review/a1/*.jsonl")) for r in lines(path)}
    project = json.loads((FOLDER / "result.json").read_text(encoding="utf-8"))
    out, compared, worst = {"table": {}, "comparisons": []}, {"main": [], "second": []}, {}

    def note(kind, mine, theirs):
        if theirs is not None:
            for k, (a, b) in enumerate(zip(mine, theirs)):
                name = kind + (" value" if k == 0 else " bound")
                worst[name] = max(worst.get(name, 0.), abs(a - b))

    for corpus in FILES:
        rows = table(corpus)
        contexts = {x: n for n, x in enumerate(sorted({r[2] for r in rows}))}
        models = sorted({r[0] for r in rows})
        together = [m for m in models if m != LLM and not (corpus == "E" and m == CTRL)]
        sets = {**{m: [r for r in rows if r[0] == m] for m in models}, "together": [r for r in rows if r[0] in together]}
        if corpus == "E":
            part = {r[2] for r in rows if r[0] == CTRL}
            sets |= {m + "|E_A": [r for r in rows if r[0] == m and r[2] in part] for m in together}
        weight, good = {}, {"main": {}, "second": {}}
        for group in key["corpora"].get(corpus, {}).values():
            for t, u in group["tests"].items():
                weight[t] = group["size"] / len(group["tests"])
                step = label[u["step"]]
                fits = step["meaning"] == "SAME" and step.get("answer", "CORRECT") == "CORRECT" and (u["source"] is None or label[u["source"]]["source"] == "OK")
                good["main"][t], good["second"][t] = fits and step["grammar"] in ("OK", "MARKED"), fits and step["grammar"] == "OK"
        out["table"][corpus], theta = {}, {"main": {}, "second": {}}
        for name, chosen in sets.items():
            x, line = Part(chosen, contexts), {}
            for s, layers in SETS.items():
                if name == LLM and s == "all":
                    continue
                inside = np.isin(x.layer, layers) & x.right
                mine = {"pairs": int(inside.sum()), "violations": int((inside & x.broken).sum()),
                        "naive": share_interval(*x.ratio(x.broken & x.right, x.right, layers)), "changed": share_interval(*x.ratio(x.changed, np.ones(len(chosen)), layers)),
                        "net_loss": line_interval(*x.ratio(x.loss, x.whole, layers))}
                theirs = project["answers"][corpus].get(name, {}).get(s) or {}
                for q in ("changed", "net_loss"):
                    note(q, mine[q], theirs.get(q))
                if weight:
                    theirs = project["table"]["main"][corpus][name][s]
                    if (mine["pairs"], mine["violations"]) != (theirs["pairs"], theirs["violations"]):
                        raise SystemExit(f"{corpus} {name} {s}: other counts")
                    for reading in good:
                        errors, de, pairs, dp = x.valid(weight, good[reading], layers)
                        value = errors / pairs
                        theta[reading][name, s] = value, (de - value * dp) / pairs
                        mine[f"theta_{reading}"] = share_interval(*theta[reading][name, s])
                        note(f"theta {reading}", mine[f"theta_{reading}"], project["table"][reading][corpus][name][s]["theta"])
                    errors, de, *_ = x.valid(weight, good["main"], layers)
                    violations = x.by_context(inside & x.broken)
                    if violations.sum():
                        value = 1 - errors / violations.sum()
                        mine["false_alarms"] = line_interval(value, -(de - errors / violations.sum() * violations) / violations.sum())
                        note("false alarms", mine["false_alarms"], theirs["false_alarms"])
                    note("naive", mine["naive"], theirs["naive"])
                line[s] = mine
            out["table"][corpus][name] = line
        four = sorted(together)
        pairs = [(a, b) for i, a in enumerate(four) for b in four[i + 1:]] if corpus in ("E", "NER") else []
        pairs += [(CTRL, m + "|E_A") for m in four] if corpus == "E" else []
        for a, b in pairs:
            for reading in compared:
                (p, zp), (q, zq) = theta[reading][a, "all"], theta[reading][b, "all"]
                read = all(project["table"][reading][corpus][m]["all"]["theta"] is not None for m in (a, b))
                sd = deviation(zp - zq)
                compared[reading].append((corpus, a, b, p - q, sd, math.erfc(abs(p - q) / sd / math.sqrt(2)) if read else 1.))
    order = sorted(range(len(compared["main"])), key=lambda i: compared["main"][i][5])
    adjusted, top = {}, 0.
    for rank, i in enumerate(order):
        top = max(top, min(1., compared["main"][i][5] * (len(order) - rank)))
        adjusted[i] = top
    if len(order) != 16:
        raise SystemExit(f"{len(order)} comparisons")
    same = 0
    for i, (corpus, a, b, d, sd, p) in enumerate(compared["main"]):
        theirs = next(x for x in project["differences"]["main"] if (x["corpus"], x["models"]) == (corpus, [a, b]))
        out["comparisons"].append({"corpus": corpus, "models": [a, b], "difference": d, "interval": [d - 1.96 * sd, d + 1.96 * sd], "p": p, "p_holm": adjusted[i],
                                   "shown": adjusted[i] < .05, "second": compared["second"][i][3], "project": {k: theirs[k] for k in ("difference", "interval", "p_holm", "shown")}})
        same += (adjusted[i] < .05) == theirs["shown"]
        print(corpus, a, b, f"{100 * d:.2f} [{100 * (d - 1.96 * sd):.2f}; {100 * (d + 1.96 * sd):.2f}] Холм {adjusted[i]:.2g} {'показано' if adjusted[i] < .05 else '—'}",
              "| проект", *(f"{100 * y:.2f}" for y in (theirs["difference"] or 0, *(theirs["interval"] or ()))), f"Холм {theirs['p_holm']:.2g} {'показано' if theirs['shown'] else '—'}")
    out["largest_disagreement"] = {k: float(x) for k, x in sorted(worst.items())}
    out["same_verdicts"] = same
    (FOLDER / "recount.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("наибольшее расхождение, п. п.:", {k: round(100 * x, 3) for k, x in out["largest_disagreement"].items()}, "| совпало вердиктов:", same, "из 16")


if __name__ == "__main__":
    main()
