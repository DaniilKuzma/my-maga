"""Задача 5, the result (research/validity.md §14.4–14.8). The code was committed before the key was opened.

  python scripts/validity_models_result.py open        the key -> review/key.json, only when every batch is labelled and its SHA-256 is that of packet.json
  python scripts/validity_models_result.py main        -> outputs/validity/models/result.json: the table, the 16 comparisons, the controls; once
  python scripts/validity_models_result.py agreement   -> outputs/validity/models/agreement.json: the repeats of A1, the archive labels of Opus 5.5
  python scripts/validity_models_result.py show        the table and the comparisons as text
  python scripts/validity_models_result.py tables      the tables of research/validity.md §15
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "4")
import argparse
import json
from pathlib import Path
import sys
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import validity_models as packet_of_models, validity_models_plan as plan, validity_packet as c, validity_tydi_result as tydi
from validity import models as v, packet as p, simulate

OUT = plan.OUT
REVIEW = packet_of_models.REVIEW
ONLY_ALLOW = (plan.LLM,)
E_A = ("mdeberta_ctrl",)  # its tests are the part E_A
ARCHIVE = ROOT / "outputs/relabel/a1_units.jsonl"


def on_this_packet(f):
    """The function of Задача 4 on the packet of Задача 5; the paths of that module are put back afterwards."""
    def run(*args):
        with mock.patch.multiple(c, REVIEW=REVIEW, KEY=packet_of_models.KEY), mock.patch.object(tydi, "KEY", REVIEW / "key.json"):
            return f(*args)
    return run


open_key, read_key, labels_of_a1 = map(on_this_packet, (tydi.open_key, tydi.read_key, tydi.labels_of_a1))


def whole(corpus, models):
    """The models of the row «together»: all layers, on E — without E_A (§14.5)."""
    return [m for m in models if m not in ONLY_ALLOW and plan.ON_E_A not in m and not (corpus == "E" and m in E_A)]


def runs_of(corpus):
    """Rows of the predictions of the admitted models without their excluded contexts, the pairs with a wrong source included."""
    from nir4 import registry
    for name in ("sberquad_train_free", "sberquad_train_free_a") if corpus == "E" else (corpus,):
        paths = [(q.parts[-3], q) for stage in plan.RUNS[name] for q in sorted((ROOT / f"outputs/nir2/{stage}/runs/{name}").glob("*/S2/predictions.jsonl"))]
        paths.append((plan.LLM, ROOT / f"outputs/nir4/review2/llm/predictions/{name}.jsonl"))
        for model, path in paths:
            if model != "rubert_sberquad" and path.exists():
                excluded = registry.excluded_contexts(model, name)
                yield from (r for r in plan.rows(path) if r["context_cluster"] not in excluded)


def answer_rows(corpus):
    """[(model, context, layer, changed, lost − gained, denominator)] over all pairs (§2.6; NER — §14.5)."""
    if corpus == "NER":
        return [(r["model"], r["document"], r["status"], r["soft"]["violations"] + r["soft"]["reverse"] > 0, r["soft"]["violations"] - r["soft"]["reverse"], len(r["entities"]))
                for q in sorted((ROOT / "outputs/ner/eval/runs").glob("*/records.jsonl")) for r in plan.rows(q)]
    if corpus == "TyDi QA":
        article = json.loads(simulate.TYDI["units"].read_text(encoding="utf-8"))
        rows = [r | {"context_cluster": article[r["context_cluster"]]} for m in tydi.MODELS for r in plan.rows(simulate.TYDI["runs"] / m / "predictions.jsonl")]
    else:
        rows = runs_of(corpus)
    return [(r["model"], r["context_cluster"], r["status"], not r["consistent"], int(r["source_correct"]) - int(r["test_correct"]), 1) for r in rows]


def answers(corpus):
    rows = answer_rows(corpus)
    models = sorted({r[0] for r in rows})
    return v.answers(rows, {**{m: [m] for m in models}, "together": whole(corpus, models)})


def ner_rows(match):
    return {(r["model"], r["test_id"]): (r["document"], r["status"], bool(r[match]["violated"]))
            for q in sorted((ROOT / "outputs/ner/eval/runs").glob("*/records.jsonl")) for r in plan.rows(q) if r[match]["found_source"]}


def count(pairs_of, key, fields, reading):
    """({corpus: Corpus}, {corpus: {model | «together»: row}}) of one reading."""
    corpora, rows = {}, {}
    for corpus, pairs in pairs_of.items():
        models = {m for m, _ in pairs}
        x = corpora[corpus] = v.Corpus(pairs, v.weights(key["corpora"][corpus]), v.valid(fields[corpus], reading), whole(corpus, models))
        rows[corpus] = {m or "together": x.row(m) for m in (*x.models, None)}
        for m in ONLY_ALLOW:
            if m in rows[corpus]:
                rows[corpus][m].update(all="no runs", gaps="no runs")
    return corpora, rows


def differences(corpora, rows):
    """The family of §14.4 and the differences outside it, without p."""
    asked = [(corpus, a, b, x.difference(a, b, "all", rows[corpus])) for corpus, x in corpora.items() for a, b in plan.comparisons(corpus, x.models)]
    outside = []
    for corpus, x in corpora.items():
        for s in ("all", "ALLOW"):
            usual = [m for m in x.models if s == "ALLOW" or m not in ONLY_ALLOW]
            on_e, on_e_a = whole(corpus, usual), [m for m in usual if plan.ON_E_A in m or m in E_A + ONLY_ALLOW]
            sets = [on_e] + ([on_e_a] if corpus == "E" else [])
            if corpus != "E":
                sets = [usual]
            for models in sets if s == "ALLOW" or corpus in ("sberquad_val_eval", "xquad_ru") else ():
                for i, a in enumerate(models):
                    for b in models[i + 1:]:
                        d = x.difference(a, b, s, rows[corpus])
                        outside.append({"corpus": corpus, "set": s, "models": [a, b], "difference": d and d["difference"], "interval": d and d["interval"]})
    return v.family(asked), outside


def main_result(_):
    path = OUT / "result.json"
    if path.exists():
        raise SystemExit("counted once already (§14.8)")
    key, labels = read_key(), labels_of_a1()
    fields, pairs_of = v.fields_of_tests(key, labels), {}
    for corpus, groups in key["corpora"].items():
        pairs = plan.pairs_of(corpus)
        strata = plan.strata(pairs)
        for name, group in groups.items():
            s, g = name.split("/")
            if group["size"] != sum(x == (g, s == "broken") for x in strata.values()) or any(strata[t] != (g, s == "broken") for t in group["tests"]):
                raise SystemExit(f"{corpus} {name}: the groups of the key are not those of the predictions")
        pairs_of[corpus] = plan.with_e_a(pairs) if corpus == "E" else pairs
    out = {"annotator": p.MODEL, "corrections_of_the_labels": len(c.read(REVIEW / "a1_changes.jsonl")), "table": {}, "differences": {}, "outside": {}}
    for reading in ("main", "second", "check"):
        corpora, out["table"][reading] = count(pairs_of, key, fields, reading)
        out["differences"][reading], out["outside"][reading] = differences(corpora, out["table"][reading])
        if reading == "main":
            out["shuffled"] = {corpus: x.shuffled() for corpus, x in corpora.items()}
    out["answers"] = {corpus: answers(corpus) for corpus in (*key["corpora"], "TyDi QA")}
    old = json.loads((ROOT / "outputs/validity/tydi/result.json").read_text(encoding="utf-8"))
    out["tydi"] = {m: {"point": x["point"], "interval": x["interval"], "pairs": x["pairs"], "violations": x["violations"], "labels": x["labels"], "refused": x["refused"]}
                   for m, x in {**old["by_model"], "together": old["readings"]["main"]}.items()}
    strict, good, weight = ner_rows("strict"), v.valid(fields["NER"], "main"), v.weights(key["corpora"]["NER"])
    models = sorted({m for m, _ in strict})
    x = v.Corpus(strict, weight, good, models)
    out["ner_strict"] = {m or "together": x.row(m) for m in (*models, None)}
    entities = [(r["model"], r["test_id"], r["document"], r["status"], r["soft"]["violations"], r["soft"]["found_source"])
                for q in sorted((ROOT / "outputs/ner/eval/runs").glob("*/records.jsonl")) for r in plan.rows(q)]
    out["ner_entities"] = v.by_entities(entities, weight, good, {**{m: [m] for m in models}, "together": models})
    plan.write("result.json", out)
    show(None)


def agreement(_):
    """Agreement, not accuracy: over the common units, every field and «valid or not» of the unit in the main and the second reading."""
    from scripts.relabel import agreement_of
    key, a1 = read_key(), labels_of_a1()
    units = {u["id"]: u for u in c.read(REVIEW / "units.jsonl")}
    here = {u["id"]: "n" + u["id"][1:] if u["type"] == "ner" else u["id"] for u in c.read(ROOT / "outputs/relabel/units.jsonl")}  # NER has a letter of its own here (§14.2)
    old_units = {here[u["id"]]: u for u in c.read(ROOT / "outputs/relabel/units.jsonl")}
    text = lambda u: tuple(u.get(f) for f in ("before", "after", "sentence", "question", "answer"))
    old = {here[r["id"]]: r for r in c.read(ARCHIVE) if here[r["id"]] in units and text(old_units[here[r["id"]]]) == text(units[here[r["id"]]])}
    out = {"note": "agreement, not accuracy", "archive_units_with_another_text": sum(i in units for i in old_units) - len(old)}
    for name, first, second in (("repeats_of_a1", {i: a1[u] for i, u in key["repeats"].items()}, a1), ("archive_opus_5_5", {i: a1[i] for i in old}, old)):
        out[name] = {}
        for kind, fields in p.FIELDS.items():
            ids = sorted(i for i in first if i[0] == kind)
            good = lambda row, reading: all(row[f] in v.READINGS[reading][f] for f in fields)
            out[name][kind] = {f: agreement_of((first[i][f], second[i][f]) for i in ids) for f in fields}
            out[name][kind].update({f"valid_{r}": agreement_of((good(first[i], r), good(second[i], r)) for i in ids) for r in ("main", "second")})
    plan.write("agreement.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))


def show(_):
    r = json.loads((OUT / "result.json").read_text(encoding="utf-8"))
    cell = lambda x: "мало данных" if x is None else f"{100 * x[0]:.1f} [{100 * x[1]:.1f}; {100 * x[2]:.1f}]"
    for corpus, rows in r["table"]["main"].items():
        for m, x in rows.items():
            for s in ("all", "ALLOW"):
                if x[s] == "no runs":
                    print(corpus, m, s, "нет прогонов")
                    continue
                a = r["answers"][corpus].get(m, {}).get(s, {})
                other = {k: r["table"][k][corpus][m][s]["theta"] for k in ("second", "check")}
                print(corpus, m, s, f"N={x[s]['pairs']} V={x[s]['violations']} размечено {x[s]['labelled_violations']} пригодно {x[s]['valid_violations']} |", "обычная", cell(x[s]["naive"]),
                      "| изменилось", cell(a.get("changed")), "| потеря", cell(a.get("net_loss")), "| θ", cell(x[s]["theta"]), "| ложные", cell(x[s]["false_alarms"]),
                      "| второе", cell(other["second"]), "| спорно пригодно", cell(other["check"]), *x[s]["refused"]["theta"])
    for a, b in zip(r["differences"]["main"], r["differences"]["second"]):
        print(a["corpus"], *a["models"], cell(a["difference"] is not None and [a["difference"], *a["interval"]] or None), f"p {a['p']:.2g} Холм {a['p_holm']:.2g}",
              "ПОКАЗАНО" if a["shown"] else "не показано", "| второе", cell(b["difference"] is not None and [b["difference"], *b["interval"]] or None))


TITLES = {"sberquad_val_eval": "SberQuAD eval", "xquad_ru": "XQuAD", "E": "E", "NER": "NER", "TyDi QA": "TyDi QA"}


def number(x, sign=False):
    return (f"{100 * x:+.1f}" if sign else f"{100 * x:.1f}").replace(".", ",").replace("-", "−")


def cell(x, sign=False):
    return "мало данных" if x is None else f"{number(x[0], sign)} [{number(x[1], sign)}; {number(x[2], sign)}]"


def tables():
    """[lines] of the three tables of §15: all layers, ALLOW, the comparisons."""
    r = json.loads((OUT / "result.json").read_text(encoding="utf-8"))
    out = []
    for s in ("all", "ALLOW"):
        out.append(["| Корпус, модель | N | V | Обычная доля | Ответ изменился | Чистая потеря | **θ** | Ложные тревоги | Размечено / пригодно |", "|---|---:|---:|---|---|---|---|---|---:|"])
        for corpus, title in TITLES.items():
            rows = r["answers"][corpus]
            for m in sorted(rows, key=lambda m: (m == "together", m in ONLY_ALLOW, m)):
                name = "**вместе**" if m == "together" else f"`{m}`" + (" (E_A)" if corpus == "E" and m in E_A + ONLY_ALLOW else "")
                changed = [cell(rows[m][s]["changed"]), cell(rows[m][s]["net_loss"])]
                if corpus == "TyDi QA":
                    x, k = r["tydi"][m], slice(None) if s == "all" else slice(1)
                    old = {q: x["interval"][f"{q}_{s}"] and [x["point"][f"{q}_{s}"], *x["interval"][f"{q}_{s}"]] for q in v.RATES}
                    pairs, violations, labelled, good = (int(sum(y[k])) for y in (x["pairs"], x["violations"], x["labels"]["tests"][0], x["labels"]["valid_tests"][0]))
                else:
                    x = r["table"]["main"][corpus][m][s]
                    if x == "no runs":
                        out[-1].append(f"| {title}, {name} | нет прогонов | | | | | | | |")
                        continue
                    old, pairs, violations, labelled, good = x, x["pairs"], x["violations"], x["labelled_violations"], x["valid_violations"]
                out[-1].append(f"| {title}, {name} | {pairs} | {violations} | {cell(old['naive'])} | {changed[0]} | {changed[1]} | **{cell(old['theta'])}** | {cell(old['false_alarms'])} | {labelled} / {good} |")
    out.append(["| Корпус | Сравнение | Разность θ_все, п. п. | p с Холмом | Итог | Второе чтение, п. п. |", "|---|---|---|---:|---|---|"])
    for a, b in zip(r["differences"]["main"], r["differences"]["second"]):
        x, y = ([z["difference"], *z["interval"]] if z["interval"] else None for z in (a, b))
        ours, first, second = "E_A" if a["models"][0] in E_A else a["corpus"], a["models"][0], a["models"][1].replace(plan.ON_E_A, "")
        p_holm = "< 0,0001" if a["p_holm"] < 1e-4 else f"{a['p_holm']:.4f}".replace(".", ",") if a["p_holm"] < .1 else f"{a['p_holm']:.2f}".replace(".", ",")
        out[-1].append(f"| {ours} | `{first}` − `{second}` | {cell(x, True)} | {p_holm} | {'**показано**' if a['shown'] else 'не показано'} | {cell(y, True)}{', знак другой' if x and y and x[0] * y[0] < 0 else ''} |")
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(required=True)
    for name, f in (("open", open_key), ("main", main_result), ("agreement", agreement), ("show", show), ("tables", lambda _: print("\n\n".join("\n".join(x) for x in tables())))):
        commands.add_parser(name).set_defaults(run=f)
    args = cli.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
