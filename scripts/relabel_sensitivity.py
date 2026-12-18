"""Чувствительность выводов этапов к разметке (research/method.md §24.8, §24.15).

  python scripts/relabel_sensitivity.py nir1nir2  -> outputs/relabel/sensitivity.json (НИР-1, НИР-2; задача 11)
  python scripts/relabel_sensitivity.py rest      -> outputs/relabel/sensitivity.json (НИР-3, семестр 4, NER и сводная
                                                     таблица; задача 12, §24.16)

Читающий код этапов не меняется: метки прежней, строгой (A1) и консенсусной разметки подставляются в записи в памяти.
- НИР-1: обёртка scripts/main_experiment.py::reviewed_items заменяет статусы элементов главного эксперимента, затем
  build_review_summary; типы ошибок (и условие К5 о регистре имени) остаются прежними — R2 их не пишет.
- НИР-2: метки тестов по test_id из элементов архива (§24.15) для nir2/reading.py::false_alarm_reading (основной
  эксперимент; вердикты В3 и В5 — повтор блока scripts/nir2_eval.py::conclusions) и для
  nir2/extension_reading.py::false_alarm_reading и conclude (дополнение).
При прежних метках каждый вызов обязан воспроизвести записанные числа точно; иначе — ошибка, а не результат.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import tempfile
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import relabel

OUTPUT = relabel.OUTPUT / "sensitivity.json"
LABELLINGS = ("old", "strict", "consensus")
FILES = {"strict": "labels_strict.jsonl", "consensus": "labels_consensus.jsonl"}
UNITS = {"strict": "a1_units.jsonl", "consensus": "consensus_units.jsonl"}
METHODS = ("M0", "M1", "M2", "M2+S", "M2+L")
E = "sberquad_train_free"  # the corpus of the extension (nir2/extension_reading.py::E)


class NotReproduced(RuntimeError):
    """The old labels do not give the recorded numbers (§24.8): stop and find out why."""


def labelling(name, output=relabel.OUTPUT):
    """({item uid: label row}, {unit id: verdict}) of a new labelling."""
    rows = {r["item"]: r for r in relabel.read_jsonl(output / FILES[name])}
    units = {r["id"]: r["verdict"] for r in relabel.read_jsonl(output / UNITS[name])}
    return rows, units


def loads(document):
    return json.loads(json.dumps(document, ensure_ascii=False))


# ---- НИР-1 --------------------------------------------------------------------------------------------------------

def nir1_summary(rows=None):
    """build_review_summary with the statuses of the main experiment replaced by `rows` (None — the old labels)."""
    from scripts import main_experiment as me
    original = me.reviewed_items

    def substituted(corpus):
        items, selection = original(corpus)
        if rows is None:
            return items, selection
        out = []
        for item in items:
            label = rows[f"nir1_main_{corpus}/{item['item']}"]
            out.append(dict(item, overall=label["overall_status"], transformation=label["transformation_status"]))
        return out, selection

    with mock.patch.object(me, "reviewed_items", substituted):
        return loads(me.build_review_summary())


def nir1_view(summary):
    corpora = summary["corpora"]
    view = {"p_m": {c: {m: {k: corpora[c]["groups"][m][k] for k in ("n", "plausible", "ci95", "bounds")}
                        for m in METHODS} for c in corpora},
            "criteria": {k: summary["criteria"][k] for k in ("К2 M0->M1", "К2 M1->M2", "К4", "К5", "К6")},
            "unchanged_by_labels": {k: summary["criteria"][k] for k in ("К1", "К3")},
            "differences": {c: corpora[c]["differences"] for c in corpora}, "transfer": summary["transfer"]}
    return view


# ---- НИР-2 --------------------------------------------------------------------------------------------------------

def prior_label(source_verdict, overall_status):
    """scripts/qa_pilot.py::prior_label on a labelling: source DEFECT — the verdict of the source unit «bad»."""
    if source_verdict == relabel.BAD:
        return "source_defect"
    return {"REJECT": "transformation_defect", "REVIEW": "ambiguous", "PLAUSIBLE": "model_error"}[overall_status]


def item_source(output=relabel.OUTPUT):
    return {i["item"]: i["source"] for i in relabel.read_jsonl(output / "items.jsonl")}


def test_labels(key, old, archive, item_label_of, resolved_eval=None):
    """{test_id: {label, origin, types}} of a review key under a labelling; `item_label_of(uid, kind)` gives the triage
    label of an item of the archive; tests of the extension with a label of the main review take `resolved_eval`."""
    out = {}
    for test_id, entry in key["tests"].items():
        prior = entry["prior"]
        if prior is None:
            label, origin = item_label_of(f"{archive}/{entry['review_item']}", "triage"), "new"
        else:
            base, name = prior["from"].split("#")
            origin = "prior"
            if base == "outputs/qa_pilot/review":
                label = item_label_of(f"nir1_qa_pilot/{name}", "triage")
            elif base.startswith("outputs/main_experiment/"):
                label = item_label_of(f"nir1_main_{base.rsplit('/', 1)[1]}/{name}", "nir1")
            elif base == "outputs/nir2/eval/review":
                label = resolved_eval[name]["label"]
            else:
                raise ValueError(f"{test_id}: unknown origin of the prior label {prior['from']}")
        types = old[test_id]["types"] if label == "model_error" and old[test_id]["label"] == "model_error" else {}
        out[test_id] = {"label": label, "origin": origin, "types": types}
    return out


def labeller(name, output=relabel.OUTPUT):
    """item_label_of(uid, kind) of a labelling: the old labels from the files of the stages, the new from labels_*."""
    if name == "old":
        old, fields = relabel.old_labels(), relabel.old_fields()

        def of(uid, kind):
            if kind == "triage":
                return old[uid]["label"]
            return prior_label(relabel.BAD if fields[uid]["source"] == "DEFECT" else None, old[uid]["label"])
        return of
    rows, units = labelling(name, output)
    sources = item_source(output)

    def of(uid, kind):
        if kind == "triage":
            return rows[uid]["label"]
        return prior_label(units[sources[uid]], rows[uid]["overall_status"])
    return of


def main_b3_b5(fa):
    """The block В3 and В5 of scripts/nir2_eval.py::conclusions (it reads files), repeated on `fa`."""
    from scripts import nir2_eval as ev
    value = ev.value
    b3 = {}
    for corpus, data in fa.items():
        b3[corpus] = {"role": data["role"],
                      "false_alarm": {layer: value(data["layers"][layer].get("false_alarm"))
                                      for layer in ("S2", "S3", "D", "B", "B∖S2", "S2∖S3")},
                      "false_alarm_upper": {layer: value(data["layers"][layer].get("false_alarm_upper"))
                                            for layer in ("S2", "S3", "D", "B")},
                      "model_error": {layer: value(data["layers"][layer].get("model_error"))
                                      for layer in ("S2", "S3", "D", "B")},
                      "B - S2": value(data["differences"]["B - S2"]["false_alarm"]),
                      "S2 - S3": value(data["differences"]["S2 - S3"]["false_alarm"]),
                      "allow_vs_B": ev.one_sided(data["reading"]["B3_allow_vs_B"]["verdict"]),
                      "guards": ev.one_sided(data["reading"]["B3_guards"]["verdict"]),
                      "S3_recommended": data["reading"]["S3_recommended"]["recommended"]}
    b3["verdict"] = {"allow_vs_B": b3[ev.MAIN]["allow_vs_B"], "guards": b3[ev.MAIN]["guards"]}
    b3["verdict_of"] = {"allow_vs_B": "ALLOW lowers the false-alarm share against B (main corpus)",
                        "guards": "the attachment guards lower it (main corpus only)"}
    b5 = {c: {"D - S2": value(fa[c]["differences"]["D - S2"]["false_alarm"]),
              "false_alarm": {layer: value(fa[c]["layers"][layer].get("false_alarm")) for layer in ("S2", "D")},
              "verdict": ev.defer_rule(fa[c]["reading"]["B5_defer_vs_allow"]["verdict"])}
          for c in fa}
    b5["verdict"] = b5[ev.MAIN]["verdict"]
    b5["verdict_of"] = "DEFER carries a higher false-alarm share than ALLOW (main corpus)"
    return {"B3": b3, "B5": b5}


def extension_inputs():
    from nir2 import extension_reading as ext, triage
    from scripts import nir2_extension as ne
    key, _, labels = triage.read_reviews(ne.REVIEW)
    allow = set()
    for model in ne.FOUR:
        rows, _ = ext.records(ne.E, model)
        allow |= {r["test_id"] for r in rows if "ALLOW" in r["layers"]}
    read = json.loads(ne.READING.read_text(encoding="utf8"))
    hard = json.loads(ne.HARD.read_text(encoding="utf8"))
    return key, labels, allow, read, hard


def nir2_documents(main_labels, ext_labels, main_inputs, ext_inputs):
    """(false alarms and В3, В5 of the main experiment, false alarms and questions of the extension)."""
    from nir2 import extension_reading as ext, reading
    key, _, allow_sets, guard_codes, coverage = main_inputs
    fa = loads(reading.false_alarm_reading(key, main_labels, allow_sets, guard_codes, coverage))
    ext_key, _, allow, read, hard = ext_inputs
    ext_fa = loads(ext.false_alarm_reading(ext_key, ext_labels, allow))
    questions = loads(ext.conclude(read, ext_fa, hard, ext_labels))["questions"]
    return fa, main_b3_b5(fa["corpora"]), ext_fa, questions


def reproduce_old(fa, b3_b5, ext_fa, questions):
    """The old labels must give the recorded files (§24.15)."""
    stored = {name: json.loads((ROOT / "outputs/nir2" / name).read_text(encoding="utf8"))
              for name in ("eval/false_alarms.json", "eval/conclusions.json", "extension/false_alarms.json",
                           "extension/conclusions.json")}
    found = {}
    main_fa = stored["eval/false_alarms.json"]["corpora"]
    found["main_false_alarms"] = all({k: main_fa[c][k] for k in ("layers", "differences", "reading", "role",
                                                                  "S2∖S3_by_guard")} ==
                                     {k: fa["corpora"][c][k] for k in ("layers", "differences", "reading", "role",
                                                                       "S2∖S3_by_guard")} for c in main_fa)
    q = stored["eval/conclusions.json"]["questions"]
    found["main_B3_B5"] = b3_b5["B3"] == q["B3"] and b3_b5["B5"] == q["B5"]
    ext_stored = stored["extension/false_alarms.json"]
    found["extension_false_alarms"] = all(ext_fa[k] == ext_stored[k] for k in (E, "descriptive"))
    found["extension_questions"] = questions == stored["extension/conclusions.json"]["questions"]
    return found


def nir2_view(fa, b3_b5, ext_fa, questions):
    layers = lambda corpora: {c: {layer: {bound: d["layers"][layer].get(bound, {}).get("value")
                                          for bound in ("false_alarm", "false_alarm_upper")} | {"reviewed": d["layers"][layer]["reviewed"]}
                                  for layer in ("S2", "S3", "D", "B") if layer in d["layers"]}
                              for c, d in corpora.items()}
    return {"main": {"false_alarm": layers(fa["corpora"]),
                     "B3": {c: {k: b3_b5["B3"][c][k] for k in ("B - S2", "S2 - S3", "allow_vs_B", "guards", "S3_recommended")}
                            for c in fa["corpora"]} | {"verdict": b3_b5["B3"]["verdict"]},
                     "B5": {c: {k: b3_b5["B5"][c][k] for k in ("D - S2", "verdict")} for c in fa["corpora"]}
                           | {"verdict": b3_b5["B5"]["verdict"]}},
            "extension": {"false_alarm": layers({E: ext_fa[E]}),
                          "B3": {k: questions["B3"][k] for k in ("B - S2", "verdict")},
                          "B5": {k: questions["B5"][k] for k in ("D - S2", "verdict")}}}


# ---- the table ----------------------------------------------------------------------------------------------------

def holds(old, strict, consensus):
    if strict == old and consensus == old:
        return "да"
    if strict == old:
        return "только строгая"
    if consensus == old:
        return "только консенсусная"
    return "нет"


def verdict_rows(views):
    """(conclusion, old, strict, consensus, holds) of every verdict of НИР-1 and НИР-2."""
    rows = []

    def add(name, get):
        values = [get(views[n]) for n in LABELLINGS]
        rows.append({"conclusion": name, **dict(zip(LABELLINGS, values)), "holds": holds(*values)})
    for criterion in ("К2 M0->M1", "К2 M1->M2", "К4", "К5"):
        for corpus in ("sberquad", "xquad"):
            add(f"НИР-1 {criterion} ({corpus})", lambda v, c=criterion, k=corpus: v["nir1"]["criteria"][c][k])
    for m in ("M0", "M2"):
        add(f"НИР-1 К6 ({m})", lambda v, m=m: v["nir1"]["criteria"]["К6"][m])
    for corpus in ("sberquad_val_eval", "xquad_ru"):
        add(f"НИР-2 В3 ALLOW против B ({corpus})", lambda v, c=corpus: v["nir2"]["main"]["B3"][c]["allow_vs_B"])
        add(f"НИР-2 В3 стражи привязки ({corpus})", lambda v, c=corpus: v["nir2"]["main"]["B3"][c]["guards"])
        add(f"НИР-2 рекомендация S3 ({corpus})", lambda v, c=corpus: v["nir2"]["main"]["B3"][c]["S3_recommended"])
        add(f"НИР-2 В5 ({corpus})", lambda v, c=corpus: v["nir2"]["main"]["B5"][c]["verdict"])
    add("НИР-2 дополнение В3 (E)", lambda v: v["nir2"]["extension"]["B3"]["verdict"])
    add("НИР-2 дополнение В5 (E)", lambda v: v["nir2"]["extension"]["B5"]["verdict"])
    return rows


def nir1_nir2(output=OUTPUT):
    from scripts import review2
    recorded = json.loads((ROOT / "outputs/main_experiment/review_summary.json").read_text(encoding="utf8"))
    if nir1_summary() != recorded:
        raise NotReproduced("НИР-1: the old labels do not give outputs/main_experiment/review_summary.json")
    main_inputs = review2.main_review_inputs()
    ext_inputs = extension_inputs()
    main_old, ext_old = main_inputs[1], ext_inputs[1]
    views, mapping = {}, {}
    for name in LABELLINGS:
        of = labeller(name)
        main_labels = test_labels(main_inputs[0], main_old, "nir2_eval", of)
        ext_labels = test_labels(ext_inputs[0], ext_old, "nir2_extension", of, resolved_eval=main_labels)
        if name == "old":
            mapping = {"main": sum(main_labels[t]["label"] == main_old[t]["label"] for t in main_old),
                       "main_tests": len(main_old),
                       "extension": sum(ext_labels[t]["label"] == ext_old[t]["label"] for t in ext_old),
                       "extension_tests": len(ext_old)}
            if mapping["main"] != len(main_old) or mapping["extension"] != len(ext_old):
                raise NotReproduced(f"НИР-2: the mapping of the old labels differs from triage.read_reviews: {mapping}")
            main_labels, ext_labels = main_old, ext_old  # the recorded pipeline itself
        documents = nir2_documents(main_labels, ext_labels, main_inputs, ext_inputs)
        if name == "old":
            found = reproduce_old(*documents)
            if not all(found.values()):
                raise NotReproduced(f"НИР-2: the old labels do not give the recorded files: {found}")
        rows = None if name == "old" else labelling(name)[0]
        views[name] = {"nir1": nir1_view(nir1_summary(rows)), "nir2": nir2_view(*documents),
                       "nir2_labels": {"main": dict(sorted(Counter(v["label"] for v in main_labels.values()).items())),
                                       "extension": dict(sorted(Counter(v["label"] for v in ext_labels.values()).items()))}}
    document = {"schema": "relabel_sensitivity", "definitions": "research/method.md §24.8, §24.15",
                "independent": False,
                "reproduction": {"nir1_review_summary": True, "nir2_mapping_of_old_labels": mapping,
                                 "nir2_recorded_files": True},
                "labellings": {"old": "the recorded files of the stages", "strict": "labels_strict.jsonl (A1)",
                               "consensus": "labels_consensus.jsonl (A1 and A3)"},
                "views": views, "table": verdict_rows(views)}
    previous = json.loads(output.read_text(encoding="utf8")) if output.exists() else {}
    previous.update({"nir1_nir2": document})
    relabel.write_json(output, previous)
    return document


# ---- НИР-3, семестр 4, NER (§24.16) ---------------------------------------------------------------------------------

EVAL_RUNS = ("eval-sberquad-pbase", "eval-sberquad-pstrict", "eval-xquad-pbase", "eval-xquad-pstrict")


def items_of(rows, archive):
    """{item: label row} of one archive of a labelling."""
    return {uid.split("/", 1)[1]: row for uid, row in rows.items() if uid.startswith(f"{archive}/")}


def nir2_test_labels(name, main_inputs, ext_inputs):
    """{test_id: triage label} of the reviews of NIR-2 under a labelling, the main review first (nir3_eval.prior_labels)."""
    main_old, ext_old = main_inputs[1], ext_inputs[1]
    if name == "old":
        main_labels, ext_labels = main_old, ext_old
    else:
        of = labeller(name)
        main_labels = test_labels(main_inputs[0], main_old, "nir2_eval", of)
        ext_labels = test_labels(ext_inputs[0], ext_old, "nir2_extension", of, resolved_eval=main_labels)
    out = {}
    for labels in (main_labels, ext_labels):
        for test_id, entry in labels.items():
            out.setdefault(test_id, entry["label"])
    return out


def nir3_documents(chain_labels, nir2_labels):
    """review and confirmed_numbers of NIR-3 on a copy of the review with the labels put in (§24.16): `chain_labels` —
    {review item: (label, move)}; `nir2_labels` — {test_id: triage label} for the states with a prior label."""
    from scripts import nir3_eval as ne
    key = json.loads((ne.REVIEW / "key.json").read_text(encoding="utf8"))
    priors_changed = 0
    for item in key["items"]:
        if item["selected"] and not item["review_item"] and item["prior"]:
            label, move = ne.PRIOR_LABELS[nir2_labels[item["state_id"]]]
            priors_changed += [label, move] != item["prior"][:2]
            item["prior"] = [label, move, item["prior"][2]]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "key.json").write_text(json.dumps(key, ensure_ascii=False), encoding="utf8")
        (tmp / "labels.jsonl").write_text("".join(json.dumps({"item": k, "label": v[0], "move": v[1]}) + "\n"
                                                  for k, v in sorted(chain_labels.items())), encoding="utf8")
        with mock.patch.object(ne, "read_labels", lambda directory, key_: chain_labels), \
                mock.patch.object(ne.protocol, "add_addenda", lambda *a, **k: None):
            ne.review(tmp, tmp / "confirmed.json")
            confirmed = loads(ne.confirmed_numbers(tmp))
        read = lambda name: json.loads((tmp / name).read_text(encoding="utf8"))
        return read("summary.json"), read("reading.json"), read("confirmed.json"), confirmed, priors_changed


def nir3_labels(name, rows):
    from scripts import nir3_eval as ne
    if name == "old":
        key = json.loads((ne.REVIEW / "key.json").read_text(encoding="utf8"))
        return ne.read_labels(ne.REVIEW, key)
    return {k: (r["label"], r.get("move")) for k, r in items_of(rows, "nir3_eval").items()}


def acceptance(name, rows):
    from nir4 import review
    from scripts import nir4_detectors as nd
    key = json.loads((nd.ACCEPTANCE / "key.json").read_text(encoding="utf-8"))
    if name == "old":
        labels = review.read_labels(nd.ACCEPTANCE)[0]
    else:
        labels = {k: {"label": r["label"], "move": r.get("move")} for k, r in items_of(rows, "nir4_acceptance").items()}
    return loads(nd.acceptance_reading(key, labels))


def guards(name, rows):
    from scripts import review2
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if name == "old":
            return loads(review2.guards_reading(review2.GUARDS_REVIEW, tmp / "guards_review.json"))
        for file in ("key.json", "packet.jsonl"):
            shutil.copyfile(review2.GUARDS_REVIEW / file, tmp / file)
        new = items_of(rows, "nir4_guards")
        lines = []
        for line in (review2.GUARDS_REVIEW / "labels.jsonl").read_text(encoding="utf-8").splitlines():
            label = json.loads(line)
            label.update(label=new[label["item"]]["label"], move=new[label["item"]].get("move"))
            lines.append(json.dumps(label, ensure_ascii=False) + "\n")
        (tmp / "labels.jsonl").write_text("".join(lines), encoding="utf-8")
        return loads(review2.guards_reading(tmp, tmp / "guards_review.json"))


def eval_packet(run, name, rows):
    """The core of nir4/reading.py::review_numbers repeated on a run of eval (§24.16)."""
    from nir2 import metrics
    from nir4 import reading as nr, review
    directory = ROOT / "outputs/nir4/eval/runs" / run
    key = json.loads((directory / "packet/key.json").read_text(encoding="utf8"))
    boot = json.loads((directory / "settings.json").read_text(encoding="utf8"))["bootstrap"]
    if name == "old":
        labels = {k: v["label"] for k, v in review.read_labels(directory / "packet")[0].items()}
    else:
        labels = {k: r["label"] for k, r in items_of(rows, "nir4_" + run.replace("-", "_")).items()}
    probability = {g: v["inclusion_probability"] for g, v in key["groups"].items()}
    observations = []
    for item in key["items"]:
        if not item["selected"]:
            continue
        label, weight = labels[item["review_item"]], 1.0 / probability[item["group"]]
        observations.append({"context_cluster": item["context_cluster"], "length": item["length"], "weight": weight,
                             "lower": weight * (label in review.FALSE_ALARM),
                             "upper": weight * (label in review.FALSE_ALARM + ("ambiguous",)), "label": label})
    corpus = metrics.Corpus({o["context_cluster"] for o in observations}, boot["seed"], boot["resamples"])

    def shares(part):
        return {"observations": len(part), "lower": nr.ratio(corpus, part, "lower", "weight"),
                "upper": nr.ratio(corpus, part, "upper", "weight"),
                "labels": dict(sorted(Counter(o["label"] for o in part).items()))}
    return loads({"all": shares(observations),
                  "by_length": {"1": shares([o for o in observations if o["length"] == 1]),
                                "2+": shares([o for o in observations if o["length"] >= 2])}})


VERB_FINAL_THRESHOLD = 0.6  # method.md §23.4, unchanged


def verb_final(name, rows):
    """The rule of §23.4 repeated on the items of scan.json: unfit — the recorded strict measure (old) or «not
    suitable» of the labelling (§24.16)."""
    scan = json.loads((ROOT / "outputs/nir4/verb_final/scan.json").read_text(encoding="utf8"))
    unfit = (lambda i: i["strict_unfit"]) if name == "old" else \
        (lambda i: not rows[f"nir1_main_{i['corpus']}/{i['item']}"]["suitable"])
    flagged = [i for i in scan["items"] if i["allowed"] and i["flagged"]]
    k = sum(unfit(i) for i in flagged)
    share = round(k / len(flagged), 3) if flagged else None
    return {"flagged_allowed": len(flagged), "unfit_among_flagged_allowed": k, "share": share,
            "accepted": share is not None and share >= VERB_FINAL_THRESHOLD}


def ner(name, rows):
    from nir_ner import review
    from scripts import ner_eval
    if name == "old":
        return loads(ner_eval.ingest_review(write=False))
    labels = {k: r["label"] for k, r in items_of(rows, "ner_eval").items()}
    with mock.patch.object(review, "read_reviews", lambda *a, **k: labels):
        return loads(ner_eval.ingest_review(write=False))


def rest_reproduction(docs):
    """The old labels against the records (§24.16)."""
    from scripts import nir3_eval as ne, nir4_detectors as nd, review2
    read = lambda path: json.loads(Path(path).read_text(encoding="utf8"))
    summary, reading_, chains, confirmed, priors_changed = docs["nir3"]
    found = {"nir3_priors_rebuilt": priors_changed == 0,
             "nir3_summary": summary == read(ne.REVIEW / "summary.json"),
             "nir3_reading": reading_ == read(ne.REVIEW / "reading.json"),
             "nir3_confirmed_chains": chains == read(ROOT / "outputs/nir3/critical_chains_confirmed.json"),
             "nir3_confirmed_numbers": confirmed == read(ROOT / "outputs/nir3/conclusions.json")["confirmed"],
             "acceptance": docs["acceptance"] == read(nd.ACCEPTANCE / "acceptance.json")["detectors"],
             "guards": docs["guards"] == read(review2.GUARDS_READING),
             "verb_final": (docs["verb_final"]["flagged_allowed"], docs["verb_final"]["unfit_among_flagged_allowed"],
                            docs["verb_final"]["share"], docs["verb_final"]["accepted"]) ==
                           tuple(read(ROOT / "outputs/nir4/verb_final/scan.json")["rule"][k] for k in
                                 ("flagged_allowed", "strict_unfit_among_flagged_allowed", "share", "accepted")),
             "ner": docs["ner"] == read(ROOT / "outputs/ner/eval/review/summary.json")}
    for run in EVAL_RUNS:
        recorded = read(ROOT / "outputs/nir4/eval/runs" / run / "read/reading.json")["review"]
        found[f"eval {run}"] = docs["eval"][run] == {k: recorded[k] for k in ("all", "by_length")}
    return found


def rest_view(docs):
    summary, reading_, chains, confirmed, _ = docs["nir3"]
    return {"nir3": {"labels": summary["counts"]["labels"], "sound": summary["counts"]["labels"].get("sound", 0),
                     "estimated_sound": confirmed["all"]["estimated_sound"],
                     "false_alarm_share": [confirmed["all"]["false_alarm_share_lower"],
                                           confirmed["all"]["false_alarm_share_upper"]],
                     "false_alarms_per_100_questions": summary["false_alarms_per_100_questions"]["all"],
                     "c3": {k: {"a": v["lower"]["a"]["value"], "b": v["lower"]["b"]["value"],
                                "difference": v["lower"]["difference"], "verdict": v["verdict"]}
                            for k, v in reading_["c3"]["comparisons"].items()},
                     "c3_main": reading_["c3"]["main"], "c4": reading_["c4"]},
            "acceptance": {"detectors": {n: {"p1": d["main"]["flagged"]["share"], "p0": d["main"]["unflagged"]["share"],
                                             "difference": d["main"]["difference"], "interval": d["main"]["interval"],
                                             "accepted": d["accepted"]} for n, d in docs["acceptance"].items()},
                           "default_profile": "P-guard" if any(d["accepted"] for d in docs["acceptance"].values())
                           else "P-strict"},
            "guards": {"all": {k: docs["guards"]["all"][k] for k in ("items", "defective", "share", "wilson95")},
                       "by_guard": {g: {k: v[k] for k in ("items", "defective", "share")}
                                    for g, v in docs["guards"]["by_guard"].items()}},
            "eval_packets": {run: {b: docs["eval"][run]["all"][b] for b in ("observations", "lower", "upper")}
                             for run in EVAL_RUNS},
            "verb_final": docs["verb_final"],
            "ner": {"h2": docs["ner"]["h2"], "B - ALLOW": docs["ner"]["differences"]["B - ALLOW"],
                    "false_alarm_by_tests": {layer: docs["ner"]["by_tests"][layer].get("false_alarm")
                                             for layer in ("ALLOW", "B")},
                    "labels": docs["ner"]["labels"]}}


def rest_rows(views):
    rows = []

    def add(name, get):
        values = [get(views[n]) for n in LABELLINGS]
        rows.append({"conclusion": name, **dict(zip(LABELLINGS, values)), "holds": holds(*values)})
    comparisons = list(views["old"]["nir3"]["c3"])
    for k in comparisons:
        tag = " (главное)" if k == "length >= 2 - length 1" else ""
        add(f"НИР-3 Ц3 {k}{tag}", lambda v, k=k: v["nir3"]["c3"][k]["verdict"])
    add("НИР-3 Ц4", lambda v: v["nir3"]["c4"]["verdict"])
    for detector in views["old"]["acceptance"]["detectors"]:
        add(f"Семестр 4: приёмка детектора {detector}", lambda v, d=detector: v["acceptance"]["detectors"][d]["accepted"])
    add("Семестр 4: профиль по умолчанию", lambda v: v["acceptance"]["default_profile"])
    add("Семестр 4: правило §23.4 verb_final", lambda v: v["verb_final"]["accepted"])
    add("NER Н2", lambda v: v["ner"]["h2"])
    return rows


def rest(output=OUTPUT):
    from scripts import review2
    main_inputs, ext_inputs = review2.main_review_inputs(), extension_inputs()
    views, reproduction = {}, None
    for name in LABELLINGS:
        rows = None if name == "old" else labelling(name)[0]
        docs = {"nir3": nir3_documents(nir3_labels(name, rows), nir2_test_labels(name, main_inputs, ext_inputs)),
                "acceptance": acceptance(name, rows), "guards": guards(name, rows),
                "eval": {run: eval_packet(run, name, rows) for run in EVAL_RUNS},
                "verb_final": verb_final(name, rows), "ner": ner(name, rows)}
        if name == "old":
            reproduction = rest_reproduction(docs)
            if not all(reproduction.values()):
                raise NotReproduced(f"the old labels do not give the records: {reproduction}")
        views[name] = rest_view(docs)
    document = {"definitions": "research/method.md §24.16", "independent": False, "reproduction": reproduction,
                "views": views, "table": rest_rows(views)}
    previous = json.loads(output.read_text(encoding="utf8")) if output.exists() else {}
    previous["rest"] = document
    previous["table_all"] = previous["nir1_nir2"]["table"] + document["table"]
    relabel.write_json(output, previous)
    return document


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("nir1nir2", help="НИР-1 и НИР-2 при прежней, строгой и консенсусной разметке (§24.15)")
    sub.add_parser("rest", help="НИР-3, семестр 4, NER и сводная таблица (§24.16)")
    args = cli.parse_args()
    if args.command == "nir1nir2":
        document = nir1_nir2()
    elif args.command == "rest":
        document = rest()
    for row in document["table"]:
        print(f"{row['conclusion']}: {row['old']} | {row['strict']} | {row['consensus']} | {row['holds']}")


if __name__ == "__main__":
    main()
