"""NIR-2 QA models (PLAN_NIR2.md, Задача 3).

download [--model NAME]  — pinned files once, hashes -> outputs/nir2/models/<name>/model.json.
cuda                     — torch build, torch.cuda.is_available(), GPU, driver.
membership               — research/NIR2.md §9.1: F1 on train vs validation questions of the dev contexts
                           -> outputs/nir2/models/membership.json (GPU).
tydiqa-overlap           — Russian TyDi QA GoldP passages (training data of mbert_tydiqa) vs the NIR-2 corpora.
timing --device cuda|cpu — 100 questions of the dev part (hash order) per model; seconds per question and an
                           extrapolation to the experiment -> outputs/nir2/models/timing.json (one entry per device).
Inference only, no training.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir2 import models
from scripts.audit_sberquad import canonical, digest, write_atomic

TIMING = models.OUTPUT / "timing.json"
TIMING_SEED = "nir2-timing-2026-09-27"
TIMING_INPUT = "data/sberquad_val_dev.jsonl"
# Questions of the NIR-2 corpora (research/NIR2.md §8) and the NIR-1 M2 runs used to estimate tests per question.
CORPUS_QUESTIONS = {"sberquad_val_eval": 3139, "xquad_ru": 1190}
M2_RUNS = {"sberquad_val_eval": "outputs/main_experiment/sberquad/M2/run.jsonl",
           "xquad_ru": "outputs/main_experiment/xquad/M2/run.jsonl"}


def timing_rows():
    rows = [json.loads(line) for line in (ROOT / TIMING_INPUT).read_text(encoding="utf8").splitlines()]
    return sorted(rows, key=lambda r: digest(f"{TIMING_SEED}\n{r['id']}"))[:100]


def tests_per_question():
    """Unique candidate texts with all answers mapped per source question in the NIR-1 M2 runs (layer B size)."""
    result = {}
    for corpus, path in M2_RUNS.items():
        questions, tests = 0, set()
        with (ROOT / path).open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                questions += 1
                for candidate in record.get("candidates") or []:
                    answers = candidate.get("mapped_answers") or []
                    if answers and all(a.get("status") == "MAPPED" for a in answers):
                        tests.add((record["source_sha256"], candidate["context_sha256"],
                                   tuple(a["start"] for a in answers)))
        result[corpus] = round(len(tests) / questions, 4)
    return result


def timing(device):
    rows = timing_rows()
    pairs = [(r["context"], r["question"]) for r in rows]
    per_test = tests_per_question()
    calls = {c: round(CORPUS_QUESTIONS[c] * (1 + per_test[c])) for c in CORPUS_QUESTIONS}
    entry = {"device": None, "questions": len(rows), "input": TIMING_INPUT, "seed": TIMING_SEED,
             "input_ids_sha256": digest("\n".join(str(r["id"]) for r in rows)), "models": {},
             "extrapolation_basis": {"tests_per_question_nir1_m2": per_test, "model_calls_per_model": calls,
                                     "note": "calls = questions x (1 + layer-B tests per question); S2, D and S3 "
                                             "texts are subsets of B or cache hits. Contexts of NIR-1 M2 runs "
                                             "stand in for the eval corpora"}}
    import torch
    for name in models.MODELS:
        started = time.perf_counter()
        reader = models.Reader(name, device)
        loaded = time.perf_counter()
        reader.predict(pairs[:4])  # warm-up (kernels, allocator), not timed
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        for start in range(0, len(pairs), 8):
            reader.predict(pairs[start:start + 8])
        if device == "cuda":
            torch.cuda.synchronize()
        seconds = (time.perf_counter() - begin) / len(pairs)
        entry["device"] = models.device_info(device)
        entry["models"][name] = {
            "load_seconds": round(loaded - started, 2), "seconds_per_question": round(seconds, 4),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20) if device == "cuda" else None,
            "experiment_minutes": {c: round(n * seconds / 60, 1) for c, n in calls.items()
                                   if models.MODELS[name]["sberquad_metrics" if c == "sberquad_val_eval"
                                                          else "xquad_metrics"]}}
        del reader
        if device == "cuda":
            torch.cuda.empty_cache()
    entry["total_experiment_hours"] = round(sum(sum(m["experiment_minutes"].values())
                                                for m in entry["models"].values()) / 60, 2)
    document = json.loads(TIMING.read_text(encoding="utf8")) if TIMING.exists() else {}
    document[device] = entry
    write_atomic(TIMING, json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return entry


MEMBERSHIP = models.OUTPUT / "membership.json"
MEMBERSHIP_PREDICTIONS = models.OUTPUT / "membership_predictions.jsonl"
CONTROLS = ["mbert_squad1", "xlmr_large_squad2", "mdeberta_squad2"]
MEMBERSHIP_MARGIN = 5.0  # F1 points (research/NIR2.md §9.1, fixed before the run)


def membership():
    """research/NIR2.md §9.1: F1 on HF-train questions (B) minus F1 on HF-validation questions (A), dev contexts."""
    import numpy as np
    from nir2 import data
    from scripts import main_experiment as nir1
    from scripts.qa_pilot import score
    dev = [json.loads(line) for line in (ROOT / data.FILES["dev"]).read_text(encoding="utf8").splitlines()]
    contexts = sorted({r["context"] for r in dev})
    train = data.load({"train": data.sources()["train"]})["train"]
    rows = [("A", r) for r in dev] + [("B", r) for r in train if r["context"] in set(contexts)]
    position = {c: i for i, c in enumerate(contexts)}
    weights = nir1.resamples([digest(c) for c in contexts])
    names = [*models.MODELS, *models.DIAGNOSTIC]
    result = {"rule": "research/NIR2.md §9.1", "margin_f1_points": MEMBERSHIP_MARGIN, "contexts": len(contexts),
              "questions": {s: sum(1 for x, _ in rows if x == s) for s in "AB"},
              "question_ids_sha256": {s: digest("\n".join(str(r["id"]) for x, r in rows if x == s)) for s in "AB"},
              "metric": "qa_pilot.score (SQuAD v1.1), F1 x 100", "models": {}}
    draws, saved, per_model = {}, [], {}
    for name in names:
        reader = models.Reader(name, "cuda")
        answers = []
        for start in range(0, len(rows), 16):
            answers += reader.predict([(r["context"], r["question"]) for _, r in rows[start:start + 16]])
        del reader
        saved.extend(canonical({"model": name, "id": str(row["id"]), "part": part, "context_sha256": digest(row["context"]),
                                "text": answer["text"], "start": answer["start"]}) + "\n"
                     for (part, row), answer in zip(rows, answers))
        vectors = {k: np.zeros(len(contexts)) for k in ("fA", "nA", "fB", "nB", "eA", "eB")}
        per_model[name] = []
        for (part, row), answer in zip(rows, answers):
            em, f1, _ = score(answer["text"], row["answers"]["text"])
            per_model[name].append(100 * f1)
            i = position[row["context"]]
            vectors["f" + part][i] += 100 * f1
            vectors["e" + part][i] += 100 * em
            vectors["n" + part][i] += 1
        fa = (weights @ vectors["fA"]) / (weights @ vectors["nA"])
        fb = (weights @ vectors["fB"]) / (weights @ vectors["nB"])
        draws[name] = fb - fa
        point = lambda k, n: round(float(vectors[k].sum() / vectors[n].sum()), 2)
        result["models"][name] = {"f1_A_validation": point("fA", "nA"), "f1_B_train": point("fB", "nB"),
                                  "em_A_validation": point("eA", "nA"), "em_B_train": point("eB", "nB"),
                                  "delta": round(point("fB", "nB") - point("fA", "nA"), 2)}
    baseline = np.mean([draws[c] for c in CONTROLS], axis=0)
    point0 = float(np.mean([result["models"][c]["delta"] for c in CONTROLS]))
    result["delta0_controls"] = round(point0, 2)
    for name in names:
        excess = draws[name] - baseline
        low, high = np.percentile(excess, [2.5, 97.5])
        entry = result["models"][name]
        entry["delta_minus_delta0"] = {"value": round(entry["delta"] - point0, 2),
                                       "ci95": [round(float(low), 2), round(float(high), 2)]}
        if models.spec_of(name)["sberquad_splits_trained"]:  # the rule of §9.1 reads SberQuAD-trained models only
            entry["reading"] = ("train questions memorised, validation not seen"
                                if entry["delta_minus_delta0"]["value"] >= MEMBERSHIP_MARGIN and low > 0
                                else "possible training on validation")
    control = result["models"]["den4ikai_rubert_large"]
    result["check_sensitive"] = control["delta_minus_delta0"]["value"] <= 0
    # Added after the results were seen (not part of the rule of §9.1): the size of the memorisation effect.
    # predictions_.json of the positive control lists the questions it was evaluated on, i.e. did NOT train on;
    # G = F1(seen by it) - F1(not seen by it) over A and B together, G0 = mean G of the three controls.
    unseen = set(map(str, json.loads((models.model_dir("den4ikai_rubert_large") / "predictions_.json")
                                     .read_text(encoding="utf8"))))
    calibration = {"note": "added after the results were seen; descriptive, not a criterion of §9.1",
                   "questions_unseen_by_control": sum(str(r["id"]) in unseen for _, r in rows),
                   "questions_seen_by_control": sum(str(r["id"]) not in unseen for _, r in rows), "models": {}}
    gap_draws = {}
    for name in names:
        vectors = {k: np.zeros(len(contexts)) for k in ("fS", "nS", "fU", "nU")}
        for (part, row), line in zip(rows, per_model[name]):
            side = "U" if str(row["id"]) in unseen else "S"
            i = position[row["context"]]
            vectors["f" + side][i] += line
            vectors["n" + side][i] += 1
        with np.errstate(invalid="ignore", divide="ignore"):
            gap_draws[name] = (weights @ vectors["fS"]) / (weights @ vectors["nS"]) - \
                              (weights @ vectors["fU"]) / (weights @ vectors["nU"])
        calibration["models"][name] = {"gap_seen_minus_unseen": round(float(vectors["fS"].sum() / vectors["nS"].sum()
                                                                            - vectors["fU"].sum() / vectors["nU"].sum()), 2)}
    base = np.mean([gap_draws[c] for c in CONTROLS], axis=0)
    for name in names:
        low, high = np.nanpercentile(gap_draws[name] - base, [2.5, 97.5])
        entry = calibration["models"][name]
        entry["minus_controls"] = {"value": round(entry["gap_seen_minus_unseen"] - float(np.mean(
            [calibration["models"][c]["gap_seen_minus_unseen"] for c in CONTROLS])), 2),
            "ci95": [round(float(low), 2), round(float(high), 2)]}
    result["calibration_after_results"] = calibration
    write_atomic(MEMBERSHIP_PREDICTIONS, "".join(saved))
    result["predictions_sha256"] = digest(MEMBERSHIP_PREDICTIONS.read_bytes())
    write_atomic(MEMBERSHIP, json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    return result


TYDIQA = {"dataset": "google-research-datasets/tydiqa", "revision": "da78f23f9119363459acbaf46bf89426ff26c259",
          "files": {"train": ("secondary_task/train-00000-of-00001.parquet",
                              "8139944554bcd89f6c4b167b93c9a63ec44a6d97b8caebe049061f78fcc0e786"),
                    "validation": ("secondary_task/validation-00000-of-00001.parquet",
                                   "38760fbfc8fa4d0765026d56cfbb65a39231ad8cf5afef40f9c962a26bd3f94d")}}
TYDIQA_OVERLAP = models.OUTPUT / "tydiqa_overlap.json"


def tydiqa_overlap():
    """Russian TyDi QA GoldP passages (training data of mbert_tydiqa) against the NIR-2 corpora: counts only."""
    from nir2 import data
    from scripts import main_experiment as nir1
    passages = {}
    for split, (file, sha256) in TYDIQA["files"].items():
        path = nir1.fetch(TYDIQA["dataset"], TYDIQA["revision"], file, sha256,
                          ROOT / ".cache/tydiqa" / f"secondary_task-{split}-{TYDIQA['revision'][:12]}.parquet")
        rows = nir1.read_parquet(path)
        passages[split] = {data.normalized(r["context"]) for r in rows if str(r["id"]).startswith("russian")}
    corpora = {name: {data.normalized(json.loads(line)["context"])
                      for line in (ROOT / path).read_text(encoding="utf8").splitlines()}
               for name, path in {"sberquad_val": data.FILES["all"], "xquad_ru": "data/xquad_ru.jsonl"}.items()}
    result = {"source": TYDIQA, "comparison": "NFC and collapsed whitespace; exact, and one text contained in the other",
              "russian_passages": {s: len(p) for s, p in passages.items()}, "overlap": {}}
    for split, ref in passages.items():
        joined = "\n".join(ref)
        for name, contexts in corpora.items():
            exact = contexts & ref
            inside = {c for c in contexts - exact if c in joined}
            contains = {c for c in contexts - exact - inside if any(p in c for p in ref if len(p) >= 100)}
            result["overlap"][f"{split}/{name}"] = {"contexts": len(contexts), "exact": len(exact),
                                                    "context_inside_passage": len(inside),
                                                    "passage_inside_context": len(contains)}
    write_atomic(TYDIQA_OVERLAP, json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    return result


def cuda():
    import torch
    info = {"torch": torch.__version__, "torch_cuda": torch.version.cuda, "available": torch.cuda.is_available()}
    if info["available"]:
        info.update(models.device_info("cuda"))
    return info


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["download", "cuda", "timing", "membership", "tydiqa-overlap"])
    cli.add_argument("--model", choices=sorted([*models.MODELS, *models.DIAGNOSTIC]))
    cli.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = cli.parse_args()
    if args.command == "download":
        for name in [args.model] if args.model else models.MODELS:
            document = models.download(name)
            print(name, document["parameters"], "parameters")
    elif args.command == "tydiqa-overlap":
        result = tydiqa_overlap()
        print(json.dumps({k: v for k, v in result.items() if k != "source"}, ensure_ascii=False))
    elif args.command == "membership":
        result = membership()
        print(json.dumps({n: m["delta_minus_delta0"] for n, m in result["models"].items()}),
              "sensitive:", result["check_sensitive"])
    elif args.command == "cuda":
        print(json.dumps(cuda(), ensure_ascii=False))
    else:
        entry = timing(args.device)
        print(json.dumps({n: m["seconds_per_question"] for n, m in entry["models"].items()}),
              entry["total_experiment_hours"], "h")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
