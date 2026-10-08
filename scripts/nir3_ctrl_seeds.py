"""Two more copies of the control model of the NIR-2 extension with other seeds (PLAN_NIR3.md, Задача 22).

An ablation outside the frozen model set of NIR-3 (research/nir3_manifest.json): the copies do not change the
verdicts of the protocol; their results are written beside those of mdeberta_ctrl. Training follows the extension
protocol of NIR-2 (research/nir2_extension_protocol.md §4) by running scripts/nir2_train.py as it is, with the
settings of nir2/extension.py::TRAINING where only the seed changes (and with it the name and the output paths).
The copies enter the registry of nir2/models.py in this process only (register); no NIR-2 file changes.

plan        — before any training: seeds, names, the quality threshold of the extension protocol and the plan of the
              comparisons (Ц1 and Ц2 on sberquad_val_eval by research/nir3_protocol.md §8) -> addenda
              kind "ctrl_seeds_plan".
train SEED  — GPU, the card free (nvidia-smi): weights -> .cache/qa_model/ctrl/<name>/, training manifest
              -> outputs/nir3/ctrl_seeds/training/<name>.json, model.json -> outputs/nir3/ctrl_seeds/models/<name>/.
              Once per copy.
sanity SEED — GPU: mean F1 on data/ctrl_sanity.jsonl against the threshold 0.70 (scripts/nir2_train.py::sanity); a
              copy below the threshold (or a diverged one) is recorded as it is -> addenda kind "ctrl_seed_model".
runs SEED   — GPU: the strategies S0–S4 of the protocol (D = 4, b = 4, budget 64) on the stored spaces of
              sberquad_val_eval (Задача 18) in the two read combos R1|P-base and R2|P-wide, with the segments check
              of Задача 18 -> outputs/nir3/eval/runs/sberquad_val_eval/<name>/ (beside mdeberta_ctrl); addenda
              kind "ctrl_seed_run".
read        — Ц1 and Ц2 by the rules of the protocol (scripts/nir3_eval.py read_c1, read_c2) for every copy and
              again for mdeberta_ctrl, which must equal Задача 19 -> outputs/nir3/ctrl_seeds/reading.json; addenda
              kind "ctrl_seeds_reading".
Every GPU step stops before it starts when the GPU time of the task with its estimate would exceed GPU_HOURS.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir2 import extension, models, runner
from nir3 import adapter, parse_cache, reading
from scripts import nir2_train, nir3_eval as ev, nir3_protocol as protocol, nir3_resources as resources
from scripts.audit_sberquad import canonical, digest, write_atomic

TASK = "Задача 22"
BASE = extension.TRAINING["name"]  # mdeberta_ctrl, seed 20261001
SEEDS = (20261002, 20261003)
OUT = ROOT / "outputs/nir3/ctrl_seeds"
CORPUS = ev.SETTINGS["reading"]["main_corpus"]  # sberquad_val_eval
READ = (ev.SETTINGS["main_combo"], ev.SETTINGS["second_combo"])
GPU_HOURS = 3.5
# seconds of the same steps for mdeberta_ctrl: training and sanity of NIR-2, its run of Задача 18 (six combos)
ESTIMATE = {"train": 1912.2, "sanity": 23.2, "runs": 881.4}
FREE_MIB, FREE_UTILIZATION = 2048, 20  # the card counts as free below these


def name_of(seed):
    return f"{BASE}_{seed}"


NAMES = {name_of(s): s for s in SEEDS}
_record_path = models.record_path


def record_path(name):
    return OUT / "models" / name / "model.json" if name in NAMES else _record_path(name)


def register():
    """The copies in the registry of nir2/models.py for this process only; their records under outputs/nir3/."""
    for name, seed in NAMES.items():
        if name not in models.TRAINED:
            models.TRAINED[name] = {
                **models.TRAINED[BASE], "directory": f".cache/qa_model/ctrl/{name}", "copy_of": BASE, "seed": seed,
                "origin": f"a copy of {BASE} trained here with the seed {seed} (PLAN_NIR3.md, {TASK}); everything "
                          "else as for the control model of the extension",
                "sberquad_evidence": {**models.TRAINED[BASE]["sberquad_evidence"],
                                      "membership_check": f"not run for the copies ({TASK} checks the quality "
                                                          "threshold only)",
                                      "decision": "ablation of NIR-3 on sberquad_val_eval, outside the frozen set"}}
    models.record_path = record_path


def settings(seed):
    """The training settings of the extension protocol with the seed of the copy (and its name)."""
    return {**extension.TRAINING, "seed": seed, "name": name_of(seed)}


def use(seed):
    """scripts/nir2_train.py set to one copy: its settings and the output directory of NIR-3."""
    nir2_train.T = settings(seed)
    nir2_train.TRAINING_OUTPUT = OUT / "training"


def relative(path):
    return Path(path).relative_to(ROOT).as_posix()


def gpu_free():
    """(free, state) of the card by nvidia-smi: memory used and utilization below the limits."""
    try:
        line = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return False, None
    used, utilization = (int(x) for x in line.split(","))
    return used < FREE_MIB and utilization < FREE_UTILIZATION, {"memory_used_mib": used, "utilization": utilization}


def gpu_seconds():
    """GPU time of the task so far: training and sanity of every copy and its runs."""
    total = 0.0
    for name in NAMES:
        path = OUT / "training" / f"{name}.json"
        if path.exists():
            document = json.loads(path.read_text(encoding="utf8"))
            total += document.get("seconds", 0) + ((document.get("sanity") or {}).get("seconds") or 0)
        run = ev.RUNS / CORPUS / name / "search_run.json"
        if run.exists():
            total += json.loads(run.read_text(encoding="utf8"))["seconds_this_run"]
    return total


def ensure_budget(step):
    used = gpu_seconds()
    if used + ESTIMATE[step] > GPU_HOURS * 3600:
        raise SystemExit(f"{step}: {used / 3600:.2f} h used, the estimate {ESTIMATE[step] / 3600:.2f} h would exceed "
                         f"{GPU_HOURS} h of {TASK}; stop and record what was done")
    return used


def registered(kind):
    document = json.loads(protocol.MANIFEST.read_text(encoding="utf8"))
    return {e["key"]: e for e in document["addenda"] if e["kind"] == kind}


def plan():
    """The addenda entry written before any training."""
    base = extension.TRAINING
    entry = {"kind": "ctrl_seeds_plan", "key": TASK, "base_model": BASE, "base_seed": base["seed"],
             "copies": [{"name": n, "seed": s} for n, s in NAMES.items()],
             "training": "scripts/nir2_train.py::train as it is; settings of nir2/extension.py::TRAINING with only "
                         "the seed changed (the name and the output paths follow it); research/nir2_extension_"
                         "protocol.md §4; same data data/ctrl_train.jsonl",
             "training_settings_sha256_without_seed_and_name": digest(canonical(
                 {k: v for k, v in base.items() if k not in ("seed", "name")})),
             "threshold": {"data": base_file("ctrl_sanity"), "metric": base["sanity_metric"],
                           "threshold_f1": base["sanity_threshold_f1"],
                           "rule": "mean F1 >= threshold: passed; a copy below it, or a diverged one, is recorded "
                                   "as it is (research/nir2_extension_protocol.md §4)"},
             "comparisons": {
                 "corpus": CORPUS, "rules": "research/nir3_protocol.md §8, per model",
                 "runs": "S0–S4 of the protocol (D = 4, b = 4, budget 64) on the stored spaces of Задача 18, the "
                         "combos R1|P-base and R2|P-wide only",
                 "c1": {"population": "chain questions", "budget": ev.SETTINGS["reading"]["c1_budget"],
                        "best_chain_strategy": {c: ev.SETTINGS["reading"]["c1_best_chain_strategy"][c] for c in READ},
                        "comparison": "share of chain questions with a violation, best chain strategy - S0, paired"},
                 "c2": {"budget": ev.SETTINGS["reading"]["c2_budget"],
                        "comparisons": [f"{a} - {b}" for a, b in ev.SETTINGS["reading"]["c2_comparisons"]],
                        "measure": "measure 1 on the questions with |S(D)| > B (verdict); measure 2 descriptive"},
                 "main_copy": f"{BASE} read again from its runs of Задача 18; must equal Задача 19"},
             "status": "ablation outside the frozen model set: the verdicts of the protocol do not change; results "
                       "beside mdeberta_ctrl",
             "gpu_limit_hours": GPU_HOURS,
             "stop_rule": "a GPU step does not start if the GPU time with its estimate would exceed the limit; what "
                          "was done is recorded"}
    return protocol.add_addenda([entry], TASK)


def base_file(kind):
    return extension.FILES[kind]


def train(seed, device="cuda"):
    if TASK not in registered("ctrl_seeds_plan"):
        raise SystemExit("write the plan first (plan)")
    free, state = gpu_free()
    if not free:
        raise SystemExit(f"the card is not free: {state}")
    ensure_budget("train")
    use(seed)
    name = name_of(seed)
    path = nir2_train.training_manifest_path(name)
    if path.exists():
        raise SystemExit(f"{name} is trained once; {relative(path)} exists")
    try:
        nir2_train.train(False, device)
    finally:
        if path.exists():  # the manifest of a trained or diverged copy names this task
            document = json.loads(path.read_text(encoding="utf8"))
            document.update(task=f"НИР-3, {TASK}: copy of {BASE} with the seed {seed} (scripts/nir2_train.py::train, "
                                 "only the seed changed)", gpu_before=state)
            write_atomic(path, json.dumps(document, ensure_ascii=False) + "\n")
    return json.loads(path.read_text(encoding="utf8"))


def sanity(seed, device="cuda"):
    """The threshold once (trained copy) and the addenda entry of the copy (also for a diverged one)."""
    use(seed)
    name = name_of(seed)
    manifest = nir2_train.training_manifest_path(name)
    training = json.loads(manifest.read_text(encoding="utf8"))
    result = training.get("sanity")
    if training["status"] == "trained" and result is None:
        ensure_budget("sanity")
        result = nir2_train.sanity(False, device)
        training = json.loads(manifest.read_text(encoding="utf8"))
    entry = {"kind": "ctrl_seed_model", "key": name, "seed": seed, "status": training["status"],
             "training_manifest": relative(manifest), "training_manifest_sha256": digest(manifest.read_bytes()),
             "loss": {k: v for k, v in training["loss"].items() if k != "per_step"},
             "divergence": training.get("divergence"),
             "gpu_seconds": {"training": training["seconds"], "sanity": result["seconds"] if result else None}}
    if result:
        record = models.record_path(name)
        problems = models.verify_files(name)
        if problems:
            raise SystemExit(f"{name}: weight files changed: {problems}")
        entry.update(record=relative(record), record_sha256=digest(record.read_bytes()),
                     files_sha256={f: v["sha256"] for f, v in json.loads(record.read_text(encoding="utf8"))
                                   ["files"].items()},
                     sanity_mean_f1=result["mean_f1"], sanity_passed=result["passed"],
                     sanity_predictions_sha256=result["predictions_sha256"])
    protocol.add_addenda([entry], TASK)
    return entry


def run_copy(seed, device="cuda"):
    """The two read combos on every question of the sample, as run_model of Задача 18 does for all six."""
    name = name_of(seed)
    model_entry = registered("ctrl_seed_model").get(name)
    if model_entry is None or model_entry["status"] != "trained":
        raise SystemExit(f"{name}: no trained copy recorded (sanity first)")
    ev.require_freeze()
    parse_cache.require_free(ROOT)
    ensure_budget("runs")
    ev.COMBOS = tuple(tuple(c.split("|")) for c in READ)  # question_runs reads the module global
    rows = [(i, row) for i, row in enumerate(ev.rows_of(CORPUS)) if ev.in_sample(row["context"])]
    directory = ev.RUNS / CORPUS / name
    directory.mkdir(parents=True, exist_ok=True)
    searches, states = directory / "searches.jsonl", directory / "states.jsonl"
    per_question = len(ev.COMBOS) * len(ev.STRATEGIES)
    done = ev.complete_questions(searches, per_question)
    excluded = ev.excluded_contexts(CORPUS, name)
    model_oracle = resources.TimedOracle(name, device)
    before = ev.gpu_state()
    started, counts = time.time(), Counter()
    print(CORPUS, name, len(rows), "questions,", len(done), "done before; GPU", before, flush=True)
    with searches.open("a", encoding="utf8", newline="\n") as out, \
            states.open("a", encoding="utf8", newline="\n") as out_states:  # LF (PLAN_REVIEW_FIXES.md, Задача 4)
        for count, (index, row) in enumerate([(i, r) for i, r in rows if i not in done], 1):
            skip = digest(row["context"]) in excluded
            check = ev.fraction(ev.SEGMENTS_SEED, row["context"]) < ev.SEGMENTS_SHARE
            lines, exports = ev.question_runs(ev.load_spaces(CORPUS, index), model_oracle, skip, check, counts)
            out.write("".join(l + "\n" for l in lines))
            out_states.write("".join(e + "\n" for e in exports))
            out.flush()
            out_states.flush()
            if count % 200 == 0:
                model_oracle.flush()
                print(CORPUS, name, len(done) + count, round(time.time() - started, 1), flush=True)
    model_oracle.flush()
    assert ev.complete_questions(searches, per_question) == {i for i, _ in rows}
    exports = sorted(set(l for l in states.read_text(encoding="utf8").splitlines() if l.strip()))
    write_atomic(states, "".join(l + "\n" for l in exports))
    manifest = {
        "schema": "nir3_search_run", "task": TASK, "role": f"ablation: copy of {BASE}, seed {seed}",
        "corpus": CORPUS, "model": runner.model_identity(name), "adapter_settings": adapter.SETTINGS,
        "adapter_settings_sha256": adapter.settings_sha256(), "device": models.device_info(device),
        "gpu_before": before, "input": ev.FILES[CORPUS], "input_sha256": digest((ROOT / ev.FILES[CORPUS]).read_bytes()),
        "questions": len(rows), "combos": list(READ), "strategies": ev.SETTINGS["strategies"],
        "budget": ev.RUN_BUDGET, "depth_cap": ev.CAP, "excluded_contexts": len(excluded),
        "searches_sha256": digest(searches.read_text(encoding="utf8")),
        "states_sha256": digest(states.read_text(encoding="utf8")), "states": len(exports),
        "segments_checked_this_run": counts["segments_checked"], "calls_this_run": model_oracle.calls,
        "cache_hits_this_run": model_oracle.hits, "model_seconds_this_run": round(model_oracle.model_seconds, 1),
        "load_seconds": round(model_oracle.load_seconds, 1), "seconds_this_run": round(time.time() - started, 1),
        "peak_vram_mb": runner.vram_peak(), "summary": ev.summary_of(searches), "status": "complete"}
    write_atomic(directory / "search_run.json", json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    protocol.add_addenda([{"kind": "ctrl_seed_run", "key": f"{CORPUS}|{name}",
                           "manifest": relative(directory / "search_run.json"),
                           "searches_sha256": manifest["searches_sha256"], "states_sha256": manifest["states_sha256"],
                           "questions": len(rows), "segments_checked": counts["segments_checked"],
                           "seconds": manifest["seconds_this_run"], "summary": manifest["summary"]}], TASK)
    model_oracle.unload()
    return manifest


def as_json(value):
    return json.loads(json.dumps(value, ensure_ascii=False, default=sorted))


def read(path=OUT / "reading.json", write=True):
    """Ц1 and Ц2 per model for the copies and mdeberta_ctrl; the main copy must give its result of Задача 19."""
    ev.require_freeze()
    copies = [n for n in NAMES if f"{CORPUS}|{n}" in registered("ctrl_seed_run")]
    rows = ev.rows_of(CORPUS)
    cluster = {i: digest(row["context"]) for i, row in enumerate(rows)}
    names = [BASE, *copies]
    data = {"rows": rows, "cluster": cluster, "models": names, "boot": reading.Bootstrap(cluster.values()),
            "spaces": {r["input_index"]: r["combos"] for r in ev.done_of(ev.OUTPUT / "spaces" / f"{CORPUS}.jsonl").values()},
            "runs": {m: ev.compact_runs(ev.RUNS / CORPUS / m / "searches.jsonl") for m in names}}
    task19 = json.loads((ROOT / "outputs/nir3/reading.json").read_text(encoding="utf8"))["corpora"][CORPUS]
    c1, c2, same = {}, {}, True
    for combo in READ:
        r1 = ev.read_c1(data, combo)
        c1[combo] = {"strategy": r1["best_chain_strategy"], "budget": r1["budget"],
                     "per_model": {m: {"searched": p["searched"], "chain_questions": p["chain_questions"],
                                       **p["protocol"]} for m, p in r1["per_model"].items()}}
        same &= as_json(r1["per_model"][BASE]) == task19["c1"][combo]["per_model"][BASE]
        r2 = ev.read_c2(data, combo)
        c2[combo] = {"budget": r2["budget"], "comparisons": {}}
        for name, comparison in r2["comparisons"].items():
            budget = str(r2["budget"])
            c2[combo]["comparisons"][name] = {
                m: {"verdict": p["verdict"], "over_budget_share": p["budgets"][budget]["over_budget_share"],
                    "over_budget": p["budgets"][budget]["over_budget"],
                    "queries_to_first": p["budgets"][budget]["queries_to_first"]}
                for m, p in comparison["per_model"].items()}
            same &= as_json(comparison["per_model"][BASE]) ==                 task19["c2"][combo]["comparisons"][name]["per_model"][BASE]
    if not same:
        raise SystemExit(f"{BASE}: the reading differs from Задача 19")
    models_ = {BASE: {"seed": extension.TRAINING["seed"], "role": "main copy (frozen set, Задача 19)",
                      "sanity_mean_f1": json.loads(_record_path(BASE).read_text(encoding="utf8"))["sanity"]["mean_f1"]}}
    for name, entry in registered("ctrl_seed_model").items():
        models_[name] = {"seed": entry["seed"], "role": "copy (ablation)", "status": entry["status"],
                         "sanity_mean_f1": entry.get("sanity_mean_f1"), "sanity_passed": entry.get("sanity_passed"),
                         "read": name in copies}
    document = {"schema": "nir3_ctrl_seeds_reading", "task": TASK, "corpus": CORPUS,
                "status": "ablation outside the frozen model set: the verdicts of the protocol do not change",
                "models": models_, "main_copy_equals_task19": same, "c1": c1, "c2": c2}
    if not write:
        return document
    text = json.dumps(document, ensure_ascii=False, indent=1) + "\n"
    write_atomic(path, text)
    verdicts = {"c1": {c: {m: p["verdict"] for m, p in v["per_model"].items()} for c, v in c1.items()},
                "c2": {c: {n: {m: p["verdict"] for m, p in v.items()} for n, v in r["comparisons"].items()}
                       for c, r in c2.items()}}
    protocol.add_addenda([{"kind": "ctrl_seeds_reading", "key": TASK, "sha256": digest(text), "copies": copies,
                           "verdicts": verdicts}], TASK)
    return document


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["plan", "train", "sanity", "runs", "read"])
    cli.add_argument("seed", nargs="?", type=int, choices=SEEDS)
    cli.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = cli.parse_args(argv)
    register()
    if args.command in ("train", "sanity", "runs") and args.seed is None:
        cli.error(f"{args.command} needs a seed")
    if args.command == "plan":
        print(json.dumps(plan(), ensure_ascii=False, indent=1))
    elif args.command == "train":
        document = train(args.seed, models.pick_device(args.device))
        print(json.dumps({k: document.get(k) for k in ("status", "seconds", "peak_memory_mib", "divergence")} |
                         {"loss": {k: v for k, v in document["loss"].items() if k != "per_step"}}, ensure_ascii=False))
    elif args.command == "sanity":
        print(json.dumps(sanity(args.seed, models.pick_device(args.device)), ensure_ascii=False))
    elif args.command == "runs":
        manifest = run_copy(args.seed, models.pick_device(args.device))
        print(json.dumps({k: manifest[k] for k in ("questions", "calls_this_run", "seconds_this_run", "states")},
                         ensure_ascii=False))
    else:
        document = read()
        print(json.dumps({"c1": {c: {m: p["verdict"] for m, p in v["per_model"].items()} for c, v in document["c1"].items()},
                          "models": document["models"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
