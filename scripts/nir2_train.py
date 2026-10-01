"""Control model of the NIR-2 extension (PLAN_NIR2.md, block 6, Задача 21; research/nir2_extension_protocol.md §4).

download [--fallback]  — pinned files of the base model once; hashes checked against nir2/extension.py::TRAINING.
features [--fallback]  — the answer alignment and the training windows of data/ctrl_train.jsonl: counts only.
train [--fallback]     — fine-tuning with the frozen settings (GPU): weights -> .cache/qa_model/ctrl/<name>/,
                         model.json -> outputs/nir2/models/<name>/, training manifest
                         -> outputs/nir2/extension/training/<name>.json. Once per model.
sanity [--fallback]    — mean F1 (norm §6.2) on data/ctrl_sanity.jsonl against the threshold (GPU).
membership [--fallback] — research/NIR2.md §9.1 on the control model as a negative control (GPU)
                         -> outputs/nir2/extension/membership_<name>.json.
register [--fallback]  — the trained model into the addenda of the extension manifest (record and weight hashes,
                         GPU time).
coverage               — counts only: how much of each context the adapter windows cover
                         -> outputs/nir2/extension/window_coverage.json (no GPU).
The only training of NIR-2 (PLAN_NIR2.md, rule 8); the settings are frozen in research/nir2_extension_protocol.md
and are not tuned. Training on the GPU is not deterministic: the obtained weight files are pinned by SHA-256, and
byte-for-byte reproducibility of training is not promised. Texts of the data are not printed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir2 import extension, models, oracle
from scripts import nir2_protocol as protocol
from scripts.audit_sberquad import canonical, digest, write_atomic

T = extension.TRAINING
TRAINING_OUTPUT = extension.OUTPUT / "training"
CODE = ["scripts/nir2_train.py", "nir2/models.py", "nir2/extension.py"]
BASE_FILES = {"microsoft/mdeberta-v3-base": ["config.json", "pytorch_model.bin", "spm.model", "tokenizer_config.json",
                                             "README.md"],
              "FacebookAI/xlm-roberta-base": ["config.json", "model.safetensors", "sentencepiece.bpe.model",
                                              "tokenizer.json", "tokenizer_config.json", "README.md"]}
STEPS = ("offset", "nearest_exact", "nearest_case_insensitive", "left_out")
IMPLEMENTATION = {
    "optimizer": "torch.optim.AdamW, betas (0.9, 0.999), eps 1e-8",
    "weight_decay_excluded": "biases and LayerNorm weights (the convention of the Hugging Face Trainer)",
    "loss": "the transformers QA loss (mean of the start and end cross-entropy over the micro-batch), divided by "
            "the number of micro-batches of the optimizer step",
    "warmup_steps": "ceil(warmup_ratio x optimizer steps)", "tf32": False,
    "shuffle": "torch.randperm with torch.Generator seeded by seed + epoch",
    "qa_head_init": "torch.manual_seed(seed) before loading the base model",
    "tokenizer": "fast tokenizer of the base model; question first, truncation only_second, padding max_length"}
NONDETERMINISM = ("training on the GPU is not deterministic (cuDNN/cuBLAS kernels); the obtained weight files are "
                  "pinned by SHA-256, byte-for-byte reproducibility of training is not promised")


def variant(fallback=False):
    """Base model, names and pinned hashes of the main variant or of the single fallback (protocol §4)."""
    source = T["fallback"] if fallback else T
    return {"name": source["name"], "pair": source["pair"], "base_model": source["base_model"],
            "revision": source["revision"], "files": BASE_FILES[source["base_model"]],
            "pinned_sha256": {} if fallback else T["weights_sha256"]}


def base_dir(spec):
    return models.CACHE / f"{spec['base_model'].replace('/', '__')}@{spec['revision'][:12]}"


def training_manifest_path(name):
    return TRAINING_OUTPUT / f"{name}.json"


def relative(path):
    return Path(path).relative_to(ROOT).as_posix()


def download_base(spec):
    """Pinned files of the base model; a hash pinned in the protocol must match."""
    from huggingface_hub import hf_hub_download
    directory = base_dir(spec)
    for file in spec["files"]:
        if not (directory / file).exists():
            hf_hub_download(spec["base_model"], file, revision=spec["revision"], local_dir=directory)
    hashes = {f: digest((directory / f).read_bytes()) for f in spec["files"]}
    wrong = sorted(f for f, value in spec["pinned_sha256"].items() if hashes.get(f) != value)
    if wrong:
        raise SystemExit(f"{spec['base_model']}: files differ from the pinned hashes: {wrong}")
    return hashes


def fold(text):
    """Lower case character by character, keeping the length (a character with a longer lower case is kept)."""
    return "".join(c.lower() if len(c.lower()) == 1 else c for c in text)


def nearest(haystack, needle, start):
    """Position of the occurrence of needle nearest to start (the earlier one on a tie) or None."""
    found, i = [], haystack.find(needle)
    while i != -1:
        found.append(i)
        i = haystack.find(needle, i + 1)
    return min(found, key=lambda i: (abs(i - start), i)) if found else None


def align(row):
    """(start, end, step) of the training answer by the protocol rule (§3): the first answer at its offset, else
    its nearest exact occurrence, else its nearest case-insensitive occurrence (labels on the context characters);
    (None, None, "left_out") otherwise."""
    text, start, context = row["answers"]["text"][0], row["answers"]["answer_start"][0], row["context"]
    if text:
        if context[start:start + len(text)] == text:
            return start, start + len(text), "offset"
        for step, (haystack, needle) in (("nearest_exact", (context, text)),
                                         ("nearest_case_insensitive", (fold(context), fold(text)))):
            i = nearest(haystack, needle, start)
            if i is not None:
                return i, i + len(needle), step
    return None, None, "left_out"


def labels(sequence_ids, offsets, start, end):
    """(start token, end token) of the characters [start, end) in one window, or (0, 0) (the CLS position) when
    the window does not hold the whole answer (the Hugging Face run_qa rule)."""
    first = sequence_ids.index(1)
    last = len(sequence_ids) - 1 - sequence_ids[::-1].index(1)
    if not (offsets[first][0] <= start and offsets[last][1] >= end):
        return 0, 0
    i = first
    while i <= last and offsets[i][0] <= start:
        i += 1
    j = last
    while j >= first and offsets[j][1] >= end:
        j -= 1
    return i - 1, j + 1


def windows(rows, tokenizer):
    """Training windows of the aligned questions ({field: lists}) and the accounting (counts only)."""
    kept, steps = [], Counter()
    for row in rows:
        start, end, step = align(row)
        steps[step] += 1
        if start is not None:
            kept.append((row, start, end))
    encoded = tokenizer([r["question"] for r, _, _ in kept], [r["context"] for r, _, _ in kept],
                        truncation="only_second", max_length=T["max_length"], stride=T["stride"],
                        return_overflowing_tokens=True, return_offsets_mapping=True, padding="max_length")
    names = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in encoded]
    owners = encoded["overflow_to_sample_mapping"]
    starts, ends, answered = [], [], set()
    for window, owner in enumerate(owners):
        _, start, end = kept[owner]
        s, e = labels(encoded.sequence_ids(window), encoded["offset_mapping"][window], start, end)
        starts.append(s)
        ends.append(e)
        if s:
            answered.add(owner)
    features = {k: encoded[k] for k in names}
    features.update(start_positions=starts, end_positions=ends)
    accounting = {"questions": len(rows), "alignment": {k: steps[k] for k in STEPS}, "trained_questions": len(kept),
                  "windows": len(owners), "windows_with_answer": sum(1 for s in starts if s),
                  "questions_without_an_answer_window": len(kept) - len(answered),
                  "contexts": len({r["context"] for r, _, _ in kept})}
    return features, accounting


def divergence(losses):
    """None, or why the training diverged (protocol §4)."""
    if any(not math.isfinite(x) for x in losses):
        return "non-finite loss"
    k = max(1, len(losses) // 10)
    first, last = sum(losses[:k]) / k, sum(losses[-k:]) / k
    if last >= first:
        return f"mean loss of the last 10% of steps {last:.4f} not lower than of the first 10% {first:.4f}"
    return None


def schedule(windows_count):
    micro_batches = math.ceil(windows_count / T["micro_batch"])
    steps_per_epoch = math.ceil(micro_batches / T["gradient_accumulation"])
    total = steps_per_epoch * T["epochs"]
    return {"micro_batches_per_epoch": micro_batches, "steps_per_epoch": steps_per_epoch, "optimizer_steps": total,
            "warmup_steps": math.ceil(total * T["warmup_ratio"])}


def file_hashes(directory):
    return {p.name: {"sha256": digest(p.read_bytes()), "bytes": p.stat().st_size}
            for p in sorted(Path(directory).iterdir()) if p.is_file()}


def data_hashes():
    return {path: digest((ROOT / path).read_bytes()) for path in models.CTRL_DATA.values()}


def now():
    return datetime.now(timezone.utc).isoformat()


def train(fallback=False, device="cuda"):
    import random
    import numpy as np
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup
    spec = variant(fallback)
    name = spec["name"]
    if name not in models.TRAINED:
        raise SystemExit(f"{name}: add its entry to nir2/models.py::TRAINED first")
    target, manifest_path = models.model_dir(name), training_manifest_path(name)
    if models.record_path(name).exists() or target.exists() or manifest_path.exists():
        raise SystemExit(f"{name} is trained once; its weights, model.json or training manifest exist")
    base_hashes = download_base(spec)
    device = models.pick_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(T["seed"])
    np.random.seed(T["seed"])
    torch.manual_seed(T["seed"])
    tokenizer = AutoTokenizer.from_pretrained(base_dir(spec))
    if not tokenizer.is_fast:
        raise SystemExit("a fast tokenizer is required for character offsets")
    features, accounting = windows(extension.file_rows(extension.FILES["ctrl_train"]), tokenizer)
    tensors = {k: torch.tensor(v, dtype=torch.long) for k, v in features.items()}
    count = len(features["input_ids"])
    plan = schedule(count)
    print(json.dumps({"windows": accounting, "schedule": plan}, ensure_ascii=False), flush=True)
    torch.manual_seed(T["seed"])
    model = AutoModelForQuestionAnswering.from_pretrained(base_dir(spec), dtype=torch.float32)
    if T["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()
    model.to(device).train()
    norms = {id(p) for m in model.modules() if isinstance(m, torch.nn.LayerNorm) for p in m.parameters(recurse=False)}
    decay = [p for n, p in model.named_parameters() if not (n.endswith("bias") or id(p) in norms)]
    other = [p for n, p in model.named_parameters() if n.endswith("bias") or id(p) in norms]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": T["weight_decay"]},
                                   {"params": other, "weight_decay": 0.0}],
                                  lr=T["learning_rate"], betas=(0.9, 0.999), eps=1e-8)
    scheduler = get_linear_schedule_with_warmup(optimizer, plan["warmup_steps"], plan["optimizer_steps"])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    document = {"schema": "nir2_training", "task": "Задача 21", "name": name, "pair": spec["pair"],
                "base": {"hf_id": spec["base_model"], "revision": spec["revision"], "files_sha256": base_hashes},
                "data_sha256": data_hashes(), "settings": T, "implementation": IMPLEMENTATION, "schedule": plan,
                "windows": accounting, "code_sha256": {p: digest((ROOT / p).read_bytes()) for p in CODE},
                "packages": models.packages(), "device": models.device_info(device), "nondeterminism": NONDETERMINISM,
                "started_at_utc": now()}
    losses, began = [], time.time()
    for epoch in range(T["epochs"]):
        order = torch.randperm(count, generator=torch.Generator().manual_seed(T["seed"] + epoch))
        batches = [order[i:i + T["micro_batch"]] for i in range(0, count, T["micro_batch"])]
        for begin in range(0, len(batches), T["gradient_accumulation"]):
            group = batches[begin:begin + T["gradient_accumulation"]]
            step_loss = 0.0
            for index in group:
                loss = model(**{k: v[index].to(device) for k, v in tensors.items()}).loss
                (loss / len(group)).backward()
                step_loss += loss.item() / len(group)
            losses.append(round(step_loss, 6))
            if not math.isfinite(step_loss):
                break
            torch.nn.utils.clip_grad_norm_(model.parameters(), T["max_grad_norm"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if len(losses) % 100 == 0:
                elapsed = time.time() - began
                print(json.dumps({"epoch": epoch + 1, "step": len(losses), "of": plan["optimizer_steps"],
                                  "loss_last_100": round(sum(losses[-100:]) / 100, 4), "minutes": round(elapsed / 60, 1),
                                  "eta_minutes": round(elapsed / len(losses) * (plan["optimizer_steps"] - len(losses))
                                                       / 60, 1)}), flush=True)
        if losses and not math.isfinite(losses[-1]):
            break
    if device == "cuda":
        torch.cuda.synchronize()
    k = max(1, len(losses) // 10)
    document.update(finished_at_utc=now(), seconds=round(time.time() - began, 1),
                    peak_memory_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20) if device == "cuda" else None,
                    loss={"optimizer_steps_done": len(losses), "first_10pct_mean": round(sum(losses[:k]) / k, 4),
                          "last_10pct_mean": round(sum(losses[-k:]) / k, 4), "last_step": losses[-1],
                          "per_step": losses},
                    divergence=divergence(losses), sanity=None)
    TRAINING_OUTPUT.mkdir(parents=True, exist_ok=True)
    if document["divergence"]:
        document["status"] = "diverged"
        write_atomic(manifest_path, json.dumps(document, ensure_ascii=False) + "\n")
        raise SystemExit(f"{name}: training diverged: {document['divergence']}")
    temporary = target.with_name(target.name + ".partial")
    if temporary.exists():
        shutil.rmtree(temporary)
    model.save_pretrained(temporary)
    tokenizer.save_pretrained(temporary)
    temporary.rename(target)
    files = file_hashes(target)
    document.update(status="trained", weights={"directory": relative(target), "files": files})
    write_atomic(manifest_path, json.dumps(document, ensure_ascii=False) + "\n")
    write_record(name, files, sum(p.numel() for p in model.parameters()))
    return document


def write_record(name, files, parameters):
    """model.json of a model trained here, once; its file hashes pin the weights (models.verify_files)."""
    path = models.record_path(name)
    if path.exists():
        raise SystemExit(f"{path} exists")
    manifest = training_manifest_path(name)
    document = {"schema": "nir2_model", "name": name, **models.TRAINED[name],
                "revision": "sha256:" + files["model.safetensors"]["sha256"], "files": files,
                "diagnostic_only": False, "parameters": parameters, "settings": models.SETTINGS,
                "settings_sha256": models.settings_sha256(), "url": None, "packages": models.packages(),
                "training_data_sha256": data_hashes(), "training_manifest": relative(manifest), "sanity": None}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return document


def predict(name, pairs, device="cuda"):
    reader = models.Reader(name, device)
    answers = []
    for start in range(0, len(pairs), 16):
        answers += reader.predict(pairs[start:start + 16])
    return answers


def sanity(fallback=False, device="cuda"):
    """Mean F1 (norm §6.2, nir2/oracle.py) on ctrl_sanity against the threshold; written to the training manifest
    and to model.json."""
    name = variant(fallback)["name"]
    manifest_path, record_path = training_manifest_path(name), models.record_path(name)
    document = json.loads(manifest_path.read_text(encoding="utf8"))
    if document.get("sanity") is not None:
        raise SystemExit(f"{name}: the threshold was checked once")
    rows = extension.file_rows(extension.FILES["ctrl_sanity"])
    began = time.time()
    answers = predict(name, [(r["context"], r["question"]) for r in rows], device)
    seconds = round(time.time() - began, 1)
    scores = [oracle.score(a["text"], r["answers"]["text"]) for a, r in zip(answers, rows)]
    predictions = TRAINING_OUTPUT / f"{name}_sanity_predictions.jsonl"
    write_atomic(predictions, "".join(canonical({"id": str(r["id"]), "context_sha256": digest(r["context"]),
                                                  "text": a["text"], "start": a["start"]}) + "\n"
                                       for r, a in zip(rows, answers)))
    mean_f1 = sum(f1 for _, f1 in scores) / len(scores)
    result = {"file": extension.FILES["ctrl_sanity"], "file_sha256": digest((ROOT / extension.FILES["ctrl_sanity"])
                                                                           .read_bytes()),
              "questions": len(rows), "contexts": len({r["context"] for r in rows}),
              "metric": T["sanity_metric"], "mean_f1": round(mean_f1, 4),
              "mean_em": round(sum(em for em, _ in scores) / len(scores), 4),
              "correct_share": round(sum(oracle.correct(em, f1) for em, f1 in scores) / len(scores), 4),
              "threshold_f1": T["sanity_threshold_f1"], "passed": mean_f1 >= T["sanity_threshold_f1"],
              "predictions": relative(predictions), "predictions_sha256": digest(predictions.read_bytes()),
              "device": device, "seconds": seconds, "checked_at_utc": now()}
    document["sanity"] = result
    write_atomic(manifest_path, json.dumps(document, ensure_ascii=False) + "\n")
    record = json.loads(record_path.read_text(encoding="utf8"))
    record["sanity"] = result
    write_atomic(record_path, json.dumps(record, ensure_ascii=False, indent=1) + "\n")
    return result


def membership_path(name):
    return extension.OUTPUT / f"membership_{name}.json"


def membership(fallback=False, device="cuda"):
    """research/NIR2.md §9.1 on the control model (negative control, PLAN_NIR2.md Задача 21).

    The rows, the controls, the resamples and the rule are those of outputs/nir2/models/membership.json; the
    predictions of the three controls are taken from its saved predictions (recomputed scores must equal the
    recorded ones), only the control model is run. Expected by the protocol: it read as not trained on validation
    — "train questions memorised, validation not seen" (Δ − Δ₀ ≥ +5 and the lower bound > 0)."""
    import numpy as np
    from nir2 import data
    from scripts import main_experiment as nir1
    from scripts import nir2_models
    from scripts.qa_pilot import score
    name = variant(fallback)["name"]
    recorded = json.loads(nir2_models.MEMBERSHIP.read_text(encoding="utf8"))
    dev = extension.file_rows(data.FILES["dev"])
    contexts = sorted({r["context"] for r in dev})
    chosen = set(contexts)
    train = data.load({"train": data.sources()["train"]})["train"]
    rows = [("A", r) for r in dev] + [("B", r) for r in train if r["context"] in chosen]
    ids = {s: digest("\n".join(str(r["id"]) for x, r in rows if x == s)) for s in "AB"}
    if ids != recorded["question_ids_sha256"]:
        raise SystemExit("the rows differ from outputs/nir2/models/membership.json")
    saved = {}
    for line in nir2_models.MEMBERSHIP_PREDICTIONS.read_text(encoding="utf8").splitlines():
        p = json.loads(line)
        if p["model"] in nir2_models.CONTROLS:
            saved[(p["model"], p["part"], p["id"], p["context_sha256"])] = p["text"]
    texts = {m: [saved[(m, part, str(r["id"]), digest(r["context"]))] for part, r in rows]
             for m in nir2_models.CONTROLS}
    began = time.time()
    answers = predict(name, [(r["context"], r["question"]) for _, r in rows], device)
    seconds = round(time.time() - began, 1)
    texts[name] = [a["text"] for a in answers]
    position = {c: i for i, c in enumerate(contexts)}
    weights = nir1.resamples([digest(c) for c in contexts])
    trained = {(r["context"], r["question"]) for r in extension.file_rows(extension.FILES["ctrl_train"])
               if align(r)[0] is not None}

    def measure(model):
        vectors = {k: np.zeros(len(contexts)) for k in ("fA", "nA", "fB", "nB", "eA", "eB", "fI", "nI", "fO", "nO")}
        for (part, row), text in zip(rows, texts[model]):
            em, f1, _ = score(text, row["answers"]["text"])
            i = position[row["context"]]
            vectors["f" + part][i] += 100 * f1
            vectors["e" + part][i] += 100 * em
            vectors["n" + part][i] += 1
            if part == "B":
                side = "I" if (row["context"], row["question"]) in trained else "O"
                vectors["f" + side][i] += 100 * f1
                vectors["n" + side][i] += 1
        point = lambda k, n: round(float(vectors[k].sum() / vectors[n].sum()), 2)
        entry = {"f1_A_validation": point("fA", "nA"), "f1_B_train": point("fB", "nB"),
                 "em_A_validation": point("eA", "nA"), "em_B_train": point("eB", "nB")}
        entry["delta"] = round(entry["f1_B_train"] - entry["f1_A_validation"], 2)
        split = {"B_trained": {"questions": int(vectors["nI"].sum()), "f1": point("fI", "nI")},
                 "B_not_trained": {"questions": int(vectors["nO"].sum()), "f1": point("fO", "nO")}}
        draws = (weights @ vectors["fB"]) / (weights @ vectors["nB"]) - (weights @ vectors["fA"]) / (weights @ vectors["nA"])
        return entry, split, draws

    result = {"rule": "research/NIR2.md §9.1", "role": "negative control (PLAN_NIR2.md, Задача 21)", "model": name,
              "expected": "train questions memorised, validation not seen (delta - delta0 >= +5 and the lower bound "
                          "> 0): the model trained on train questions of the dev contexts and saw no validation "
                          "question",
              "margin_f1_points": nir2_models.MEMBERSHIP_MARGIN, "contexts": len(contexts),
              "questions": {s: sum(1 for x, _ in rows if x == s) for s in "AB"}, "question_ids_sha256": ids,
              "metric": recorded["metric"], "controls": {}}
    draws = {}
    for model in nir2_models.CONTROLS:
        entry, _, draws[model] = measure(model)
        old = recorded["models"][model]
        if any(entry[k] != old[k] for k in ("f1_A_validation", "f1_B_train", "em_A_validation", "em_B_train")):
            raise SystemExit(f"{model}: recomputed scores differ from outputs/nir2/models/membership.json")
        result["controls"][model] = entry
    entry, split, draws[name] = measure(name)
    point0 = float(np.mean([result["controls"][c]["delta"] for c in nir2_models.CONTROLS]))
    if round(point0, 2) != recorded["delta0_controls"]:
        raise SystemExit("delta0 differs from outputs/nir2/models/membership.json")
    low, high = np.percentile(draws[name] - np.mean([draws[c] for c in nir2_models.CONTROLS], axis=0), [2.5, 97.5])
    entry["delta_minus_delta0"] = {"value": round(entry["delta"] - point0, 2),
                                   "ci95": [round(float(low), 2), round(float(high), 2)]}
    entry["reading"] = ("train questions memorised, validation not seen"
                        if entry["delta_minus_delta0"]["value"] >= nir2_models.MEMBERSHIP_MARGIN and low > 0
                        else "possible training on validation")
    result.update(delta0_controls=round(point0, 2), result=entry, as_expected=entry["reading"].startswith("train"),
                  descriptive_B_split={**split, "note": "B questions of the dev contexts that the model trained on "
                                                        "(in ctrl_train and aligned) and the rest (sanity contexts or "
                                                        "left out by the alignment); descriptive"})
    predictions = extension.OUTPUT / f"membership_{name}_predictions.jsonl"
    write_atomic(predictions, "".join(canonical({"model": name, "id": str(row["id"]), "part": part,
                                                  "context_sha256": digest(row["context"]), "text": a["text"],
                                                  "start": a["start"]}) + "\n" for (part, row), a in zip(rows, answers)))
    result.update(predictions=relative(predictions), predictions_sha256=digest(predictions.read_bytes()),
                  device=device, seconds=seconds, checked_at_utc=now())
    write_atomic(membership_path(name), json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    return result


COVERAGE = extension.OUTPUT / "window_coverage.json"
COVERAGE_CORPORA = {"sberquad_val_eval": "data/sberquad_val_eval.jsonl", "xquad_ru": "data/xquad_ru.jsonl",
                    "ctrl_train": extension.FILES["ctrl_train"], "ctrl_sanity": extension.FILES["ctrl_sanity"]}


def coverage(corpora=None, path=COVERAGE, names=None):
    """Counts only: how much of each context the windows of the adapter cover. The installed tokenizers return a
    single overflow window, so a context longer than about max_length tokens is cut (found in Задача 21).
    corpora = {name: file}; names = the models whose tokenizers are measured (by default the five models and the
    control model)."""
    from importlib.metadata import version
    from transformers import AutoTokenizer
    corpora = corpora or COVERAGE_CORPORA
    tokenizers = {name: models.model_dir(name) for name in models.MODELS}
    tokenizers[T["name"]] = base_dir(variant())
    if names is not None:
        tokenizers = {name: tokenizers[name] for name in names}
    result = {"tokenizers_version": version("tokenizers"), "transformers_version": version("transformers"),
              "settings": {k: models.SETTINGS[k] for k in ("max_length", "stride")},
              "measure": "a question counts as cut if its context ends after the last context character of its "
                         "windows; its answer is beyond the windows if every gold answer ends there",
              "corpora": {c: digest((ROOT / p).read_bytes()) for c, p in corpora.items()}, "counts": {}}
    for name, directory in tokenizers.items():
        tokenizer = AutoTokenizer.from_pretrained(directory)
        for corpus, source in corpora.items():
            rows = extension.file_rows(source)
            encoded = tokenizer([r["question"] for r in rows], [r["context"] for r in rows], truncation="only_second",
                                max_length=models.SETTINGS["max_length"], stride=models.SETTINGS["stride"],
                                return_overflowing_tokens=True, return_offsets_mapping=True)
            covered, windows_per = {}, Counter()
            for window, owner in enumerate(encoded["overflow_to_sample_mapping"]):
                ends = [o[1] for o, s in zip(encoded["offset_mapping"][window], encoded.sequence_ids(window)) if s == 1]
                covered[owner] = max(covered.get(owner, 0), max(ends))
                windows_per[owner] += 1
            beyond = sum(all(start + len(text) > covered[i] for text, start in
                             zip(r["answers"]["text"], r["answers"]["answer_start"])) for i, r in enumerate(rows))
            result["counts"][f"{name}/{corpus}"] = {
                "questions": len(rows), "questions_with_cut_context": sum(covered[i] < len(r["context"].rstrip())
                                                                          for i, r in enumerate(rows)),
                "answers_beyond_the_windows": beyond, "max_windows_per_question": max(windows_per.values())}
    write_atomic(path, json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    return result


def register(fallback=False):
    """The trained model into the addenda of the extension manifest: model.json, weight files, training manifest
    and the GPU time of Задача 21."""
    name = variant(fallback)["name"]
    record_path, manifest_path = models.record_path(name), training_manifest_path(name)
    record = json.loads(record_path.read_text(encoding="utf8"))
    if record.get("sanity") is None:
        raise SystemExit(f"{name}: run sanity first")
    problems = models.verify_files(name)
    if problems:
        raise SystemExit(f"{name}: weight files changed: {problems}")
    training = json.loads(manifest_path.read_text(encoding="utf8"))
    check = membership_path(name)
    gpu = {"training": training["seconds"], "sanity": record["sanity"]["seconds"]}
    if check.exists():
        gpu["membership"] = json.loads(check.read_text(encoding="utf8"))["seconds"]
    entry = {"kind": "trained_model", "key": name, "record": relative(record_path),
             "record_sha256": digest(record_path.read_bytes()),
             "files_sha256": {f: v["sha256"] for f, v in record["files"].items()},
             "training_manifest": relative(manifest_path), "training_manifest_sha256": digest(manifest_path.read_bytes()),
             "sanity_mean_f1": record["sanity"]["mean_f1"], "sanity_passed": record["sanity"]["passed"],
             "membership": relative(check) if check.exists() else None,
             "membership_sha256": digest(check.read_bytes()) if check.exists() else None,
             "device": training["device"], "gpu_seconds": gpu}
    return protocol.add_addenda(protocol.EXT_MANIFEST, [entry], "Задача 21")


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["download", "features", "train", "sanity", "membership", "register",
                                        "coverage"])
    cli.add_argument("--fallback", action="store_true", help="the single fallback variant (protocol §4)")
    cli.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = cli.parse_args()
    spec = variant(args.fallback)
    if args.command == "download":
        print(json.dumps(download_base(spec), ensure_ascii=False, indent=1))
    elif args.command == "features":
        from transformers import AutoTokenizer
        download_base(spec)
        _, accounting = windows(extension.file_rows(extension.FILES["ctrl_train"]),
                                AutoTokenizer.from_pretrained(base_dir(spec)))
        print(json.dumps({**accounting, "schedule": schedule(accounting["windows"])}, ensure_ascii=False))
    elif args.command == "train":
        document = train(args.fallback, args.device)
        print(json.dumps({k: document[k] for k in ("status", "seconds", "peak_memory_mib")} |
                         {"loss": {k: v for k, v in document["loss"].items() if k != "per_step"}}, ensure_ascii=False))
    elif args.command == "sanity":
        print(json.dumps(sanity(args.fallback, args.device), ensure_ascii=False))
    elif args.command == "membership":
        result = membership(args.fallback, args.device)
        print(json.dumps({k: result[k] for k in ("result", "delta0_controls", "as_expected", "descriptive_B_split",
                                                 "seconds")}, ensure_ascii=False))
    elif args.command == "coverage":
        print(json.dumps(coverage()["counts"], ensure_ascii=False))
    else:
        print(json.dumps(register(args.fallback), ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
