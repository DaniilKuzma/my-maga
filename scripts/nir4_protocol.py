"""Protocol of the check of the complex (PLAN_NIR4.md, Задача 22; research/nir4_protocol.md).

choice   — once: the candidates for the new model with the facts of Hugging Face at the moment of the choice
           (revision, license and data tags, files, downloads) and, for every candidate, the admission conditions it
           fails (research/nir4_protocol.md §3); the chosen model — the most downloaded admissible one
           -> outputs/nir4/eval/model_choice.json.
model    — the new model: --download (pinned files once, record outputs/nir4/models/<name>/model.json); the check:
           the files against the record and against the hashes of Hugging Face (LFS SHA-256, git blob SHA-1), the
           adapter of NIR-3 on the GPU on a synthetic text, the time and the peak video memory on 100 questions of the
           dev part (the rule of scripts/nir2_models.py timing), EM, F1 and the share of correct answers on the whole
           dev part (descriptive) -> outputs/nir4/eval/model_check.json.
baseline — the numbers of NIR-3 at the settings of the protocol (S1, budget 16, R1, P-strict and P-base, the two
           corpora): distinct minimal states and, by the labels and weights of the review of NIR-3, the shares of false
           alarms and false alarms per 100 source questions; counts only, no texts -> outputs/nir4/eval/baseline.json.
settings — the settings files of the four runs through the interface and of their command-line twins
           -> outputs/nir4/eval/settings/<name>.json, index.json.
forecast — the forecast of the machine time of the runs from the stored stages of the equivalence run (Задача 6),
           the parse frame of Задача 13 and the timing of the new model -> outputs/nir4/eval/forecast.json.
freeze   — once, before any run of the protocol: hashes of the protocol, code (with the interface), the new model, data,
           basis, settings and environment -> research/nir4_manifest.json (frozen part sealed by frozen_sha256;
           addenda for later records).
verify [--weights] — differences between the frozen part and the project; prints "intact" when there are none. The
           manifests of NIR-2, of its extension and of NIR-3 may have grown only by code revisions of shared code also
           registered here (earlier_manifest_problems; added after the freeze by code_revision, PLAN_REVIEW_FIXES.md);
           the definitions (research/method.md, research/NIR2.md) as in the last addenda entry "definitions" (Задача 14).
revise --path P --task T --reason R — record a code revision of P (a changed or a new code file) in the addenda:
           after the freeze the code changes only as a documented revision (kind "code_revision").
Задача 23 (added after the freeze by code_revision):
preflight   — before the first run: the forecast against the budget and the decision on the reduction (by the forecast
              only, §5), the state of the card and of the disk -> addenda kind "forecast"; the twins of §4 on the
              demonstration corpus in another run directory of the same root and under another root -> addenda kind
              "protocol_deviation" (the twin runs the settings file of its run under its own root).
register R  — a run through the interface, complete to `report`: its settings against the frozen ones, the job of the
              queue (attempts, the snapshots of the card), every stage (status, seconds, counts, records), the model
              calls, `scripts/nir4.py verify`, the openings of texts -> addenda kind "run".
twin R      — the copy of the prediction cache of the new model into the root of the twin of R (the cache is not a
              result; the twin must not ask the model again).
equivalence — П4 (§8): the records of the stages generate … packet of every run and its twin, the model calls of the
              twins, the machine time of the task -> outputs/nir4/eval/equivalence.json; addenda kinds "equivalence"
              and "machine_time".
Задача 24 (added by code_revision):
read        — after the labels of the four packets and the opening of their keys: П1–П3 and the descriptive reading of
              §8 (the detector flags of the P-strict chains are computed here, after the keys) -> outputs/nir4/eval/
              reading.json; addenda kind "reading".
Only counts are printed; the texts of the evaluation corpora are not read.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir4 import pipeline, registry, settings as settings_module
from scripts import nir2_protocol as nir2, nir3_protocol as nir3
from scripts.audit_sberquad import canonical, digest, write_atomic

TASK = "Задача 22"
MANIFEST = ROOT / "research/nir4_manifest.json"
PROTOCOL = ROOT / "research/nir4_protocol.md"
EVAL = ROOT / "outputs/nir4/eval"
CHOICE = EVAL / "model_choice.json"
CHECK = EVAL / "model_check.json"
BASELINE = EVAL / "baseline.json"
FORECAST = EVAL / "forecast.json"
SETTINGS_DIR = EVAL / "settings"
MODEL = "xlmr_base_squad2"
FALLBACK = "mdeberta_ctrl_20261002"  # the substitute named by the plan if no candidate passed (not needed)
CORPORA = ("sberquad_val_eval", "xquad_ru")
SHORT = {"sberquad_val_eval": "sberquad", "xquad_ru": "xquad"}
PROFILES = ("P-strict", "P-base")  # the default profile of the complex and the profile it is compared with
LABELS_LIMIT = 300  # new labels of the whole protocol
PER_RUN = LABELS_LIMIT // (len(CORPORA) * len(PROFILES))  # review.new_labels_limit of every run: 75
NIR3_REVIEW = ROOT / "outputs/nir3/eval/review"
NIR3_RUNS = ROOT / "outputs/nir3/eval/runs"
EQUIVALENCE_RUN = ROOT / "outputs/nir4/equivalence/run"
EVAL_FRAME = ROOT / "outputs/nir4/detectors/eval.json"
FALSE_ALARM = ("defective_move", "source_defect")
SYNTHETIC = ("Александр Пушкин родился 6 июня 1799 года в Москве. В 1811 году он поступил в Царскосельский "
             "лицей, который окончил в 1817 году.")  # the synthetic text of tests/test_nir3_adapter.py
SYNTHETIC_QUESTIONS = [("В каком году родился Пушкин?", "1799"), ("Куда поступил Пушкин в 1811 году?", "лице")]


def runs():
    """{name: (corpus, profile)} of the runs through the interface, in the order of the runs and of the review."""
    return {f"eval-{SHORT[c]}-{p.lower().replace('-', '')}": (c, p) for c in CORPORA for p in PROFILES}


def twin(name):
    """The command-line twin of a run through the interface (the equivalence of the protocol, §7)."""
    return "cli-" + name[len("eval-"):]


RUNS = runs()
PROTOCOL_SETTINGS = {
    "model": MODEL, "fallback": FALLBACK, "fallback_used": False,
    "corpora": {c: {"file": registry.CORPORA[c]["file"], "questions": registry.CORPORA[c]["questions"],
                    "contexts": registry.CORPORA[c]["contexts"]} for c in CORPORA},
    "profiles": {"default": "P-strict", "compared": "P-base"},
    "runs": {name: {"corpus": c, "profile": p, "output": f"outputs/nir4/eval/runs/{name}", "twin": twin(name),
                    "twin_output": f"outputs/nir4/eval/cli/{twin(name)}"} for name, (c, p) in RUNS.items()},
    "defaults": "research/NIR3.md §30.7, nir4/settings.py::DEFAULTS: R1, S1 (N_try 32, seed 0), budget 16, D = 4, "
                "cap 1000, K_int 4, generator S2, reader nir3, the whole corpus",
    "deviations": ["profile P-base in the compared runs", f"review.new_labels_limit = {PER_RUN}",
                   "output under outputs/nir4/eval/"],
    "review": {"new_labels_limit_per_run": PER_RUN, "new_labels_limit": LABELS_LIMIT, "cap_per_group": 100,
               "order_seed": "nir4-review", "rubric": "research/nir3_protocol.md §9, research/NIR3.md §29",
               "reviewer": "assistant", "independent": False, "order": list(RUNS),
               "texts_opened_before_labels": "none (reveals.jsonl of the runs)"},
    "reading": {
        "main": "share of false alarms among the violations of minimal chains, P-strict - P-base, lower bound, the "
                "two corpora together",
        "observation": "a distinct minimal state of a run, the label of its packet, weight 1 / inclusion probability",
        "bootstrap": {"unit": "context_cluster", "resamples": 10000, "seed": 20260924, "percentiles": [2.5, 97.5]},
        "low_data": 20, "few_events": 5,
        "per_100_questions": sum(registry.CORPORA[c]["questions"] for c in CORPORA),
        "nir3_per_100": {"P-strict": [0.298, 0.312], "P-base": [0.629, 0.643],
                         "source": "outputs/nir3/eval/review/summary.json (research/NIR3.md §29.1)"},
        "detector_filter": ["predicate_attachment", "group_integrity", "coordination"],
        "equivalence_stages": ["generate", "test", "search", "minimize", "packet"]},
    "machine_time_hours": 6, "stop_factor": 2,
    "reduction": ["D = 3 in every run", "sample.fraction 1/2, then 1/4, of the contexts of sberquad_val_eval (seed "
                  "nir4-sample); xquad_ru whole"],
    "min_free_disk_gb": 20, "min_free_vram_mib": pipeline.MIN_FREE_VRAM_MIB,
}


def now():
    return datetime.now(timezone.utc).isoformat()


def relative(path):
    return Path(path).relative_to(ROOT).as_posix()


def dump(value):
    return json.dumps(value, ensure_ascii=False, indent=1) + "\n"


def before_freeze(what):
    """The basis of the protocol does not change once it is frozen."""
    if MANIFEST.exists():
        raise SystemExit(f"{relative(MANIFEST)} is frozen: {what} would change the basis of the protocol")


def write_once(path, document):
    if Path(path).exists():
        raise SystemExit(f"{relative(path)} exists; it is written once")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write_atomic(Path(path), dump(document))
    return document


# ---- the choice of the new model -------------------------------------------------------------------------------

# Conditions of admission (research/nir4_protocol.md §3: the rules of NIR-2 §9 and of PLAN_NIR4.md, Задача 22).
CONDITIONS = {
    "used": "a model (or a diagnostic model) of NIR-2 or NIR-3",
    "not_russian": "the base model was not pretrained on Russian text (one language: English or Korean)",
    "derived": "fine-tuned or distilled from a model of NIR-2 or NIR-3",
    "sberquad_or_xquad": "fine-tuned on SberQuAD or XQuAD (by the card, its metadata or its base model)",
    "no_data": "the card does not name the fine-tuning data",
    "no_license": "no license in the metadata of the card (the license tag of Hugging Face)",
    "not_safetensors": "weights only in a pickle format (pytorch_model.bin, tf_model.h5): loading would unpickle",
    "custom_code": "needs code of the repository (trust_remote_code)",
}
MECHANICAL = ("no_license", "not_safetensors")  # from the facts of Hugging Face, not from reading the card
# Every candidate read on 07.10.2026: the multilingual and Russian extractive QA models of the searches of §3 and the
# one-language models with more downloads than the chosen one. The judged conditions (the other ones) are read from
# the cards at their revisions; `choice` adds the mechanical ones from the facts of Hugging Face it fetches (license
# tag of the card metadata, a .safetensors file). The 12 GB of video memory hold for all candidates (≤ 575 M).
CANDIDATES = [
    ("timpal0l/mdeberta-v3-base-squad2", ["used"], "mdeberta_squad2 of NIR-2"),
    ("deepset/xlm-roberta-large-squad2", ["used"], "xlmr_large_squad2 of NIR-2"),
    ("salti/bert-base-multilingual-cased-finetuned-squad", ["used"], "mbert_squad1 of NIR-2"),
    ("mrm8488/bert-multi-cased-finedtuned-xquad-tydiqa-goldp", ["used", "sberquad_or_xquad"],
     "mbert_tydiqa of NIR-2; base fine-tuned on XQuAD"),
    ("AlexKay/xlm-roberta-large-qa-multilingual-finedtuned-ru", ["used", "sberquad_or_xquad"],
     "xlmr_large_sberquad of NIR-2; SberQuAD"),
    ("MilyaShams/rubert-russian-qa-sberquad", ["used", "sberquad_or_xquad"], "diagnostic model of NIR-2; SberQuAD"),
    ("Den4ikAI/rubert_large_squad_2", ["used", "no_data"], "positive control of NIR-2 §9.1"),
    ("ahotrod/electra_large_discriminator_squad2_512", ["not_russian"], "English ELECTRA"),
    ("deepset/roberta-base-squad2", ["not_russian"], "English RoBERTa"),
    ("deepset/bert-large-uncased-whole-word-masking-squad2", ["not_russian"], "English BERT"),
    ("distilbert/distilbert-base-cased-distilled-squad", ["not_russian"], "English DistilBERT"),
    ("deepset/tinyroberta-squad2", ["not_russian"], "English RoBERTa"),
    ("monologg/koelectra-small-v2-distilled-korquad-384", ["not_russian"], "Korean ELECTRA"),
    ("monologg/koelectra-base-v3-finetuned-korquad", ["not_russian"], "Korean ELECTRA"),
    ("deepset/bert-base-cased-squad2", ["not_russian"], "English BERT"),
    ("tau/splinter-base", ["not_russian"], "English Splinter"),
    ("google-bert/bert-large-cased-whole-word-masking-finetuned-squad", ["not_russian"], "English BERT"),
    ("deepset/xlm-roberta-base-squad2", [], "XLM-R base, SQuAD 2.0; in NIR-2 not taken for the limit of five models "
                                           "(the large one of the same publisher was), admissible"),
    ("deepset/xlm-roberta-base-squad2-distilled", ["derived"], "teacher deepset/xlm-roberta-large-squad2 (card)"),
    ("Shobhank-iiitdwd/Distilled-xlm-RoBERTa-base-squad2-QA", ["derived"],
     "the card and the weight file size of deepset/xlm-roberta-base-squad2-distilled"),
    ("mrm8488/bert-multi-cased-finetuned-xquadv1", ["sberquad_or_xquad"], "XQuAD"),
    ("mrm8488/bert-multi-uncased-finetuned-xquadv1", ["sberquad_or_xquad"], "XQuAD"),
    ("mrm8488/distilbert-multi-finetuned-for-xqua-on-tydiqa", ["sberquad_or_xquad"], "XQuAD"),
    ("alon-albalak/xlm-roberta-large-xquad", ["sberquad_or_xquad"], "XQuAD"),
    ("alon-albalak/xlm-roberta-base-xquad", ["sberquad_or_xquad"], "XQuAD"),
    ("alon-albalak/bert-base-multilingual-xquad", ["sberquad_or_xquad"], "XQuAD"),
    ("Sindhu/rembert-squad2", [], "RemBERT, SQuAD 2.0"),
    ("deutsche-telekom/bert-multi-english-german-squad2", [], "mBERT, SQuAD 2.0 and German deQuAD 2.0, MIT"),
    ("gaussalgo/xlm-roberta-large_extractive-QA_en-cs", [], "XLM-R large, SQuAD 1.1 and Czech SQAD 3.0"),
    ("GreenMap/xlm-roberta-large-qa-ru-product-specs", ["derived", "sberquad_or_xquad"],
     "base AlexKay/xlm-roberta-large-qa-multilingual-finedtuned-ru (SberQuAD)"),
    ("TatarNLPWorld/xlm-roberta-large-tatar-toponyms-qa", ["derived"],
     "fine-tuned from deepset/xlm-roberta-large-squad2"),
    ("abletobetable/mdeberta-ru-qa", ["derived", "no_data"],
     "card links timpal0l/mdeberta-v3-base-squad2"),
    ("abletobetable/deberta-ru-qa", ["no_data"], ""),
    ("AndrewChar/model-QA-5-epoch-RU", ["sberquad_or_xquad"], "dataset: sberquad"),
    ("saket12-hf/xlm-roberta-base-finetuned-squad2", [], "XLM-R base, SQuAD 2.0, MIT; the usage examples of the "
                                                         "card name another model"),
    ("takehika/xlm-roberta-en-squadv2-qa", [], "XLM-R base, SQuAD 2.0, CC-BY-SA-4.0"),
    ("sjrhuschlee/mdeberta-v3-base-squad2", [], "mDeBERTa-v3 base, SQuAD 2.0, MIT"),
    ("jidoren/mmbert-squad-v2", ["no_data"], "mmBERT; the card is a usage snippet only"),
    ("acul3/infoxlm-large-squad", ["no_data"], "no card"),
    ("sinequa/answer-finder-v1-L-multilingual", ["no_data"],
     "English, French, German, Spanish"),
    ("henryk/bert-base-multilingual-cased-finetuned-polish-squad2", [],
     "mBERT, machine-translated Polish SQuAD 2.0"),
    ("monakth/distilbert-base-multilingual-cased-finetuned-squad", [], "DistilmBERT, SQuAD, Apache-2.0"),
    ("monakth/distilbert-base-multilingual-cased-squadv2", [], "DistilmBERT, SQuAD 2.0, Apache-2.0"),
]
SEARCHES = ["pipeline_tag=question-answering, filter=ru, by downloads (80)",
            "pipeline_tag=question-answering, filter=multilingual, by downloads (80)",
            "pipeline_tag=question-answering, by downloads (80)",
            "pipeline_tag=question-answering, search: mmbert, eurobert, rembert, xlm-v, mdeberta, infoxlm, labse, "
            "tydi, mlqa, multilingual-e5, xlm-roberta-large-squad, rubert, sbert_large, ruRoberta, xlmr, bert-multi, "
            "distilbert-multi, multilingual (25 each)"]


def hub_facts(model_id):
    from huggingface_hub import HfApi
    info = HfApi().model_info(model_id, files_metadata=True)
    card = info.card_data.to_dict() if info.card_data else {}
    files = sorted(s.rfilename for s in info.siblings)
    return {"sha": info.sha, "downloads": info.downloads, "last_modified": str(info.last_modified),
            "license": card.get("license"), "datasets": card.get("datasets"), "base_model": card.get("base_model"),
            "files": files, "safetensors": any(f.endswith(".safetensors") for f in files)}


def choice():
    """The table of candidates with the facts of Hugging Face; the chosen model — the most downloaded admissible one."""
    before_freeze("the choice of the model")
    rows = []
    for model_id, judged, note in CANDIDATES:
        unknown = set(judged) - (set(CONDITIONS) - set(MECHANICAL))
        if unknown:
            raise SystemExit(f"unknown judged conditions {unknown}")
        hub = hub_facts(model_id)
        failed = [*judged, *(["no_license"] if hub["license"] is None else []),
                  *(["not_safetensors"] if not hub["safetensors"] else [])]
        rows.append({"model": model_id, "failed": failed, "judged": judged, "admissible": not failed, "note": note,
                     "hub": hub})
    admissible = [r for r in rows if r["admissible"]]
    chosen = max(admissible, key=lambda r: r["hub"]["downloads"])
    spec = registry.NEW[MODEL]
    if chosen["model"] != spec["hf_id"] or chosen["hub"]["sha"] != spec["revision"]:
        raise SystemExit(f"the rule chooses {chosen['model']}@{chosen['hub']['sha']}, the registry holds "
                         f"{spec['hf_id']}@{spec['revision']}")
    return write_once(CHOICE, {
        "schema": "nir4_model_choice", "task": TASK, "written_at_utc": now(), "conditions": CONDITIONS,
        "rule": "admissible: no condition failed; chosen: the admissible candidate with the most downloads on Hugging "
                "Face at the moment of the choice (the practical case: the model a user of the complex is most "
                "likely to test)",
        "searches": SEARCHES, "candidates": rows,
        "admissible": [r["model"] for r in sorted(admissible, key=lambda r: -r["hub"]["downloads"])],
        "chosen": {"model": chosen["model"], "revision": chosen["hub"]["sha"], "registry_name": MODEL,
                   "downloads": chosen["hub"]["downloads"]},
        "fallback": {"model": FALLBACK, "used": False}})


# ---- the check of the new model ------------------------------------------------------------------------------

def git_blob_sha1(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def hub_hashes(name):
    """{file: (kind, hash)} of the files of the record by Hugging Face: LFS SHA-256 or git blob SHA-1."""
    from huggingface_hub import HfApi
    spec = registry.NEW[name]
    info = HfApi().model_info(spec["hf_id"], revision=spec["revision"], files_metadata=True)
    found = {}
    for sibling in info.siblings:
        if sibling.rfilename in spec["files"]:
            found[sibling.rfilename] = (("lfs_sha256", sibling.lfs.sha256) if sibling.lfs
                                        else ("git_blob_sha1", sibling.blob_id))
    return found


def tokenizer_check(rows, reference="xlmr_large_sberquad"):
    """The tokenizer of the new model (converted from sentencepiece.bpe.model, as for xlmr_large_squad2 in NIR-2 §9)
    against tokenizer.json of an XLM-R model of NIR-2 with the same vocabulary: ids and offsets of the pairs."""
    from transformers import AutoTokenizer
    from nir2 import models
    directory = models.model_dir(reference)
    if not (directory / "tokenizer.json").exists():
        return {"reference": reference, "checked": False, "reason": "no files of the reference model"}
    ours = AutoTokenizer.from_pretrained(registry.new_dir(MODEL))
    theirs = AutoTokenizer.from_pretrained(directory)
    same_vocabulary = digest((registry.new_dir(MODEL) / "sentencepiece.bpe.model").read_bytes()) == \
        digest((directory / "sentencepiece.bpe.model").read_bytes())
    pairs = [(r["question"], r["context"]) for r in rows]
    a = ours([q for q, _ in pairs], [c for _, c in pairs], return_offsets_mapping=True, verbose=False)
    b = theirs([q for q, _ in pairs], [c for _, c in pairs], return_offsets_mapping=True, verbose=False)
    differ = [i for i in range(len(pairs)) if a["input_ids"][i] != b["input_ids"][i]
              or a["offset_mapping"][i] != b["offset_mapping"][i]]
    return {"reference": reference, "checked": True, "same_sentencepiece_file": same_vocabulary, "pairs": len(pairs),
            "pairs_differing": len(differ), "fast": ours.is_fast}


def model_check(download=False):
    """The check of the new model -> model_check.json; after the freeze only --download (the files of a new machine,
    checked against the record), the check is not written again."""
    if download:
        registry.download(MODEL)
    if MANIFEST.exists():
        if not download:
            before_freeze("the check of the model")
        changed = registry.new_files_changed(MODEL)
        if changed:
            raise SystemExit(f"files of {MODEL} differ from the record: {changed}")
        return {"model": MODEL, "files": "equal to the record", "check": relative(CHECK)}
    import torch
    from nir2 import models, oracle
    from scripts import nir2_models
    record = registry.record(MODEL)
    changed = registry.new_files_changed(MODEL)
    if changed:
        raise SystemExit(f"files of {MODEL} differ from the record: {changed} (--download)")
    directory = registry.new_dir(MODEL)
    hub = {}
    for file, (kind, value) in hub_hashes(MODEL).items():
        data = (directory / file).read_bytes()
        local = digest(data) if kind == "lfs_sha256" else git_blob_sha1(data)
        hub[file] = {"kind": kind, "hub": value, "local": local, "equal": local == value}
    if not all(v["equal"] for v in hub.values()) or set(hub) != set(record["files"]):
        raise SystemExit(f"{MODEL}: files differ from Hugging Face: {hub}")
    gpu_before = pipeline.gpu_state()
    started = time.perf_counter()
    reader = registry.new_reader(MODEL, "nir3", "cuda")
    loaded = time.perf_counter()
    pairs = [(SYNTHETIC, q) for q, _ in SYNTHETIC_QUESTIONS]
    nir3_answers, nir2_answers = reader.predict(pairs), models.Reader.predict(reader, pairs)
    synthetic = [{"question": q, "expected_part": part, "answer": a["text"], "start": a["start"], "end": a["end"],
                  "offsets_consistent": a["empty"] or SYNTHETIC[a["start"]:a["end"]] == a["text"],
                  "found": part in a["text"],
                  "nir2_adapter_same_span": (a["start"], a["end"]) == (b["start"], b["end"])}
                 for (q, part), a, b in zip(SYNTHETIC_QUESTIONS, nir3_answers, nir2_answers)]
    rows = nir2_models.timing_rows()  # 100 questions of the dev part in the hash order of NIR-2
    timed = [(r["context"], r["question"]) for r in rows]
    reader.predict(timed[:4])  # warm-up, not timed
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    for start in range(0, len(timed), 8):
        reader.predict(timed[start:start + 8])
    torch.cuda.synchronize()
    per_question = (time.perf_counter() - begin) / len(timed)
    peak = round(torch.cuda.max_memory_allocated() / 2 ** 20)
    dev = [json.loads(line) for line in (ROOT / nir2_models.TIMING_INPUT).read_text(encoding="utf8").splitlines()
           if line.strip()]
    begin = time.perf_counter()
    answers = []
    for start in range(0, len(dev), 32):
        answers += reader.predict([(r["context"], r["question"]) for r in dev[start:start + 32]])
    dev_seconds = time.perf_counter() - begin
    scores = [oracle.score(a["text"], r["answers"]["text"]) for a, r in zip(answers, dev)]
    peak_all = round(torch.cuda.max_memory_allocated() / 2 ** 20)
    tokenizer = tokenizer_check(dev)
    document = {
        "schema": "nir4_model_check", "task": TASK, "written_at_utc": now(), "model": MODEL,
        "record": relative(registry.record_path(MODEL)),
        "record_sha256": digest(registry.record_path(MODEL).read_bytes()),
        "hf_id": record["hf_id"], "revision": record["revision"], "parameters": record["parameters"],
        "files_equal_hub": hub, "device": models.device_info("cuda"), "gpu_before": gpu_before,
        "gpu_after": pipeline.gpu_state(), "load_seconds": round(loaded - started, 2), "synthetic": synthetic,
        "tokenizer": {**tokenizer, "warning": "transformers 5 warns of an «incorrect regex pattern» (Mistral) when it "
                                              "converts the tokenizer, as for xlmr_large_squad2 in research/NIR2.md "
                                              "§9: a false alarm of its heuristic, checked against tokenizer.json"},
        "timing": {"input": nir2_models.TIMING_INPUT, "seed": nir2_models.TIMING_SEED, "questions": len(timed),
                   "batch_questions": 8, "adapter": "nir3", "seconds_per_question": round(per_question, 4),
                   "peak_vram_mib": peak},
        "dev": {"input": nir2_models.TIMING_INPUT, "questions": len(dev), "adapter": "nir3", "batch_questions": 32,
                "seconds": round(dev_seconds, 1), "em": round(sum(e for e, _ in scores) / len(dev), 4),
                "f1": round(sum(f for _, f in scores) / len(dev), 4),
                "correct": round(sum(oracle.correct(e, f) for e, f in scores) / len(dev), 4),
                "empty_answers": sum(a["empty"] for a in answers), "peak_vram_mib": peak_all,
                "note": "descriptive, development data (research/NIR2.md §6.2 for EM, F1 and «верно»)"},
        "fits_12_gb": peak_all < 12 * 1024, "fits_beside_other_load": peak_all < pipeline.MIN_FREE_VRAM_MIB}
    EVAL.mkdir(parents=True, exist_ok=True)
    write_atomic(CHECK, dump(document))
    return document


# ---- the numbers of NIR-3 at the settings of the protocol -------------------------------------------------------

def nir3_labels():
    """{(corpus, state id): (label, weight)} of the selected states of the review of NIR-3 (Задача 20) and the
    number of distinct minimal states by corpus."""
    key = json.loads((NIR3_REVIEW / "key.json").read_text(encoding="utf8"))
    labels = {}
    for line in (NIR3_REVIEW / "labels.jsonl").read_text(encoding="utf8").splitlines():
        if line.strip():
            label = json.loads(line)
            labels[label["item"]] = label["label"]
    probability = {g: v["inclusion_probability"] for g, v in key["groups"].items()}
    result, states = {}, Counter()
    for item in key["items"]:
        states[item["corpus"]] += 1
        if item["selected"]:
            label = labels[item["review_item"]] if item["review_item"] else item["prior"][0]
            result[(item["corpus"], item["state_id"])] = (label, 1 / probability[item["group"]])
        else:
            result[(item["corpus"], item["state_id"])] = (None, None)
    return result, states


def found_states(corpus, model, profile, strategy="S1", budget=16):
    """Distinct minimal states (id, length) from the violations found by `strategy` within `budget` in R1 / profile
    in the records of NIR-3 (searches.jsonl, minimizations.jsonl); the number of questions in the search."""
    directory = NIR3_RUNS / corpus / model
    combo = f"R1|{profile}"
    minimal = {}
    with open(directory / "minimizations.jsonl", encoding="utf8") as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("type") == "min" and record["combo"] == combo:
                minimal[record["violation_state_id"]] = (record["minimal"]["state_id"], record["minimal"]["length"])
    states, searched = {}, 0
    with open(directory / "searches.jsonl", encoding="utf8") as stream:
        for line in stream:
            record = json.loads(line)
            if (record["mode"], record["profile"], record["strategy"]) != ("R1", profile, strategy):
                continue
            searched += record["searched"]
            for violation in record["violations"]:
                if violation["query_index"] <= budget:
                    state_id, length = minimal[violation["state_id"]]
                    states[state_id] = length
    return states, searched


def fa_summary(states, corpus, labelled, questions):
    """Counts, the weighted share of false alarms (lower and upper bound) among the labelled states and the false
    alarms per 100 source questions (Horvitz-Thompson over the selected states)."""
    selected = [(labelled[(corpus, s)][0], labelled[(corpus, s)][1]) for s in states if labelled[(corpus, s)][0]]
    weight = sum(w for _, w in selected)
    lower = sum(w for label, w in selected if label in FALSE_ALARM)
    upper = sum(w for label, w in selected if label in FALSE_ALARM + ("ambiguous",))
    return {"states": len(states), "length_1": sum(1 for n in states.values() if n == 1),
            "labelled": len(selected), "labels": dict(sorted(Counter(label for label, _ in selected).items())),
            "share": {"lower": round(lower / weight, 4) if weight else None,
                      "upper": round(upper / weight, 4) if weight else None},
            "per_100_questions": {"lower": round(100 * lower / questions, 3),
                                  "upper": round(100 * upper / questions, 3)},
            "weighted": {"labelled": round(weight, 3), "lower": round(lower, 3), "upper": round(upper, 3)}}


def baseline():
    before_freeze("the baseline")
    labelled, states_by_corpus = nir3_labels()
    corpora = nir3.PROTOCOL_SETTINGS["corpora"]
    by_model, pooled = {}, {}
    for corpus in CORPORA:
        questions = corpora[corpus]["questions"]
        for profile in PROFILES:
            union, observations = {}, []
            for model in corpora[corpus]["models"]:
                states, searched = found_states(corpus, model, profile)
                summary = fa_summary(states, corpus, labelled, questions)
                summary["searched"] = searched
                by_model.setdefault(corpus, {}).setdefault(profile, {})[model] = summary
                union.update(states)
                observations += [s for s in states if labelled[(corpus, s)][0]]
            weight = sum(labelled[(corpus, s)][1] for s in observations)
            lower = sum(labelled[(corpus, s)][1] for s in observations if labelled[(corpus, s)][0] in FALSE_ALARM)
            pooled.setdefault(corpus, {})[profile] = {
                "observations_state_model": len(observations), "distinct_states": len(union),
                "share_lower": round(lower / weight, 4) if weight else None,
                "union": fa_summary(union, corpus, labelled, questions)}
    both = [m for m in corpora[CORPORA[0]]["models"] if all(m in corpora[c]["models"] for c in CORPORA)]
    total = sum(corpora[c]["questions"] for c in CORPORA)
    two_corpora = {}
    for profile in PROFILES:
        for model in both:
            parts = [by_model[c][profile][model] for c in CORPORA]
            weight = sum(p["weighted"]["labelled"] for p in parts)
            lower = sum(p["weighted"]["lower"] for p in parts)
            upper = sum(p["weighted"]["upper"] for p in parts)
            two_corpora.setdefault(profile, {})[model] = {
                "states": sum(p["states"] for p in parts), "labelled": sum(p["labelled"] for p in parts),
                "share": {"lower": round(lower / weight, 4) if weight else None,
                          "upper": round(upper / weight, 4) if weight else None},
                "per_100_questions": {"lower": round(100 * lower / total, 3), "upper": round(100 * upper / total, 3)}}
    summary = json.loads((NIR3_REVIEW / "summary.json").read_text(encoding="utf8"))
    reading = json.loads((NIR3_REVIEW / "reading.json").read_text(encoding="utf8"))
    document = {
        "schema": "nir4_baseline", "task": TASK, "written_at_utc": now(),
        "settings": {"mode": "R1", "strategy": "S1", "budget": 16, "profiles": list(PROFILES), "corpora": list(CORPORA),
                     "models": {c: corpora[c]["models"] for c in CORPORA}},
        "sources": {relative(p): digest(p.read_bytes()) for p in
                    (NIR3_REVIEW / "key.json", NIR3_REVIEW / "labels.jsonl", NIR3_REVIEW / "summary.json",
                     NIR3_REVIEW / "reading.json")},
        "rule": "states: the distinct minimal states of the violations that S1 found within the first 16 queries in "
                "R1 / profile (records of NIR-3, before the patch of the core); a label and the weight 1 / inclusion "
                "probability of the review of NIR-3 for the selected states; false alarm (lower): defective_move or "
                "source_defect, upper: plus ambiguous; per 100 questions: 100 x the weighted false alarms / the "
                "questions of the corpus (of the two corpora for two_corpora)",
        "nir3_review_states": dict(states_by_corpus), "by_model": by_model, "pooled": pooled,
        "two_corpora": {"questions": total, "models": both, "by_profile": two_corpora},
        "nir3_published": {"per_100_questions": {p: summary["false_alarms_per_100_questions"][p] for p in PROFILES},
                           "questions": summary["questions"],
                           "p_strict_minus_p_base": reading["c3"]["comparisons"]["P-strict - P-base"]}}
    EVAL.mkdir(parents=True, exist_ok=True)
    write_atomic(BASELINE, dump(document))
    return document


# ---- settings of the runs -----------------------------------------------------------------------------------

def raw_settings(name, corpus, profile, place):
    return {"schema": settings_module.SCHEMA, "name": name, "model": MODEL, "corpus": corpus, "profile": profile,
            "review": {"new_labels_limit": PER_RUN}, "output": f"outputs/nir4/eval/{place}/{name}"}


def run_settings():
    """{name: normalized settings} of the runs through the interface and their command-line twins."""
    result = {}
    for name, (corpus, profile) in RUNS.items():
        result[name] = settings_module.normalize(raw_settings(name, corpus, profile, "runs"))
        result[twin(name)] = settings_module.normalize(raw_settings(twin(name), corpus, profile, "cli"))
    return result


def write_settings():
    before_freeze("the settings files")
    index = {}
    SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
    for name, normalized in run_settings().items():
        path = SETTINGS_DIR / f"{name}.json"
        write_atomic(path, dump(normalized))
        index[name] = {"file": relative(path), "corpus": normalized["corpus"], "profile": normalized["profile"],
                       "interface": name in RUNS, "twin": twin(name) if name in RUNS else None,
                       "settings_sha256": settings_module.settings_sha256(normalized),
                       "deviations": sorted(settings_module.deviations(normalized))}
    write_atomic(SETTINGS_DIR / "index.json", dump(index))
    return index


def settings_files():
    """{name: {file, file_sha256, settings_sha256}} of the stored settings files, normalized again by the current
    code."""
    index = json.loads((SETTINGS_DIR / "index.json").read_text(encoding="utf8"))
    result = {}
    for name, entry in index.items():
        path = ROOT / entry["file"]
        result[name] = {"file": entry["file"], "file_sha256": digest(path.read_bytes()),
                        "settings_sha256": settings_module.settings_sha256(settings_module.load(path))}
    return result


# ---- forecast of the machine time ---------------------------------------------------------------------------

def forecast():
    before_freeze("the forecast")
    stages = {s: json.loads((EQUIVALENCE_RUN / s / "stage.json").read_text(encoding="utf8"))
              for s in ("generate", "test", "search", "minimize")}
    check = json.loads(CHECK.read_text(encoding="utf8"))
    per_call = check["timing"]["seconds_per_question"]
    frame = json.loads(EVAL_FRAME.read_text(encoding="utf8"))["seconds"]
    test, search = stages["test"]["counts"], stages["search"]["counts"]
    calls_sberquad = (test["source_pairs"] + test["suite_pairs"] + search["cache_hits"] + search["model_calls"]
                      + stages["minimize"]["counts"]["cache_hits"])
    slowdown = 3  # the card shared with another load (research/NIR3.md §27: up to 2-3 times slower)
    per_corpus = {}
    for corpus in CORPORA:
        scale = registry.CORPORA[corpus]["questions"] / registry.CORPORA["sberquad_val_eval"]["questions"]
        cpu = {s: round(stages[s]["seconds"] * scale, 1) for s in stages}
        model = round(calls_sberquad * scale * per_call * slowdown, 1)
        strict_parse = round(frame * scale, 1)  # the second parser of P-strict (the frame of Задача 13), upper bound
        first = sum(cpu.values()) + model + strict_parse  # P-strict first: the model answers everything once
        second = sum(cpu.values())  # P-base: the answers it shares with P-strict come from the cache
        twins = 2 * sum(cpu.values())  # the command-line twins: everything from the cache
        per_corpus[corpus] = {"scale": round(scale, 4), "cpu_stages_seconds": cpu,
                              "model_calls": round(calls_sberquad * scale),
                              "model_seconds": model, "p_strict_parse_seconds": strict_parse,
                              "interface_runs_seconds": round(first + second, 1), "twins_seconds": round(twins, 1)}
    interface = sum(v["interface_runs_seconds"] for v in per_corpus.values())
    twins = sum(v["twins_seconds"] for v in per_corpus.values())
    document = {
        "schema": "nir4_forecast", "task": TASK, "written_at_utc": now(),
        "basis": {"equivalence_run": relative(EQUIVALENCE_RUN),
                  "stage_seconds": {s: stages[s]["seconds"] for s in stages},
                  "calls_sberquad": calls_sberquad, "seconds_per_call": per_call, "slowdown_shared_card": slowdown,
                  "p_strict_frame_seconds": frame, "model_check": relative(CHECK)},
        "assumptions": ["the stages scale with the number of questions of the corpus",
                        "model calls: sources + suite pairs + physical queries of S1 at budget 64 + minimization "
                        "(an upper bound for budget 16)",
                        "the P-strict run of a corpus goes first and asks the model; the P-base run shares the "
                        "sources, the suite and most states",
                        "the parse cache of the current core holds the sources of sberquad_val_eval (Задача 13); for "
                        "xquad_ru the parse frame is counted in full"],
        "per_corpus": per_corpus,
        "interface_runs_hours": round(interface / 3600, 2), "twins_hours": round(twins / 3600, 2),
        "total_hours": round((interface + twins) / 3600, 2),
        "budget_hours": PROTOCOL_SETTINGS["machine_time_hours"],
        "reduction_needed": (interface + twins) / 3600 > PROTOCOL_SETTINGS["machine_time_hours"]}
    write_atomic(FORECAST, dump(document))
    return document


# ---- freeze -------------------------------------------------------------------------------------------------

CODE_PATTERNS = ("nir4/*.py", "nir4/detectors/*.py", "nir4/web/*.py", "nir4/web/templates/*", "nir4/web/static/*",
                 "scripts/nir4*.py", "scripts/review_fixes.py",  # the fixes of the review (08.10.2026)
                 "scripts/review2.py",  # the second review (11.10.2026, PLAN_SECOND_REVIEW.md)
                 "scripts/check_word_integrity.py",  # its check of the integrity of words (Задача 9, method.md §20)
                 "scripts/llm_eval.py")  # its check on an LLM (Задачи 13–15, research/llm_protocol.md)
DATA = ["data/sberquad_val_eval.jsonl", "data/xquad_ru.jsonl", "data/sberquad_val_dev.jsonl"]
BASIS = [relative(p) for p in (CHOICE, CHECK, BASELINE, FORECAST)] + [
    "outputs/nir4/equivalence.json", "outputs/nir4/recase/regression.json",
    "outputs/nir4/detectors/acceptance/acceptance.json", "outputs/nir4/detectors/eval.json",
    "outputs/nir4/minimize/interaction.json", "outputs/nir4/clean_install.json",
    "outputs/nir3/eval/review/key.json", "outputs/nir3/eval/review/labels.jsonl",
    "outputs/nir3/eval/review/summary.json", "outputs/nir3/eval/review/reading.json"]
EARLIER_MANIFESTS = ["research/admissibility_manifest.json", "research/generator_evaluation_manifest.json",
                     "research/main_experiment_manifest.json", "research/nir2_manifest.json",
                     "research/nir2_extension_manifest.json", "research/nir3_manifest.json"]
# The manifests of NIR-2, of its extension and of NIR-3 freeze code shared with semester 4 (nir2/, nir3/, scripts/nir2_*,
# scripts/nir3_*): after the freeze of semester 4 they may grow only by code revisions of that code, also registered here
# (PLAN_REVIEW_FIXES.md, Задача 1). The manifests of NIR-1 stay pinned by their file hash: its core does not change.
REVISABLE_MANIFESTS = ["research/nir2_manifest.json", "research/nir2_extension_manifest.json",
                       "research/nir3_manifest.json"]
WEB_PACKAGES = ["fastapi", "starlette", "pydantic", "pydantic_core", "uvicorn", "python-multipart", "jinja2", "httpx",
                "anyio"]


def code_files():
    paths = {p.relative_to(ROOT).as_posix() for pattern in CODE_PATTERNS for p in ROOT.glob(pattern) if p.is_file()}
    return sorted(paths | set(nir3.code_files()))


def code_hashes():
    return {path: digest((ROOT / path).read_bytes()) for path in code_files()}


def model_record():
    path = registry.record_path(MODEL)
    record = registry.record(MODEL)
    return {"name": MODEL, "record": relative(path), "record_sha256": digest(path.read_bytes()),
            "hf_id": record["hf_id"], "revision": record["revision"],
            "files_sha256": {f: v["sha256"] for f, v in record["files"].items()},
            "sberquad_metrics": record["sberquad_metrics"], "xquad_metrics": record["xquad_metrics"],
            "excluded_contexts": record["excluded_contexts"], "abstains": record["abstains"]}


def settings():
    from nir2 import metrics
    from nir3 import adapter
    return {"protocol": PROTOCOL_SETTINGS, "runs": settings_files(), "defaults": settings_module.DEFAULTS,
            "adapter": adapter.SETTINGS, "adapter_sha256": adapter.settings_sha256(),
            "bootstrap": {"seed": metrics.SEED, "resamples": metrics.RESAMPLES, "low_data": metrics.LOW_DATA},
            "pipeline": {"min_free_vram_mib": pipeline.MIN_FREE_VRAM_MIB, "runner_chunk": pipeline.CHUNK}}


def environment():
    from importlib.metadata import version
    return {**nir2.environment(), "requirements_web_sha256": digest((ROOT / "requirements-web.txt").read_bytes()),
            "web_packages": {p: version(p) for p in WEB_PACKAGES}}


def manifests():
    return {path: digest((ROOT / path).read_bytes()) for path in EARLIER_MANIFESTS}


def recorded_after(entry, moment):
    try:
        return datetime.fromisoformat(entry["recorded_at_utc"]) > datetime.fromisoformat(moment)
    except (KeyError, TypeError, ValueError):
        return False


def earlier_manifest_problems(path, frozen_sha256, document, code=None, label=None):
    """Problems of an earlier manifest (NIR-2, its extension, NIR-3) against its file hash frozen in the manifest of
    semester 4 (`document`). An unchanged file has none. A changed one is accepted only as the same file plus a tail of
    code revisions: the longest final run of addenda of kind "code_revision" recorded after the freeze of semester 4 is
    cut off, and the rest, written as the scripts write it (JSON, indent 1), must have the frozen hash; every entry of
    the tail revises a code file of semester 4 (`code`, code_files()) from the hash of its own frozen part and has a
    code revision of the same path to the same hash in the addenda of `document` (scripts/review_fixes.py revise
    writes both). As scripts/nir2_protocol.py::nir1_manifest_problems accepts the documented patches of NIR-1."""
    label = label or Path(path).as_posix()
    data = Path(path).read_bytes() if Path(path).exists() else None
    if data is None:
        return [f"manifest changed: {label}: missing"]
    if digest(data) == frozen_sha256:
        return []
    try:
        parsed = json.loads(data.decode("utf-8"))
        addenda = list(parsed["addenda"])
        own = parsed["frozen"]["code_sha256"]
    except (UnicodeDecodeError, ValueError, KeyError, TypeError):
        return [f"manifest changed: {label}"]
    start = len(addenda)
    while start and isinstance(addenda[start - 1], dict) and addenda[start - 1].get("kind") == "code_revision" and \
            recorded_after(addenda[start - 1], document["frozen_at_utc"]):
        start -= 1
    if start == len(addenda):
        return [f"manifest changed: {label}"]
    base = {**parsed, "addenda": addenda[:start]}
    if digest(dump(base).encode("utf-8")) != frozen_sha256:
        return [f"manifest changed: {label}: more than code revisions after the freeze of semester 4"]
    code = set(code_files() if code is None else code)
    registered = {(e.get("path"), e.get("revised_sha256")) for e in document["addenda"]
                  if e.get("kind") == "code_revision"}
    problems = []
    for entry in addenda[start:]:
        where = entry.get("path")
        if where not in code:
            problems.append(f"manifest changed: {label}: revision of {where}, not code of semester 4")
        elif entry.get("frozen_sha256") != own.get(where):
            problems.append(f"manifest changed: {label}: revision of {where} not from its frozen hash")
        elif (where, entry.get("revised_sha256")) not in registered:
            problems.append(f"manifest changed: {label}: revision of {where} not registered for semester 4")
    return problems


# The definitions the protocols read (REVIEW.md, finding 8; PLAN_REVIEW_FIXES.md, Задача 14): research/method.md (§16–19 —
# chains, the patch of the case, the detectors, R2) and research/NIR2.md (§6 — the measures; the whole file). They change
# only by a new addenda entry of kind "definitions" with the reason; verify compares them with the last one.
DEFINITIONS = ["research/method.md", "research/NIR2.md"]
DEFINITIONS_KIND = "definitions"


def definitions_problems(document, root=ROOT):
    """The definitions that differ from the last entry "definitions" of the addenda (none before the first)."""
    entries = [e for e in document["addenda"] if e.get("kind") == DEFINITIONS_KIND]
    if not entries:
        return []
    pinned = entries[-1]["definitions_sha256"]
    return [f"definitions changed: {path}" for path, value in pinned.items()
            if not (Path(root) / path).is_file() or digest((Path(root) / path).read_bytes()) != value]


def record_definitions(reason, task, manifest=MANIFEST):
    """A new entry "definitions" with the SHA-256 of the definitions now (key method_md, then method_md-2, …)."""
    document = json.loads(Path(manifest).read_text(encoding="utf8"))
    count = sum(1 for e in document["addenda"] if e.get("kind") == DEFINITIONS_KIND)
    entry = {"kind": DEFINITIONS_KIND, "key": "method_md" if count == 0 else f"method_md-{count + 1}",
             "definitions_sha256": {p: digest((ROOT / p).read_bytes()) for p in DEFINITIONS}, "reason": reason}
    return add_addenda([entry], task, manifest=manifest)


def earlier_manifests_problems(document, root=ROOT, code=None):
    """Problems of the six earlier manifests against `document` (the manifest of semester 4) under `root`: the
    manifests of NIR-1 by their file hash, the revisable ones by earlier_manifest_problems."""
    problems = []
    for path, value in document["frozen"]["manifests"].items():
        if path in REVISABLE_MANIFESTS:
            problems.extend(earlier_manifest_problems(Path(root) / path, value, document, code=code, label=path))
        elif not (Path(root) / path).exists() or digest((Path(root) / path).read_bytes()) != value:
            problems.append(f"manifest changed: {path}")
    return problems


def frozen_part():
    return {"protocol_sha256": digest(PROTOCOL.read_bytes()), "code_sha256": code_hashes(), "model": model_record(),
            "data_sha256": {p: digest((ROOT / p).read_bytes()) for p in DATA},
            "basis_sha256": {p: digest((ROOT / p).read_bytes()) for p in BASIS},
            "settings": settings(), "environment": environment(), "manifests": manifests()}


def freeze(path=MANIFEST):
    if Path(path).exists():
        raise SystemExit(f"{Path(path).name} exists; it is frozen once")
    frozen = frozen_part()
    document = {"schema": "nir4_manifest", "task": TASK, "frozen_at_utc": now(), "frozen": frozen,
                "frozen_sha256": digest(canonical(frozen)), "addenda": []}
    write_atomic(Path(path), dump(document))
    return document


def revise(path, task, reason, manifest=MANIFEST):
    """A documented code revision of `path` (a new file has frozen_sha256 None), as scripts/nir3_protocol.py."""
    return nir3.revise(path, task, reason, manifest=manifest)


def add_addenda(entries, task, manifest=MANIFEST):
    return nir3.add_addenda(entries, task, manifest=manifest)


def verify(manifest=MANIFEST, weights=False):
    document = json.loads(Path(manifest).read_text(encoding="utf8"))
    frozen, problems = document["frozen"], []
    if digest(canonical(frozen)) != document["frozen_sha256"]:
        problems.append("frozen part edited after freezing")
    if digest(PROTOCOL.read_bytes()) != frozen["protocol_sha256"]:
        problems.append("protocol changed")
    current, revised = code_hashes(), nir2.revisions(document)
    for path in sorted(set(current) | set(frozen["code_sha256"])):
        if current.get(path) == frozen["code_sha256"].get(path):
            continue
        revision = revised.get(path)
        if revision and revision["revised_sha256"] == current.get(path) and \
                revision["frozen_sha256"] in (frozen["code_sha256"].get(path), None):
            continue
        problems.append(f"code changed: {path}")
    for kind, files in (("data", frozen["data_sha256"]), ("basis", frozen["basis_sha256"])):
        for path, value in files.items():
            if not (ROOT / path).exists() or digest((ROOT / path).read_bytes()) != value:
                problems.append(f"{kind} changed: {path}")
    try:
        if model_record() != frozen["model"]:
            problems.append(f"model record changed: {MODEL}")
    except registry.RegistryError as error:
        problems.append(f"model record changed: {error}")
    if weights:
        problems.extend(f"model file changed: {MODEL}/{f}" for f in registry.new_files_changed(MODEL))
    try:
        if json.loads(json.dumps(settings(), ensure_ascii=False)) != frozen["settings"]:
            problems.append("settings changed")
    except (OSError, settings_module.SettingsError) as error:
        problems.append(f"settings changed: {error}")
    now_environment = environment()
    for key in ("python", "requirements_lock_sha256", "requirements_qa_sha256", "requirements_web_sha256",
                "generator_models"):
        if now_environment[key] != frozen["environment"][key]:
            problems.append(f"environment changed: {key}")
    for group in ("packages", "web_packages"):
        for name, value in frozen["environment"][group].items():
            if now_environment[group].get(name) != value:
                problems.append(f"package changed: {name}")
    problems.extend(earlier_manifests_problems(document))
    problems.extend(definitions_problems(document))
    return problems


# ---- Задача 23: runs through the interface, their twins, the registration ----------------------------------------

TASK23 = "Задача 23"
TWINS = EVAL / "cli"  # the twin of a run: the settings file of the run under the root cli/<twin> (deviation, preflight)
EQUIVALENCE = EVAL / "equivalence.json"
STAGES = pipeline.IMPLEMENTED
COMPARED = PROTOCOL_SETTINGS["reading"]["equivalence_stages"]
PREDICTION_CACHE = "outputs/nir4/cache/nir3"  # prediction_cache of the frozen settings files (reader nir3)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def run_output(name):
    return PROTOCOL_SETTINGS["runs"][name]["output"]


def twin_root(name):
    return TWINS / twin(name)


def card_and_disk():
    return {"gpu": pipeline.gpu_state(), "disk_free_gb": round(pipeline.free_gb(ROOT / "outputs"), 1)}


def stage_facts(root, output):
    """{stage: status, seconds, counts, records (paths relative to the run directory), their hash, device, card}."""
    prefix = f"{output}/"
    facts = {}
    for stage in STAGES:
        path = Path(root) / output / stage / "stage.json"
        if not path.exists():
            facts[stage] = None
            continue
        manifest = load_json(path)
        records = {k[len(prefix):] if k.startswith(prefix) else k: v
                   for k, v in (manifest.get("outputs") or {}).items()}
        facts[stage] = {"status": manifest["status"], "seconds": manifest.get("seconds"),
                        "counts": manifest.get("counts"), "progress": manifest.get("progress"),
                        "records": records, "records_sha256": digest(canonical(records)),
                        "settings_sha256": manifest.get("settings_sha256"), "device": manifest.get("device"),
                        "gpu_before": manifest.get("gpu_before")}
    return facts


def model_calls(root, output):
    """Calls of the model by stage: the runner of the stage test (its invocations), the oracle of search, minimize."""
    directory = Path(root) / output
    test = 0
    for part in ("sources", "run"):
        path = directory / "test" / part / "run.json"
        if path.exists():
            test += sum(i.get("model_calls", 0) for i in load_json(path)["invocations"])
    calls = {"test": test}
    for stage in ("search", "minimize"):
        path = directory / stage / "stage.json"
        if path.exists():
            calls[stage] = (load_json(path).get("counts") or {}).get("model_calls")
    return calls


def demo_twins():
    """The twin of §4 on the demonstration corpus with the stub: the records that differ from the run when the twin is
    another run directory of the same root, and when it is the same settings file under another root."""
    base = load_json(ROOT / "nir4/data/demo_settings.json")
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        files = {}
        for name in ("demo-run", "demo-twin"):
            files[name] = folder / f"{name}.json"
            files[name].write_text(json.dumps({**base, "name": name, "output": f"outputs/nir4/eval/demo/{name}"}),
                                   encoding="utf8")
        for path, root in ((files["demo-run"], folder / "root"), (files["demo-twin"], folder / "root"),
                           (files["demo-run"], folder / "other")):
            done = subprocess.run([sys.executable, str(ROOT / "scripts/nir4.py"), "run", str(path), "--until", "packet",
                                   "--root", str(root)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            if done.returncode:
                raise SystemExit(f"demonstration run failed: {done.stdout[-500:]}{done.stderr[-500:]}")
        run = stage_facts(folder / "root", "outputs/nir4/eval/demo/demo-run")
        same_root = stage_facts(folder / "root", "outputs/nir4/eval/demo/demo-twin")
        other_root = stage_facts(folder / "other", "outputs/nir4/eval/demo/demo-run")

    def differ(a, b):
        return {s: sorted(k for k in set(a[s]["records"]) | set(b[s]["records"])
                          if a[s]["records"].get(k) != b[s]["records"].get(k)) for s in COMPARED}
    return differ(run, same_root), differ(run, other_root)


def preflight():
    """Before the first run of Задача 23: addenda kinds "forecast" and "protocol_deviation"."""
    problems = verify()
    if problems:
        raise SystemExit("the protocol is not intact: " + "; ".join(problems))
    if any((ROOT / run_output(name)).exists() for name in RUNS):
        raise SystemExit("a run of the protocol has begun: the preflight goes before the runs")
    forecast = load_json(FORECAST)
    if forecast["reduction_needed"]:
        raise SystemExit("the forecast exceeds the budget: the reduction rule (§5) is decided first")
    same_root, other_root = demo_twins()
    entries = [
        {"kind": "forecast", "key": TASK23, "forecast_hours": forecast["total_hours"],
         "budget_hours": PROTOCOL_SETTINGS["machine_time_hours"], "reduction": "none: the forecast is below the budget",
         "settings": "D = 4, the whole corpora, the frozen settings files", **card_and_disk(),
         "note": "the card shares time with another load (a game, about 8 GB of video memory); a job starts when at "
                 "least 3072 MiB are free and the load is recorded; the reduction rule is applied to the forecast "
                 "only, not to the time under the other load (decision of the user 07.10.2026)"},
        {"kind": "protocol_deviation", "key": "twins",
         "protocol": "§4: the twin runs outputs/nir4/eval/settings/cli-<…>.json (another run directory of the same "
                     "root) with --until packet",
         "deviation": "the twin runs the settings file of its run, outputs/nir4/eval/settings/eval-<…>.json, with "
                      "--until packet under its own root outputs/nir4/eval/cli/cli-<…> (scripts/nir4.py --root), "
                      "with a copy of the prediction cache of the new model there (the cache is not a result)",
         "reason": "the records of the stage test keep the path of the generator log of their run (nir2/suite.py: "
                   "suite.jsonl «generator.log», «generator.export»; suite.json «log», «export»), so a twin in "
                   "another run directory of the same root differs in exactly these files by construction. The "
                   "settings_sha256 of the twin is the same either way; П4, its definition and its rule do not "
                   "change; the frozen cli-<…>.json files stay unused",
         "checked_on_the_demonstration_corpus": {"same_root_other_directory": same_root,
                                                 "same_settings_other_root": other_root},
         "decided_before_the_runs": True}]
    added = add_addenda(entries, TASK23)
    return {"added": [e["kind"] for e in added], "same_root": same_root, "other_root": other_root}


def job_facts(output):
    """The jobs of the queue whose run directory is `output` (outputs/nir4/jobs.sqlite), the attempts in their logs."""
    from nir4 import jobs as jobs_module
    found = []
    for job in jobs_module.Queue().jobs():
        if job["output"] != output:
            continue
        log = ROOT / job["log"]
        attempts = [line for line in log.read_text(encoding="utf8", errors="replace").splitlines()
                    if line.startswith("== задача")] if log.exists() else []
        found.append({**{k: job.get(k) for k in ("id", "kind", "state", "attempts", "until", "settings_sha256",
                                                 "needs_gpu", "created_utc", "started_utc", "finished_utc", "device",
                                                 "exit_code", "error")}, "log_attempts": attempts})
    return found


def register(name):
    """A run through the interface complete to `report` -> addenda kind "run"."""
    from scripts import nir4 as cli
    output = run_output(name)
    frozen = load_json(MANIFEST)["frozen"]["settings"]["runs"][name]["settings_sha256"]
    run = pipeline.Run(settings_module.load(ROOT / output / "settings.json"))
    actual = settings_module.settings_sha256(run.settings)
    if actual != frozen:
        raise SystemExit(f"{name}: settings_sha256 {actual[:12]} differs from the frozen {frozen[:12]}")
    stages = stage_facts(ROOT, output)
    unfinished = [s for s, f in stages.items() if not f or f["status"] != "complete"]
    if unfinished:
        raise SystemExit(f"{name}: stages not complete: {', '.join(unfinished)}")
    jobs = job_facts(output)
    if not any(j["kind"] == "pipeline" and j["settings_sha256"] == frozen and j["state"] == "complete" for j in jobs):
        raise SystemExit(f"{name}: no complete job of the interface with the frozen settings")
    problems = cli.verify(run)
    reveals = ROOT / output / "reveals.jsonl"
    entry = {"kind": "run", "key": name, "corpus": run.settings["corpus"], "profile": run.settings["profile"],
             "settings_sha256": actual, "settings_equal_frozen": True, "jobs": jobs, "stages": stages,
             "model_calls": model_calls(ROOT, output),
             "seconds": round(sum(f["seconds"] or 0 for f in stages.values()), 1),
             "verify": "intact" if not problems else problems,
             "reveals": len(reveals.read_text(encoding="utf8").splitlines()) if reveals.exists() else 0}
    add_addenda([entry], TASK23)
    return {**{k: entry[k] for k in ("key", "settings_sha256", "seconds", "model_calls", "verify", "reveals")},
            "attempts": [j["attempts"] for j in jobs]}


def twin_cache(name):
    """The prediction cache of the new model copied into the root of the twin of `name`."""
    source = ROOT / PREDICTION_CACHE / MODEL
    target = twin_root(name) / PREDICTION_CACHE / MODEL
    if not source.exists():
        raise SystemExit(f"no prediction cache of {MODEL}: {relative(source)}")
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)
    files = sorted(p for p in target.rglob("*") if p.is_file())
    return {"twin_root": relative(twin_root(name)), "cache": relative(target), "files": len(files),
            "bytes": sum(p.stat().st_size for p in files)}


def equivalence():
    """П4 for the four pairs and the machine time of the task -> equivalence.json, addenda."""
    registered = {e["key"]: e for e in load_json(MANIFEST)["addenda"] if e["kind"] == "run"}
    missing = [n for n in RUNS if n not in registered]
    if missing:
        raise SystemExit(f"runs not registered: {', '.join(missing)}")
    pairs = {}
    for name in RUNS:
        output = run_output(name)
        ours, theirs = stage_facts(ROOT, output), stage_facts(twin_root(name), output)
        stages = {}
        for stage in COMPARED:
            if not theirs[stage] or theirs[stage]["status"] != "complete":
                raise SystemExit(f"twin of {name}: stage {stage} not complete")
            a, b = ours[stage]["records"], theirs[stage]["records"]
            stages[stage] = {"records": len(a), "equal": a == b,
                             "differing": sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))}
        twin_settings = settings_module.settings_sha256(
            settings_module.load(twin_root(name) / output / "settings.json"))
        same_settings = twin_settings == registered[name]["settings_sha256"]
        pairs[name] = {"run": name, "twin": twin(name), "twin_root": relative(twin_root(name)),
                       "settings_sha256": registered[name]["settings_sha256"], "twin_settings_sha256": twin_settings,
                       "stages": stages, "equal": same_settings and all(v["equal"] for v in stages.values()),
                       "twin_model_calls": model_calls(twin_root(name), output),
                       "twin_seconds": round(sum((theirs[s] or {}).get("seconds") or 0 for s in COMPARED), 1)}
    verdict = "confirmed" if all(p["equal"] for p in pairs.values()) else "not_confirmed"
    interface = sum(registered[n]["seconds"] for n in RUNS)
    twins = sum(p["twin_seconds"] for p in pairs.values())
    snapshots = [f["gpu_before"] for n in RUNS for f in registered[n]["stages"].values() if f and f.get("gpu_before")]
    snapshots += [j["device"]["gpu"] for n in RUNS for j in registered[n]["jobs"]
                  if isinstance(j.get("device"), dict) and j["device"].get("gpu")]
    span = (lambda key: [min(s[key] for s in snapshots), max(s[key] for s in snapshots)] if snapshots else None)
    machine = {"kind": "machine_time", "key": TASK23, "interface_runs_hours": round(interface / 3600, 2),
               "twins_hours": round(twins / 3600, 2), "total_hours": round((interface + twins) / 3600, 2),
               "budget_hours": PROTOCOL_SETTINGS["machine_time_hours"],
               "forecast_hours": load_json(FORECAST)["total_hours"],
               "card": {"snapshots": len(snapshots), "memory_used_mib": span("memory_used_mib"),
                        "utilization_percent": span("utilization_percent")},
               "note": "the time under the other load of the card; it does not change the definitions (§5)",
               "p4": verdict}
    document = {"schema": "nir4_equivalence", "task": TASK23, "written_at_utc": now(),
                "rule": "research/nir4_protocol.md §8, П4; the twins — addenda protocol_deviation «twins»",
                "verdict": verdict, "pairs": pairs, "machine_time": machine}
    write_atomic(EQUIVALENCE, dump(document))
    add_addenda([*({"kind": "equivalence", "key": n, **p} for n, p in pairs.items()), machine], TASK23)
    hours = {k: machine[k] for k in ("interface_runs_hours", "twins_hours", "total_hours")}
    return {"verdict": verdict, "hours": hours,
            "pairs": {n: {"equal": p["equal"], "twin_model_calls": p["twin_model_calls"]} for n, p in pairs.items()}}


# ---- Задача 24: the reading of the protocol (§8) -----------------------------------------------------------------

TASK24 = "Задача 24"
READING = EVAL / "reading.json"
LOW_DATA = PROTOCOL_SETTINGS["reading"]["low_data"]
FEW_EVENTS = PROTOCOL_SETTINGS["reading"]["few_events"]
VERDICTS = {"below_0": "confirmed", "above_0": "refuted", "contains_0": "not_confirmed",
            "insufficient_data": "insufficient_data"}


def observations_of(name):
    """The labelled minimal states of a run (§6): one per distinct state, its label of labels.jsonl, the weight
    1 / inclusion probability of its group by key.json; the key must be opened (all labels written)."""
    from nir4 import review
    directory = ROOT / run_output(name) / "packet"
    if not (directory / "key_opened.json").exists():
        raise SystemExit(f"{name}: the key of the packet is not opened (all labels first)")
    labels, missing = review.read_labels(directory)
    if missing:
        raise SystemExit(f"{name}: items without a label: {len(missing)}")
    key = load_json(directory / "key.json")
    probability = {g: v["inclusion_probability"] for g, v in key["groups"].items()}
    corpus, profile = RUNS[name]
    result = []
    for item in key["items"]:
        if not item["selected"]:
            continue
        label = labels[item["review_item"]]
        result.append({"run": name, "corpus": corpus, "profile": profile, "state_id": item["state_id"],
                       "item": item["review_item"], "context": item["context_cluster"],
                       "input_index": item["input_index"], "length": item["length"], "class": item["class"],
                       "fully_checked": item["fully_checked"], "label": label["label"], "move": label.get("move"),
                       "reviewer": label["reviewer"], "independent": label["independent"],
                       "weight": 1 / probability[item["group"]]})
    return result


def false_alarm(observation, bound="lower"):
    return observation["label"] in (FALSE_ALARM if bound == "lower" else FALSE_ALARM + ("ambiguous",))


def compare(a, b):
    """b − a of the shares of false alarms (lower and upper bound) on one resampling of the contexts of a and b
    (scripts/nir3_eval.py::fa_compare), with the number of distinct states with a false alarm on both sides."""
    from nir3 import reading
    from scripts import nir3_eval
    boot = reading.Bootstrap([o["context"] for o in a + b])
    result = nir3_eval.fa_compare(boot, a, b)
    result.pop("verdict", None)
    result["false_alarm_states"] = len({(o["corpus"], o["state_id"]) for o in a + b if false_alarm(o)})
    return result


def verdict_p1(result):
    """The rule of П1 (§8): «the share of false alarms of P-strict is lower than of P-base»."""
    from nir3 import reading
    if min(result["observations"]) < LOW_DATA:
        return "insufficient_data"
    if result["false_alarm_states"] < FEW_EVENTS:
        return "insufficient_data_few_events"
    return VERDICTS[reading.sign(result["lower"]["difference"]["ci95"])]


def per_100(observations, questions):
    lower = sum(o["weight"] for o in observations if false_alarm(o))
    upper = sum(o["weight"] for o in observations if false_alarm(o, "upper"))
    return {"lower": round(100 * lower / questions, 3), "upper": round(100 * upper / questions, 3),
            "states": len(observations)}


def detector_flags(observations):
    """{state_id: {detector: [codes]}} of the minimal chains of the P-strict runs: every step checked by the three
    detectors on the text its move was enumerated on (R1: the source; scripts/nir4_detectors.py::derive_steps,
    codes_of — the path of the reproduction of Задача 10–12)."""
    from scripts import nir3_eval, nir4_detectors
    names = tuple(PROTOCOL_SETTINGS["reading"]["detector_filter"])
    nir4_detectors.init_worker(names)
    rows = {c: nir3_eval.rows_of(c) for c in CORPORA}
    flags = {}
    for name in (n for n, (_, profile) in RUNS.items() if profile == "P-strict"):
        wanted = {o["state_id"] for o in observations if o["run"] == name}
        exports = {}
        path = ROOT / run_output(name) / "minimize" / "minimal_states.jsonl"
        for line in path.read_text(encoding="utf8").splitlines():
            if line.strip():
                export = json.loads(line)
                if export["chain"]["state_id"] in wanted:
                    exports[export["chain"]["state_id"]] = export
        for state_id in sorted(wanted):
            steps, error = nir4_detectors.derive_steps(exports[state_id], rows)
            if error:
                raise SystemExit(f"{name}: {state_id[:12]}: {error}")
            codes = {}
            for text, move, _ in steps:
                for detector, found in nir4_detectors.codes_of(text, [move])[move["move_id"]].items():
                    if found:
                        codes.setdefault(detector, []).extend(found)
            flags[(name, state_id)] = {d: sorted(set(c)) for d, c in sorted(codes.items())}
    return flags


def agreement_of(pairs):
    from nir4 import review
    if not pairs:
        return {"common": 0}
    first, second = [a for a, _ in pairs], [b for _, b in pairs]
    return {"common": len(pairs), "agreement": round(sum(a == b for a, b in pairs) / len(pairs), 4),
            "kappa": review.kappa(first, second)}


def read_protocol():
    """П1–П3 and the descriptive reading of §8 -> outputs/nir4/eval/reading.json; addenda kind "reading"."""
    from nir4 import review
    observations = [o for name in RUNS for o in observations_of(name)]
    by_profile = {p: [o for o in observations if o["profile"] == p] for p in PROFILES}
    p1 = compare(by_profile["P-base"], by_profile["P-strict"])
    p1["verdict"] = verdict_p1(p1)
    p1_by_corpus = {c: compare([o for o in by_profile["P-base"] if o["corpus"] == c],
                               [o for o in by_profile["P-strict"] if o["corpus"] == c]) for c in CORPORA}
    flags = detector_flags(observations)
    strict = by_profile["P-strict"]
    removed = [o for o in strict if flags[(o["run"], o["state_id"])]]
    kept = [o for o in strict if not flags[(o["run"], o["state_id"])]]
    p2 = {"observations": len(strict), "removed": len(removed), "kept": len(kept),
          "removed_share": round(len(removed) / len(strict), 4) if strict else None,
          "removed_minus_kept": compare(kept, removed) if removed and kept else None,
          "by_detector": {d: {"flagged": sum(1 for o in strict if d in flags[(o["run"], o["state_id"])]),
                              "false_alarms": sum(1 for o in strict if d in flags[(o["run"], o["state_id"])]
                                                  and false_alarm(o))}
                          for d in PROTOCOL_SETTINGS["reading"]["detector_filter"]},
          "codes": dict(sorted(Counter(c for o in strict for codes in flags[(o["run"], o["state_id"])].values()
                                       for c in codes).items())),
          "states": [{"run": o["run"], "item": o["item"], "flags": flags[(o["run"], o["state_id"])],
                      "label": o["label"]} for o in removed]}
    questions = PROTOCOL_SETTINGS["reading"]["per_100_questions"]
    baseline = load_json(BASELINE)
    p3 = {"questions": questions,
          "by_profile": {p: {"both": per_100(by_profile[p], questions),
                             **{c: per_100([o for o in by_profile[p] if o["corpus"] == c],
                                           PROTOCOL_SETTINGS["corpora"][c]["questions"]) for c in CORPORA}}
                         for p in PROFILES},
          "nir3_published": baseline["nir3_published"]["per_100_questions"],
          "nir3_at_the_settings_of_the_protocol": {p: {m: v["per_100_questions"] for m, v in models_.items()}
                                                   for p, models_ in baseline["two_corpora"]["by_profile"].items()},
          "note": "descriptive: another model, NIR-3 numbers before the patch of the core (§8)"}
    duplicates = []
    for corpus in CORPORA:
        strict_labels = {o["state_id"]: o["label"] for o in observations if o["corpus"] == corpus
                         and o["profile"] == "P-strict"}
        base_labels = {o["state_id"]: o["label"] for o in observations if o["corpus"] == corpus
                       and o["profile"] == "P-base"}
        duplicates += [(strict_labels[s], base_labels[s]) for s in sorted(set(strict_labels) & set(base_labels))]
    nir3_labels_, _ = nir3_labels()
    with_nir3 = [(o["label"], nir3_labels_[(o["corpus"], o["state_id"])][0]) for o in observations
                 if nir3_labels_.get((o["corpus"], o["state_id"]), (None,))[0]]
    reveals = {}
    for name in RUNS:
        run = pipeline.Run(settings_module.load(ROOT / run_output(name) / "settings.json"))
        check = review.reveal_check(run)
        reveals[name] = {k: check[k] for k in ("reveals", "packet_items_revealed", "revealed_before_label",
                                               "label_time_unknown")}
    labels_by_run = {name: dict(sorted(Counter(o["label"] for o in observations if o["run"] == name).items()))
                     for name in RUNS}
    document = {
        "schema": "nir4_protocol_reading", "task": TASK24, "written_at_utc": now(),
        "rules": "research/nir4_protocol.md §6, §8", "independent": False, "reviewer": "assistant",
        "observations": len(observations), "labels_by_run": labels_by_run,
        "labels_by_length": {str(n): dict(sorted(Counter(o["label"] for o in observations
                                                          if min(o["length"], 3) == n).items())) for n in (1, 2, 3)},
        "p1": {**p1, "statement": "the share of false alarms of P-strict is lower than of P-base",
               "difference": "P-strict - P-base", "by_corpus": p1_by_corpus},
        "p2": p2, "p3": p3,
        "duplicates_strict_base": agreement_of(duplicates), "agreement_with_nir3": agreement_of(with_nir3),
        "interaction_sound_fully_checked": sum(1 for o in observations if o["class"] == "interaction"
                                               and o["fully_checked"] and o["label"] == "sound"),
        "interaction": sum(1 for o in observations if o["class"] == "interaction"),
        "reveals": reveals,
        "deviations": [e["key"] for e in load_json(MANIFEST)["addenda"] if e["kind"] == "protocol_deviation"],
        "labels_sha256": {name: digest((ROOT / run_output(name) / "packet/labels.jsonl").read_bytes())
                          for name in RUNS}}
    write_atomic(READING, dump(document))
    entry = {"kind": "reading", "key": TASK24, "reading_sha256": digest(READING.read_bytes()),
             "labels_sha256": document["labels_sha256"], "p1": p1["verdict"],
             "p1_difference_lower": p1["lower"]["difference"], "p2_removed": [len(removed), len(strict)],
             "p3_lower": {p: p3["by_profile"][p]["both"]["lower"] for p in PROFILES},
             "observations": len(observations)}
    add_addenda([entry], TASK24)
    return {"p1": {"verdict": p1["verdict"], "observations": p1["observations"],
                   "false_alarm_states": p1["false_alarm_states"],
                   "shares_lower": [p1["lower"]["a"]["value"] if p1["lower"]["a"] else None,
                                    p1["lower"]["b"]["value"] if p1["lower"]["b"] else None],
                   "difference_lower": p1["lower"]["difference"]},
            "p2": {k: p2[k] for k in ("observations", "removed", "kept")},
            "p3_lower": entry["p3_lower"], "reveals": reveals}

def main():
    cli = argparse.ArgumentParser(description="Протокол проверки комплекса семестра 4 (research/nir4_protocol.md)")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("choice",
                        help="кандидаты и выбор новой модели → outputs/nir4/eval/model_choice.json (один раз)")
    command = commands.add_parser("model", help="проверка новой модели на GPU → outputs/nir4/eval/model_check.json")
    command.add_argument("--download", action="store_true", help="сначала загрузить закреплённые файлы модели")
    commands.add_parser("baseline", help="числа НИР-3 при настройках протокола → outputs/nir4/eval/baseline.json")
    commands.add_parser("settings", help="файлы настроек прогонов → outputs/nir4/eval/settings/")
    commands.add_parser("forecast", help="прогноз машинного времени прогонов → outputs/nir4/eval/forecast.json")
    commands.add_parser("freeze", help="заморозка до прогонов → research/nir4_manifest.json (один раз)")
    command = commands.add_parser("verify", help="сверка с замороженной частью; печатает intact")
    command.add_argument("--weights", action="store_true", help="сверить и файлы весов новой модели")
    command = commands.add_parser("revise", help="записать ревизию кода после заморозки (code_revision)")
    command.add_argument("--path", required=True, help="изменённый файл кода относительно проекта")
    command.add_argument("--task", required=True, help="задача изменения")
    command.add_argument("--reason", required=True, help="почему изменён код")
    commands.add_parser("preflight", help="Задача 23, до прогонов: прогноз, карта и диск, двойники на демо → addenda")
    for name, text in (("register", "Задача 23: регистрация прогона через интерфейс → addenda"),
                       ("twin", "Задача 23: копия кэша предсказаний новой модели в корень двойника")):
        command = commands.add_parser(name, help=text)
        command.add_argument("run", choices=list(RUNS), help="прогон протокола")
    commands.add_parser("equivalence", help="Задача 23: П4 и машинное время → outputs/nir4/eval/equivalence.json")
    commands.add_parser("read", help="Задача 24: П1–П3 и описательное чтение → outputs/nir4/eval/reading.json")
    args = cli.parse_args()
    if args.command == "choice":
        document = choice()
        print(json.dumps({"admissible": document["admissible"], "chosen": document["chosen"]}, ensure_ascii=False))
    elif args.command == "model":
        document = model_check(args.download)
        print(json.dumps({k: document[k] for k in ("model", "parameters", "load_seconds", "timing", "dev",
                                                   "fits_beside_other_load", "files") if k in document},
                         ensure_ascii=False))
    elif args.command == "baseline":
        document = baseline()
        print(json.dumps({"two_corpora": document["two_corpora"], "pooled": {
            c: {p: {k: v[k] for k in ("observations_state_model", "distinct_states", "share_lower")}
                for p, v in parts.items()} for c, parts in document["pooled"].items()}}, ensure_ascii=False))
    elif args.command == "settings":
        print(json.dumps(write_settings(), ensure_ascii=False, indent=1))
    elif args.command == "forecast":
        document = forecast()
        print(json.dumps({k: document[k] for k in ("interface_runs_hours", "twins_hours", "total_hours",
                                                   "reduction_needed")}, ensure_ascii=False))
    elif args.command == "freeze":
        document = freeze()
        print(json.dumps({"frozen_sha256": document["frozen_sha256"],
                          "code_files": len(document["frozen"]["code_sha256"]),
                          "protocol_sha256": document["frozen"]["protocol_sha256"]}, ensure_ascii=False))
    elif args.command == "revise":
        print(json.dumps(revise(args.path, args.task, args.reason), ensure_ascii=False))
    elif args.command == "preflight":
        print(json.dumps(preflight(), ensure_ascii=False))
    elif args.command == "register":
        print(json.dumps(register(args.run), ensure_ascii=False))
    elif args.command == "twin":
        print(json.dumps(twin_cache(args.run), ensure_ascii=False))
    elif args.command == "equivalence":
        print(json.dumps(equivalence(), ensure_ascii=False))
    elif args.command == "read":
        print(json.dumps(read_protocol(), ensure_ascii=False))
    else:
        problems = verify(weights=args.weights)
        print("intact" if not problems else "\n".join(problems))
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
