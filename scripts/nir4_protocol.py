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
verify [--weights] — differences between the frozen part and the project; prints "intact" when there are none.
revise --path P --task T --reason R — record a code revision of P (a changed or a new code file) in the addenda:
           after the freeze the code changes only as a documented revision (kind "code_revision").
Only counts are printed; the texts of the evaluation corpora are not read.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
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
    ("TatarNLPWorld/xlm-roberta-large-tatar-toponyms-qa", ["derived"], "fine-tuned from deepset/xlm-roberta-large-squad2"),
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
            "pipeline_tag=question-answering, search: mmbert, eurobert, rembert, xlm-v, mdeberta, infoxlm, labse, tydi, "
            "mlqa, multilingual-e5, xlm-roberta-large-squad, rubert, sbert_large, ruRoberta, xlmr, bert-multi, "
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
                  "found": part in a["text"], "nir2_adapter_same_span": (a["start"], a["end"]) == (b["start"], b["end"])}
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
        "record": relative(registry.record_path(MODEL)), "record_sha256": digest(registry.record_path(MODEL).read_bytes()),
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
            "per_100_questions": {"lower": round(100 * lower / questions, 3), "upper": round(100 * upper / questions, 3)},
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
    """{name: {file, file_sha256, settings_sha256}} of the stored settings files, normalized again by the current code."""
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
        per_corpus[corpus] = {"scale": round(scale, 4), "cpu_stages_seconds": cpu, "model_calls": round(calls_sberquad * scale),
                              "model_seconds": model, "p_strict_parse_seconds": strict_parse,
                              "interface_runs_seconds": round(first + second, 1), "twins_seconds": round(twins, 1)}
    interface = sum(v["interface_runs_seconds"] for v in per_corpus.values())
    twins = sum(v["twins_seconds"] for v in per_corpus.values())
    document = {
        "schema": "nir4_forecast", "task": TASK, "written_at_utc": now(),
        "basis": {"equivalence_run": relative(EQUIVALENCE_RUN), "stage_seconds": {s: stages[s]["seconds"] for s in stages},
                  "calls_sberquad": calls_sberquad, "seconds_per_call": per_call, "slowdown_shared_card": slowdown,
                  "p_strict_frame_seconds": frame, "model_check": relative(CHECK)},
        "assumptions": ["the stages scale with the number of questions of the corpus",
                        "model calls: sources + suite pairs + physical queries of S1 at budget 64 + minimization "
                        "(an upper bound for budget 16)",
                        "the P-strict run of a corpus goes first and asks the model; the P-base run shares the sources, "
                        "the suite and most states",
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
                 "scripts/nir4*.py")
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
    for path, value in manifests().items():
        if frozen["manifests"][path] != value:
            problems.append(f"manifest changed: {path}")
    return problems


def main():
    cli = argparse.ArgumentParser(description="Протокол проверки комплекса семестра 4 (research/nir4_protocol.md)")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("choice", help="кандидаты и выбор новой модели → outputs/nir4/eval/model_choice.json (один раз)")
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
        print(json.dumps({"frozen_sha256": document["frozen_sha256"], "code_files": len(document["frozen"]["code_sha256"]),
                          "protocol_sha256": document["frozen"]["protocol_sha256"]}, ensure_ascii=False))
    elif args.command == "revise":
        print(json.dumps(revise(args.path, args.task, args.reason), ensure_ascii=False))
    else:
        problems = verify(weights=args.weights)
        print("intact" if not problems else "\n".join(problems))
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
