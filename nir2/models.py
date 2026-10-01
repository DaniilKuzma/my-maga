"""QA models of NIR-2 (PLAN_NIR2.md, Задача 3): registry, pinned download, one adapter for all models.

Adapter: (context, question) pairs -> {"text", "start", "end", "score", "empty"} with character offsets
(Python code points, end exclusive; start = end = -1 for an empty answer). Span decoding is the pilot's
`scripts/qa_pilot.py::best_span` unchanged. Models trained on SQuAD 2.0 may abstain: the answer is empty when
the no-answer score (start + end logit of the CLS token, minimum over windows) exceeds the best span score
(the rule of the Hugging Face `run_qa` post-processing, threshold 0).

Inference runs on the GPU by default (user decision 27.09.2026); CPU is a fallback that must be asked for.
"""
from __future__ import annotations

from importlib.metadata import version
import json
from pathlib import Path
import subprocess

from scripts.audit_sberquad import canonical, digest
from scripts.qa_pilot import best_span

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/nir2_models"
OUTPUT = ROOT / "outputs/nir2/models"
# Result-relevant extraction settings (part of the prediction cache key). The pilot's window and answer limits.
SETTINGS = {"max_length": 384, "stride": 128, "n_best": 20, "max_answer_tokens": 64, "padding": "max_length",
            "null_threshold": 0.0, "dtype": "float32", "tf32": False}
BATCH_WINDOWS = {"cuda": 32, "cpu": 16}  # speed only: windows are padded to max_length, so batching does not
                                         # change the input of any window
SBERQUAD_TRAINED_UNKNOWN = "unknown"
EVIDENCE_NOTE = "по косвенным признакам, разбиение явно не указано"
CARD = "https://huggingface.co/{}/blob/{}/README.md"

# Card facts were read on 27.09.2026 from the model pages at the pinned revisions (README.md hash in model.json).
# Admission (research/NIR2.md §6.9 and §9.1): sberquad_metrics — the model enters the SberQuAD metrics;
# xquad_metrics — the XQuAD metrics; excluded_contexts — SHA-256 of corpus contexts seen in its training data.
# sberquad_evidence — the signs of the SberQuAD split it was trained on (user rule 27.09.2026, revised).
NO_SBERQUAD = {"card_config_script": "SberQuAD is not among the fine-tuning data named in the card",
               "membership_check": "not applicable (no SberQuAD in fine-tuning)", "decision": "admitted"}
MODELS = {
    "mbert_squad1": {
        "hf_id": "salti/bert-base-multilingual-cased-finetuned-squad",
        "revision": "67e1c66b2a369772eb14916a958f7094c8c00d06",
        "files": ["config.json", "model.safetensors", "vocab.txt", "tokenizer_config.json",
                  "special_tokens_map.json", "README.md"],
        "abstains": False, "origin": "multilingual, transfer from English SQuAD v1.1",
        "license": "лицензия дообученных весов в карточке не указана; базовая bert-base-multilingual-cased — "
                   "Apache-2.0; веса используются только для исследовательского прогона, не распространяются и не "
                   "встраиваются в продукт (решение пользователя 27.09.2026)",
        "finetuning_data": "SQuAD v1.1 train (card: 'Multilingual BERT fine-tuned on SQuADv1.1'; ARCD and XQuAD "
                           "are listed in the card metadata but reported as zero-shot evaluation)",
        "sberquad_splits_trained": [], "sberquad_metrics": True, "xquad_metrics": True, "excluded_contexts": {},
        "sberquad_evidence": NO_SBERQUAD,
        "may_have_seen": "Wikipedia of many languages in mBERT pretraining (no QA labels); SQuAD v1.1 train. "
                         "XQuAD is a translation of SQuAD v1.1 dev, not train. Model of the NIR-1 pilot",
    },
    "xlmr_large_squad2": {
        "hf_id": "deepset/xlm-roberta-large-squad2",
        "revision": "dafe59921a75cdffc06ed3ad6e45c581b22b85cc",
        "files": ["config.json", "model.safetensors", "sentencepiece.bpe.model", "tokenizer_config.json",
                  "special_tokens_map.json", "README.md"],
        "abstains": True, "origin": "multilingual, English SQuAD 2.0 with no-answer questions",
        "license": "CC-BY-4.0",
        "finetuning_data": "SQuAD 2.0 train (card: 'Training data: SQuAD 2.0'; eval: SQuAD dev, German MLQA, "
                           "German XQuAD)",
        "sberquad_splits_trained": [], "sberquad_metrics": True, "xquad_metrics": True, "excluded_contexts": {},
        "sberquad_evidence": NO_SBERQUAD,
        "may_have_seen": "CommonCrawl CC-100 in XLM-R pretraining (may contain the Wikipedia texts of SberQuAD "
                         "and XQuAD, no QA labels); SQuAD 2.0 train. German XQuAD used for evaluation only",
    },
    "mdeberta_squad2": {
        "hf_id": "timpal0l/mdeberta-v3-base-squad2",
        "revision": "08d6e89c7a6557f967db2e1021f7f640483400ed",
        "files": ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                  "special_tokens_map.json", "added_tokens.json", "README.md"],
        "abstains": True, "origin": "multilingual, English SQuAD 2.0 with no-answer questions",
        "license": "MIT",
        "finetuning_data": "SQuAD 2.0 (card metadata: squad_v2; base microsoft/mdeberta-v3-base)",
        "sberquad_splits_trained": [], "sberquad_metrics": True, "xquad_metrics": True, "excluded_contexts": {},
        "sberquad_evidence": NO_SBERQUAD,
        "may_have_seen": "CC-100 in mDeBERTa pretraining (no QA labels); SQuAD 2.0 train",
    },
    "mbert_tydiqa": {
        "hf_id": "mrm8488/bert-multi-cased-finedtuned-xquad-tydiqa-goldp",
        "revision": "6fac158b985c7799ceed04ace0f070ccafd052b1",
        "files": ["config.json", "model.safetensors", "vocab.txt", "tokenizer_config.json",
                  "special_tokens_map.json", "README.md", "eval_resuts.txt", "predictions_.json"],
        "abstains": False, "origin": "multilingual, fine-tuned on native Russian QA (TyDi QA GoldP) after XQuAD",
        "license": "лицензия дообученных весов в карточке не указана; базовая bert-base-multilingual-cased — "
                   "Apache-2.0; TyDi QA — Apache-2.0; используется только для исследовательского прогона",
        "finetuning_data": "TyDi QA GoldP train, 9 languages including Russian (card: run_squad.py --train_file "
                           "train.json --predict_file dev.json; dev results incl. Russian 1079 questions, "
                           "eval_resuts.txt total 5326); base mrm8488/bert-multi-cased-finetuned-xquadv1 was "
                           "fine-tuned on XQuAD (all languages, incl. Russian)",
        "sberquad_splits_trained": [], "sberquad_metrics": True, "xquad_metrics": False,
        "excluded_contexts": {"sberquad_val_eval": [
            "8bf7f9628c15df3a669afcda7abf30054add9504be833be8374f271e8963ddde"]},
        "sberquad_evidence": {**NO_SBERQUAD, "card_config_script": "training script in the card: TyDi QA GoldP "
                                                                   "train; base model: XQuAD; no SberQuAD"},
        "may_have_seen": "XQuAD (base model) — excluded from XQuAD metrics; Russian TyDi QA GoldP train (5743 "
                         "passages): 1 passage equals a context of sberquad_val_eval (2 questions), excluded for "
                         "this model (outputs/nir2/models/tydiqa_overlap.json); mBERT pretraining Wikipedia",
    },
    "xlmr_large_sberquad": {
        "hf_id": "AlexKay/xlm-roberta-large-qa-multilingual-finedtuned-ru",
        "revision": "6cc14366f0cc95428a695d30594a93dd6935d800",
        "files": ["config.json", "pytorch_model.bin", "sentencepiece.bpe.model", "tokenizer.json",
                  "tokenizer_config.json", "special_tokens_map.json", "README.md"],
        "abstains": False, "origin": "fine-tuned on Russian QA (SberQuAD) and English SQuAD",
        "license": "Apache-2.0",
        "finetuning_data": "SQuAD + SberQuAD (card); SberQuAD split not stated. The card reports SberQuAD "
                           "F1 84.3 / EM 65.3 without naming the split",
        "sberquad_splits_trained": SBERQUAD_TRAINED_UNKNOWN, "sberquad_metrics": False, "xquad_metrics": True,
        "excluded_contexts": {},
        "sberquad_evidence": {
            "card_config_script": "card reports SberQuAD F1 84.3 / EM 65.3 as quality evaluation (split not named; "
                                  "the labelled evaluation split of SberQuAD is dev = HF validation) -> passes the "
                                  "card rule " + EVIDENCE_NOTE,
            "card_url": CARD.format("AlexKay/xlm-roberta-large-qa-multilingual-finedtuned-ru",
                                    "6cc14366f0cc95428a695d30594a93dd6935d800"),
            "membership_check": "F1 train - F1 validation minus controls = -0.37 [-2.28; 1.47] < +5: validation "
                                "questions appear as familiar as train questions (outputs/nir2/models/"
                                "membership.json)",
            "decision": "XQuAD only (membership check, research/NIR2.md §9.1)"},
        "may_have_seen": "SberQuAD validation questions by the membership check; SQuAD. SQuAD version not "
                         "stated; treated as without abstention",
    },
}


# Diagnostic only (research/NIR2.md §9.1), not experiment models.
DIAGNOSTIC = {
    # Positive control of the membership check: predictions_.json of its repository covers 5036 questions,
    # 4544 HF-train ids and 492 HF-validation ids, so it was trained on most of the HF-validation questions.
    "den4ikai_rubert_large": {
        "hf_id": "Den4ikAI/rubert_large_squad_2",
        "revision": "05c8a6b571ddcc1f9c6c93a3f92f728211edb986",
        "files": ["config.json", "pytorch_model.bin", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json",
                  "added_tokens.json", "README.md", "predictions_.json"],
        "abstains": False, "origin": "Russian BERT, SberQuAD version with a different dev split (diagnostic)",
        "license": "MIT", "finetuning_data": "not named in the card; evaluation file predictions_.json (see above)",
        "sberquad_splits_trained": ["most of HF validation (by predictions_.json)"], "sberquad_metrics": False,
        "xquad_metrics": False, "excluded_contexts": {},
        "sberquad_evidence": {"card_config_script": "card names no data; predictions_.json: evaluation on 4544 "
                                                    "HF-train + 492 HF-validation questions",
                              "membership_check": "positive control: -0.64 [-2.69; 1.44] (expected <= 0)",
                              "decision": "diagnostic only"},
        "may_have_seen": "most HF-validation questions; positive control of the membership check only",
    },
    # Moved out of the experiment on 27.09.2026: no sign of the SberQuAD split in card, config or scripts (user
    # rule: XQuAD only), failed the membership check, and the registry keeps at most five models.
    "rubert_sberquad": {
        "hf_id": "MilyaShams/rubert-russian-qa-sberquad",
        "revision": "e91859a0f4e34ce2208074dd14b94d7c932614cf",
        "files": ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                  "special_tokens_map.json", "vocab.txt", "README.md"],
        "abstains": False, "origin": "Russian BERT fine-tuned on SberQuAD",
        "license": "Apache-2.0",
        "finetuning_data": "SberQuAD (card: 'trained on russian dataset SberQUAD'; base DeepPavlov/rubert-base-"
                           "cased); split not stated",
        "sberquad_splits_trained": SBERQUAD_TRAINED_UNKNOWN, "sberquad_metrics": False, "xquad_metrics": False,
        "excluded_contexts": {},
        "sberquad_evidence": {
            "card_config_script": "no split, no metrics, no config or script in the repository; author's datasets "
                                  "MilyaShams/sberquad_10k and sberquad-ru_50 were created in April 2025, after the "
                                  "model (October 2024), so they are not evidence",
            "membership_check": "+2.44 [0.10; 4.74] < +5",
            "decision": "diagnostic only (not in the experiment)"},
        "may_have_seen": "SberQuAD, split unknown",
    },
}


# Trained here (PLAN_NIR2.md, block 6, Задача 21; research/nir2_extension_protocol.md §4): the control model of the
# extension, not one of the five experiment models. scripts/nir2_train.py writes its weights to `directory` and
# its model.json once; the file hashes of model.json pin the weights (training on the GPU is not deterministic).
CTRL_DATA = {"train": "data/ctrl_train.jsonl", "sanity": "data/ctrl_sanity.jsonl",
             "accounting": "outputs/nir2/extension/data_manifest.json"}
TRAINED = {
    "mdeberta_ctrl": {
        "hf_id": None, "base_model": "microsoft/mdeberta-v3-base",
        "base_revision": "a0484667b22365f84929a935b5e50a51f71f159d",
        "directory": ".cache/qa_model/ctrl/mdeberta_ctrl", "pair": "mdeberta_squad2",
        "abstains": False, "origin": "multilingual mDeBERTa-v3-base fine-tuned here on Russian SberQuAD train "
                                     "questions with a known split (control model of the extension)",
        "license": "base microsoft/mdeberta-v3-base — MIT; weights trained here for the research run only, not "
                   "distributed",
        "finetuning_data": "data/ctrl_train.jsonl: SberQuAD train questions of the contexts of ranks 1–2000, of the "
                           "dev part of validation and of E_B (research/nir2_extension_protocol.md §3)",
        "trained_here": True, "training_data": CTRL_DATA,
        "sberquad_splits_trained": ["train: questions of the contexts of data/ctrl_train.jsonl"],
        "sberquad_metrics": True, "xquad_metrics": True, "excluded_contexts": {},
        "sberquad_evidence": {"card_config_script": "trained here on data/ctrl_train.jsonl (known split)",
                              "membership_check": "negative control, outputs/nir2/extension/membership_ctrl.json",
                              "decision": "control model of the extension: sberquad_val_eval, E_A, xquad_ru"},
        "may_have_seen": "CC-100 in mDeBERTa pretraining (no QA labels); SberQuAD train questions (not validation "
                         "questions) of 4377 contexts: ranks 1–2000, the dev part of validation and E_B "
                         "(data/ctrl_train.jsonl, 22355 questions; questions without the answer in the context are "
                         "left out by the alignment rule). Not seen: the contexts of sberquad_val_eval, E_A, XQuAD ru "
                         "and data/ctrl_sanity.jsonl, exactly and after normalisation (tests/test_nir2_extension.py)",
    },
}


def spec_of(name):
    for registry in (MODELS, DIAGNOSTIC, TRAINED):
        if name in registry:
            return registry[name]
    raise KeyError(name)


def model_dir(name):
    spec = spec_of(name)
    if name in TRAINED:
        return ROOT / spec["directory"]
    return CACHE / f"{spec['hf_id'].replace('/', '__')}@{spec['revision'][:12]}"


def record_path(name):
    return OUTPUT / name / "model.json"


def settings_sha256():
    return digest(canonical(SETTINGS))


def parameter_count(directory):
    from safetensors import safe_open
    path = directory / "model.safetensors"
    if not path.exists():
        import torch
        return sum(t.numel() for t in torch.load(directory / "pytorch_model.bin", map_location="cpu",
                                                 weights_only=True).values())
    total = 0
    with safe_open(str(path), "pt") as weights:
        for key in weights.keys():
            count = 1
            for size in weights.get_slice(key).get_shape():
                count *= size
            total += count
    return total


def download(name):
    """Pinned files once; their hashes are recorded once and must not change afterwards.

    The descriptive fields of model.json follow the registry (evidence and admission may be refined before
    Задача 10); the file hashes, parameter count and package versions of the first download are kept."""
    from huggingface_hub import hf_hub_download
    if name in TRAINED:
        raise SystemExit(f"{name} is trained here (scripts/nir2_train.py), not downloaded")
    spec, directory = spec_of(name), model_dir(name)
    for file in spec["files"]:
        hf_hub_download(spec["hf_id"], file, revision=spec["revision"], local_dir=directory)
    files = {f: {"sha256": digest((directory / f).read_bytes()), "bytes": (directory / f).stat().st_size}
             for f in spec["files"]}
    path = record_path(name)
    previous = json.loads(path.read_text(encoding="utf8")) if path.exists() else None
    if previous is not None and previous["files"] != files:
        raise SystemExit(f"{name}: model files differ from the recorded ones")
    document = {"schema": "nir2_model", "name": name, **{k: v for k, v in spec.items() if k != "files"},
                "files": files, "diagnostic_only": name in DIAGNOSTIC,
                "parameters": previous["parameters"] if previous else parameter_count(directory),
                "settings": SETTINGS, "settings_sha256": settings_sha256(),
                "url": f"https://huggingface.co/{spec['hf_id']}/tree/{spec['revision']}",
                "packages": previous["packages"] if previous else packages()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return document


def packages():
    return {p: version(p) for p in ("torch", "transformers", "tokenizers", "safetensors", "huggingface_hub")}


def verify_files(name):
    recorded = json.loads(record_path(name).read_text(encoding="utf8"))["files"]
    return [f for f, facts in recorded.items() if digest((model_dir(name) / f).read_bytes()) != facts["sha256"]]


def device_info(device):
    import torch
    info = {"device": device, "torch": torch.__version__, "torch_cuda": torch.version.cuda}
    if device == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cudnn"] = torch.backends.cudnn.version()
        try:
            info["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                            capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            info["driver"] = None
    return info


def pick_device(requested="cuda"):
    """'cuda' is required unless 'cpu' is asked for explicitly: no silent fallback to CPU."""
    import torch
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; the GPU is required (use --device cpu only as a fallback)")
    if requested not in ("cuda", "cpu"):
        raise SystemExit(f"unknown device {requested}")
    return requested


def choose(span, null_score, abstains, threshold=SETTINGS["null_threshold"]):
    """Final answer from the best span (start, end, score) or None and the minimal no-answer score."""
    if span is None or (abstains and null_score is not None and null_score > span[2] + threshold):
        return {"start": -1, "end": -1, "score": None if null_score is None else round(null_score, 4),
                "empty": True}
    return {"start": span[0], "end": span[1], "score": round(span[2], 4), "empty": False}


class Reader:
    """One model on one device; predict() takes (context, question) pairs."""

    def __init__(self, name, device="cuda"):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        problems = verify_files(name)
        if problems:
            raise SystemExit(f"{name}: model files changed: {problems}")
        self.name, self.spec, self.torch = name, spec_of(name), torch
        self.device = pick_device(device)
        torch.backends.cuda.matmul.allow_tf32 = SETTINGS["tf32"]
        torch.backends.cudnn.allow_tf32 = SETTINGS["tf32"]
        directory = model_dir(name)
        self.tokenizer = AutoTokenizer.from_pretrained(directory)
        if not self.tokenizer.is_fast:
            raise SystemExit(f"{name}: a fast tokenizer is required for character offsets")
        self.model = AutoModelForQuestionAnswering.from_pretrained(directory, dtype=torch.float32).eval()
        self.model.to(self.device)
        self.batch = BATCH_WINDOWS[self.device]

    def predict(self, pairs):
        encoded = self.tokenizer([q for _, q in pairs], [c for c, _ in pairs], truncation="only_second",
                                 max_length=SETTINGS["max_length"], stride=SETTINGS["stride"],
                                 return_overflowing_tokens=True, return_offsets_mapping=True,
                                 padding=SETTINGS["padding"])
        owners = encoded["overflow_to_sample_mapping"]
        best, null = [None] * len(pairs), [None] * len(pairs)
        names = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in encoded]
        cls = self.tokenizer.cls_token_id
        for begin in range(0, len(owners), self.batch):
            batch = {k: self.torch.tensor(encoded[k][begin:begin + self.batch], device=self.device) for k in names}
            with self.torch.inference_mode():
                output = self.model(**batch)
            starts, ends = output.start_logits.float().cpu().tolist(), output.end_logits.float().cpu().tolist()
            for row in range(len(starts)):
                window = begin + row
                owner = owners[window]
                span = best_span(starts[row], ends[row], encoded.sequence_ids(window), encoded["offset_mapping"][window])
                if span and (best[owner] is None or span[2] > best[owner][2]):
                    best[owner] = span
                ids = encoded["input_ids"][window]
                if cls in ids:
                    i = ids.index(cls)
                    score = starts[row][i] + ends[row][i]
                    null[owner] = score if null[owner] is None else min(null[owner], score)
        result = []
        for (context, _), span, null_score in zip(pairs, best, null):
            answer = choose(span, null_score, self.spec["abstains"])
            answer["text"] = "" if answer["empty"] else context[answer["start"]:answer["end"]]
            result.append(answer)
        return result
