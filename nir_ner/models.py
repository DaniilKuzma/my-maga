"""NER models of the experiment (PLAN_NER.md, Задача 3; research/NER.md §3).

The models were chosen by the rule of research/NER.md §3.1, written before the search; the candidates and the reasons
are outputs/ner/models/candidates.json. Every model gives triples (type, start, end) in characters of the text of a
window (research/NER.md §4.1–4.2) through `Model.predict`; the types are mapped by the type map of its record.

- Natasha — the NewsNERTagger of the pilot (nir2/ner.py::NatashaNER) on the CPU; its spans as they are. The tagger
  reads the whole text as one sequence of words (research/NER.md §4.1).
- Transformers — a token classification model of Hugging Face at a pinned commit, files in .cache/ner_models/<name>/
  with their SHA-256 checked before loading, on the GPU by default (float32). When the text of a window has more
  tokens than fit into max_length, its tokens are cut into windows that
  overlap by `stride` tokens (nir3/adapter.py::window_spans, as the adapter of NIR-3); the text is encoded once with
  the special tokens of the model, every window keeps them around its content tokens and is padded to max_length, so
  its input does not depend on other texts. The label of a token
  comes from the window where the token is farthest from the window edge. Offsets are checked: inside the text,
  non-decreasing, every non-space character covered by a token (OffsetError otherwise).
  Entities are built over words (`word_ids` of the tokenizer): the label of a word is the label of its first token
  ("first" aggregation); B-T or I-T after another type starts an entity of type T, I-T continues it, O ends it. The
  span runs from the start of the first word to the end of the last one; whitespace and punctuation (Unicode P*) at
  its edges are trimmed, because a word of the tokenizer may hold the punctuation after it.
"""
from __future__ import annotations

import json
from pathlib import Path
import unicodedata

from nir_ner import definitions
from scripts.audit_sberquad import canonical, digest

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / ".cache/ner_models"
RECORDS = ROOT / "outputs/ner/models"
SETTINGS = {"max_length": 512, "stride": 128, "dtype": "float32", "aggregation": "first token of a word, BIO over words",
            "trim": "whitespace and Unicode P* at the edges of a span"}
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")

# The chosen models (research/NER.md §3.2). training — by the model card; corpus — the training corpus for the rule
# «one model per corpus».
MODELS = {
    "natasha": {
        "kind": "natasha", "source": "natasha 1.6.0 NewsNERTagger (slovnet 0.6.0, navec 0.10.0)",
        "license": "MIT", "corpus": "Nerus",
        "training": "Nerus: Lenta.ru news annotated by the teacher Slovnet BERT NER; the teacher saw FactRuEval-2016 "
                    "(02_bert_ner of Slovnet), the developers evaluate the model on FactRuEval (research/NIR2.md §27)",
        "factrueval_testset": "unknown — mark: the teacher was trained with FactRuEval as a second set",
        "type_map": {"PER": "PER", "LOC": "LOC", "ORG": "ORG"}, "device": "cpu",
        "package_files": ["data/model/slovnet_ner_news_v1.tar", "data/emb/navec_news_v1_1B_250K_300d_100q.tar"]},
    "wikineural_mbert": {
        "kind": "transformer", "hf_id": "Babelscape/wikineural-multilingual-ner",
        "revision": "bed6ee7a45d2827b6c90a4fd7983f0241ae0a5c1", "license": "cc-by-nc-sa-4.0 (non-commercial)",
        "corpus": "WikiNEuRal", "training": "WikiNEuRal: Wikipedia, silver annotation, 9 languages including Russian "
                                           "(mBERT fine-tuned on all of them)",
        "factrueval_testset": "no (Wikipedia data)",
        "type_map": {"PER": "PER", "ORG": "ORG", "LOC": "LOC"}, "device": "cuda",
        "files": ["config.json", "model.safetensors", "vocab.txt", *TOKENIZER_FILES]},
    "xlmr_large_wikiann": {
        "kind": "transformer", "hf_id": "julian-schelb/roberta-ner-multilingual",
        "revision": "d0a19147f3bb0065c8091459e3d35405ce9d48da", "license": "MIT", "corpus": "WikiANN",
        "training": "WikiANN: Wikipedia, 21 languages including Russian (XLM-RoBERTa large fine-tuned)",
        "factrueval_testset": "no (Wikipedia data)",
        "type_map": {"PER": "PER", "ORG": "ORG", "LOC": "LOC"}, "device": "cuda",
        "files": ["config.json", "model.safetensors", *TOKENIZER_FILES]},
    "rubert_collection3": {
        "kind": "transformer", "hf_id": "viktor-shcherb/sberbank-rubert-base-collection3",
        "revision": "65ccbf8d2d25229c3858631bb24bb794c0c6907c", "license": "apache-2.0", "corpus": "Collection3",
        "training": "Collection3 (RCC-MSU): Russian news with PER, LOC, ORG (sberbank-ai/ruBert-base fine-tuned)",
        "factrueval_testset": "no (Collection3 is another corpus)",
        "type_map": {"PER": "PER", "ORG": "ORG", "LOC": "LOC"}, "device": "cuda",
        "files": ["config.json", "model.safetensors", "vocab.txt", *TOKENIZER_FILES]},
}
TRANSFORMERS = tuple(n for n, s in MODELS.items() if s["kind"] == "transformer")


class OffsetError(ValueError):
    pass


def model_dir(name):
    return WEIGHTS / name


def record_path(name):
    return RECORDS / f"{name}.json"


def record(name):
    return json.loads(record_path(name).read_text(encoding="utf8"))


def natasha_files():
    """{relative path: absolute path} of the packaged weights of Natasha."""
    import natasha
    base = Path(natasha.__file__).parent
    return {f: base / f for f in MODELS["natasha"]["package_files"]}


def files_sha256(name):
    """{file: SHA-256} of the weights of a model as they lie on disk."""
    if MODELS[name]["kind"] == "natasha":
        return {f: digest(p.read_bytes()) for f, p in natasha_files().items()}
    return {f: digest((model_dir(name) / f).read_bytes()) for f in MODELS[name]["files"]}


def download(name):
    """The files of a transformer at its pinned commit into .cache/ner_models/<name>/."""
    from huggingface_hub import hf_hub_download
    spec = MODELS[name]
    directory = model_dir(name)
    directory.mkdir(parents=True, exist_ok=True)
    for file in spec["files"]:
        if not (directory / file).exists():
            hf_hub_download(spec["hf_id"], file, revision=spec["revision"], local_dir=directory)
    return files_sha256(name)


def check_files(name):
    """The files of a model must have the SHA-256 of its record."""
    recorded = record(name)["files_sha256"]
    actual = files_sha256(name)
    if actual != recorded:
        changed = sorted(f for f in recorded if actual.get(f) != recorded[f])
        raise ValueError(f"{name}: the files differ from the record: {changed}")


def identity(name):
    """The model part of a cache key: name, version, settings of the adapter, SHA-256 of the weights."""
    spec = MODELS[name]
    version = spec.get("revision") or spec["source"]
    settings = SETTINGS if spec["kind"] == "transformer" else {}
    return {"model": name, "version": version, "settings_sha256": digest(canonical(settings)),
            "files_sha256": digest(canonical(record(name)["files_sha256"]))}


# ---- decoding (pure functions, tested on synthetic inputs) ------------------------------------------------------

def check_offsets(text, offsets):
    """Token offsets of the content tokens: inside the text, non-decreasing starts, every non-space character
    covered. Returns the number of tokens; raises OffsetError."""
    last, covered = 0, [False] * len(text)
    for start, end in offsets:
        if not 0 <= start <= end <= len(text) or start < last:
            raise OffsetError(f"bad offset {start}:{end} after {last} in a text of {len(text)}")
        last = start
        for i in range(start, end):
            covered[i] = True
    lost = [i for i, c in enumerate(text) if not c.isspace() and not covered[i]]
    if lost:
        raise OffsetError(f"{len(lost)} characters not covered by any token, first at {lost[0]}")
    return len(offsets)


def trim(text, start, end):
    """The span without whitespace and Unicode P* at its edges; None if nothing is left."""
    def strip(c):
        return c.isspace() or unicodedata.category(c).startswith("P")
    while start < end and strip(text[start]):
        start += 1
    while end > start and strip(text[end - 1]):
        end -= 1
    return (start, end) if start < end else None


def split_label(label):
    """("B" / "I" / "O", type) of a BIO label; a label without a prefix is an inside label."""
    if label == "O":
        return "O", None
    if len(label) > 2 and label[1] == "-" and label[0] in "BIES":
        prefix = {"B": "B", "S": "B", "I": "I", "E": "I"}[label[0]]
        return prefix, label[2:]
    return "I", label


def decode(text, offsets, word_ids, labels):
    """Entity spans {type, start, end} from the labels of the content tokens (strings), their offsets and word ids."""
    words = []  # [start, end, label of the first token]
    index = {}
    for (start, end), word, label in zip(offsets, word_ids, labels):
        if word is None:
            continue
        if word not in index:
            index[word] = len(words)
            words.append([start, end, label])
        else:
            entry = words[index[word]]
            entry[0], entry[1] = min(entry[0], start), max(entry[1], end)
    spans, current = [], None
    for start, end, label in words:
        prefix, kind = split_label(label)
        if prefix == "O":
            current = None
            continue
        if prefix == "I" and current is not None and current["type"] == kind:
            current["end"] = end
            continue
        current = {"type": kind, "start": start, "end": end}
        spans.append(current)
    result = []
    for span in spans:
        trimmed = trim(text, span["start"], span["end"])
        if trimmed:
            result.append({"type": span["type"], "start": trimmed[0], "end": trimmed[1]})
    return result


def central_choice(count, windows):
    """For every content token the index of the window where it is farthest from the window edge (the first such)."""
    best = [None] * count
    for w, (begin, end) in enumerate(windows):
        for i in range(begin, end):
            margin = min(i - begin, end - 1 - i)
            if best[i] is None or margin > best[i][0]:
                best[i] = (margin, w)
    return [b[1] for b in best]


# ---- models ---------------------------------------------------------------------------------------------------

class Natasha:
    def __init__(self):
        from nir2.ner import NatashaNER
        self.name, self.spec = "natasha", MODELS["natasha"]
        self.tagger = NatashaNER()
        self.long_texts = 0

    def spans(self, text):
        return [{"type": s["type"], "start": s["start"], "end": s["stop"]} for s in self.tagger(text)]

    def predict(self, text):
        return definitions.predictions(self.spans(text), self.spec["type_map"], len(text))


class Transformer:
    def __init__(self, name, device="cuda", settings=SETTINGS):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        self.name, self.spec, self.settings, self.device = name, MODELS[name], settings, device
        check_files(name)
        directory = model_dir(name)
        self.tokenizer = AutoTokenizer.from_pretrained(directory)
        if not self.tokenizer.is_fast:
            raise OffsetError(f"{name}: no fast tokenizer, no offsets")
        self.model = AutoModelForTokenClassification.from_pretrained(directory, dtype=torch.float32).to(device).eval()
        self.labels = {int(k): v for k, v in self.model.config.id2label.items()}
        self.torch = torch
        self.long_texts = 0  # texts cut into more than one token window

    def token_labels(self, encoding):
        """Labels of the content tokens of one text encoded with its special tokens (`encoding`), window by window:
        every window keeps the special tokens before and after the content (sequence id None) and at most
        max_length - (their number) content tokens, as nir3/adapter.py::encode does for a pair."""
        from nir3.adapter import window_spans
        torch, length = self.torch, self.settings["max_length"]
        sequence = encoding.sequence_ids(0)
        content = [i for i, s in enumerate(sequence) if s == 0]
        if content != list(range(content[0], content[-1] + 1)):
            raise OffsetError(f"{self.name}: the content tokens are not contiguous")
        prefix, suffix = list(range(content[0])), list(range(content[-1] + 1, len(sequence)))
        ids = encoding["input_ids"]
        windows = window_spans(len(content), length - len(prefix) - len(suffix), self.settings["stride"])
        if len(windows) > 1:
            self.long_texts += 1
        typed = "token_type_ids" in encoding
        batch = {"input_ids": [], "attention_mask": [], **({"token_type_ids": []} if typed else {})}
        for begin, end in windows:
            keep = prefix + content[begin:end] + suffix
            pad = length - len(keep)
            batch["input_ids"].append([ids[k] for k in keep] + [self.tokenizer.pad_token_id] * pad)
            batch["attention_mask"].append([1] * len(keep) + [0] * pad)
            if typed:
                batch["token_type_ids"].append([encoding["token_type_ids"][k] for k in keep]
                                               + [self.tokenizer.pad_token_type_id] * pad)
        with torch.no_grad():
            logits = self.model(**{k: torch.tensor(v, device=self.device) for k, v in batch.items()}).logits
        best = logits.argmax(-1).tolist()
        choice = central_choice(len(content), windows)
        return [self.labels[best[w][len(prefix) + i - windows[w][0]]] for i, w in enumerate(choice)]

    def spans(self, text):
        if not text.strip():
            return []
        encoding = self.tokenizer(text, truncation=False, return_offsets_mapping=True, verbose=False)
        sequence = encoding.sequence_ids(0)
        content = [i for i, s in enumerate(sequence) if s == 0]
        offsets = [tuple(encoding["offset_mapping"][i]) for i in content]
        check_offsets(text, offsets)
        words = encoding.word_ids(0)
        return decode(text, offsets, [words[i] for i in content], self.token_labels(encoding))

    def predict(self, text):
        return definitions.predictions(self.spans(text), self.spec["type_map"], len(text))


def load(name, device=None):
    spec = MODELS[name]
    if spec["kind"] == "natasha":
        return Natasha()
    return Transformer(name, device or spec["device"])
