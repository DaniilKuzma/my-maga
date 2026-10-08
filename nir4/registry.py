"""Registry of the complex (PLAN_NIR4.md, Задача 2; research/NIR4.md §4.2): models, corpora, admission, readers.

Models: the five of NIR-2 (nir2.models.MODELS), the control model mdeberta_ctrl and its two copies of NIR-3
(Задача 22), the new model of the protocol of semester 4 (NEW, PLAN_NIR4.md Задача 22; research/nir4_protocol.md §3)
and the fake model `stub` for tests without the GPU. nir2/models.py is not changed: the facts of a model are read from
its record model.json (revision, admission, excluded contexts), the copies from outputs/nir3/ctrl_seeds/, the new model
from outputs/nir4/models/ (its files under .cache/nir4_models/, downloaded once at the pinned revision by `download`;
its reader loads it without entering the registry of nir2/models.py).

Admission (NIR-2 §6.9, §9.1; protocol of NIR-3 §3): SberQuAD validation (dev and eval) by `sberquad_metrics` of the
record, XQuAD by `xquad_metrics`, E_A for the five models of the NIR-3 protocol; the demonstration corpus for every
model. The stub is admitted to the demonstration corpus and the dev part only: it never reads the evaluation corpora.

The stub is the fake model of tests/test_nir3_search.py made a registry model: it answers the first reference, except
an empty answer on a context that is not a context of the corpus and whose SHA-256 ends in 0–3 (a quarter of the
changed contexts); the margin of its signal is a function of the context hash. No weights, no randomness.
"""
from __future__ import annotations

import json
from pathlib import Path

from nir2 import models
from scripts.audit_sberquad import canonical, digest

ROOT = Path(__file__).resolve().parents[1]
NIR3_MANIFEST = ROOT / "research/nir3_manifest.json"
E_A = "outputs/nir2/extension/suites/sberquad_train_free_a/sources.jsonl"
TYDIQA_ON_E = ROOT / "outputs/nir2/extension/data_manifest.json"
FIVE_ON_E_A = ("mbert_squad1", "xlmr_large_squad2", "mdeberta_squad2", "mbert_tydiqa", "mdeberta_ctrl")
COPIES = ("mdeberta_ctrl_20261002", "mdeberta_ctrl_20261003")  # scripts/nir3_ctrl_seeds.py
COPY_RECORDS = ROOT / "outputs/nir3/ctrl_seeds/models"
READERS = ("nir3", "nir2")

# The new model of the protocol of semester 4, chosen by the admission rules of NIR-2 (research/NIR2.md §9; the rule of
# the choice and the candidates — research/nir4_protocol.md §3, outputs/nir4/eval/model_choice.json). Card facts read
# on 07.10.2026 at the pinned revision (the hash of its README.md is in model.json). The fields are those of the
# records of nir2/models.py, so the record has the same form.
NEW_RECORDS = ROOT / "outputs/nir4/models"
NEW_CACHE = ROOT / ".cache/nir4_models"
NEW = {
    "xlmr_base_squad2": {
        "hf_id": "deepset/xlm-roberta-base-squad2",
        "revision": "a5fab9908c8d856e8c583fd41ba6d92444e46477",
        "files": ["config.json", "model.safetensors", "sentencepiece.bpe.model", "tokenizer_config.json",
                  "special_tokens_map.json", "README.md"],
        "abstains": True, "origin": "multilingual XLM-RoBERTa base, English SQuAD 2.0 with no-answer questions",
        "license": "CC-BY-4.0",
        "finetuning_data": "SQuAD 2.0 train (card: 'Training data: SQuAD 2.0'; eval data: SQuAD 2.0 dev set, German "
                           "MLQA, German XQuAD)",
        "sberquad_splits_trained": [], "sberquad_metrics": True, "xquad_metrics": True, "excluded_contexts": {},
        "sberquad_evidence": models.NO_SBERQUAD,
        "may_have_seen": "CommonCrawl CC-100 in XLM-R pretraining (may contain the Wikipedia texts of SberQuAD and "
                         "XQuAD, no QA labels); SQuAD 2.0 train. German XQuAD used by the publisher for evaluation "
                         "only; XQuAD is a translation of SQuAD v1.1 dev, not train",
        "chosen_by": "research/nir4_protocol.md §3 (outputs/nir4/eval/model_choice.json)",
    },
}

STUB = "stub"
STUB_SETTINGS = {"rule": "tests/test_nir3_search.py::FakeReader", "wrong": "int(sha256(context)[-1], 16) < 4",
                 "margin": "round(int(sha256(context)[:4], 16) / 65535 - 0.5, 4)", "sources": "contexts of the corpus"}
STUB_CORPORA = ("demo", "sberquad_val_dev")

CORPORA = {
    "demo": {"file": "nir4/data/demo.jsonl", "role": "demonstration", "evaluation": False,
             "sha256": "575787f7601b77933c563ee511921e51353e5f63b3c567bf19783d5c7cae3537"},
    "sberquad_val_dev": {"file": "data/sberquad_val_dev.jsonl", "role": "development", "evaluation": False},
    "sberquad_val_eval": {"file": "data/sberquad_val_eval.jsonl", "role": "evaluation", "evaluation": True,
                          "questions": 3139, "contexts": 2468},
    "xquad_ru": {"file": "data/xquad_ru.jsonl", "role": "evaluation", "evaluation": True,
                 "questions": 1190, "contexts": 240},
    "sberquad_train_free": {"file": E_A, "role": "evaluation", "evaluation": True, "label": "E_A",
                            "questions": 10428, "contexts": 1978},
}


class RegistryError(ValueError):
    pass


# ---- models ------------------------------------------------------------------------------------------------

def model_names():
    return [*models.MODELS, *models.TRAINED, *COPIES, *NEW, STUB]


def origin(name):
    if name == STUB:
        return "stub"
    if name in models.MODELS:
        return "nir2"
    if name in models.TRAINED:
        return "nir2_trained"
    if name in COPIES:
        return "nir3_copy"
    if name in NEW:
        return "nir4"
    raise RegistryError(f"неизвестная модель {name!r}; есть: {', '.join(model_names())}")


def record_path(name):
    kind = origin(name)
    if kind == "stub":
        return None
    if kind == "nir4":
        return NEW_RECORDS / name / "model.json"
    return COPY_RECORDS / name / "model.json" if name in COPIES else models.record_path(name)


def record(name):
    path = record_path(name)
    if path is None:
        return None
    if not path.exists():
        raise RegistryError(f"нет записи модели {name}: {path.relative_to(ROOT).as_posix()}")
    return json.loads(path.read_text(encoding="utf8"))


def needs_gpu(name):
    return origin(name) != "stub"


def admitted(name, corpus):
    """(admitted, reason) of the model on the corpus."""
    if corpus not in CORPORA:
        raise RegistryError(f"неизвестный корпус {corpus!r}; есть: {', '.join(CORPORA)}")
    if origin(name) == "stub":
        if corpus in STUB_CORPORA:
            return True, "подставная модель: демонстрационный корпус и dev"
        return False, "подставная модель допущена только к корпусам " + ", ".join(STUB_CORPORA)
    if corpus == "demo":
        return True, "демонстрационный корпус открыт всем моделям"
    if corpus == "sberquad_train_free":
        if name in FIVE_ON_E_A:
            return True, "пять моделей протокола НИР-3 на E_A"
        return False, "на E_A допущены только " + ", ".join(FIVE_ON_E_A) + " (протокол НИР-3 §3)"
    field = "xquad_metrics" if corpus == "xquad_ru" else "sberquad_metrics"
    if record(name)[field]:
        return True, f"{field} в записи модели"
    return False, f"в записи модели {field} = false (допуск НИР-2 §6.9, §9.1)"


def excluded_contexts(name, corpus):
    """SHA-256 of the contexts of the corpus the model is not run on (the rule of scripts/nir3_eval.py)."""
    if origin(name) == "stub":
        return set()
    excluded = set(record(name)["excluded_contexts"].get(corpus, []))
    if name == "mbert_tydiqa" and corpus == "sberquad_train_free":
        excluded |= set(json.loads(TYDIQA_ON_E.read_text(encoding="utf8"))["tydiqa_on_E"]["excluded_contexts_sha256"])
    return excluded


def stub_settings_sha256():
    return digest(canonical(STUB_SETTINGS))


def oracle_identity(name):
    """The model part of the cache key of nir3/oracle.py (stages search and minimize): as nir3.oracle.identity_of."""
    from nir3 import adapter, oracle
    if origin(name) == "stub":
        return {"model": STUB, "revision": "0", "settings_sha256": stub_settings_sha256(), "signal": oracle.SIGNAL}
    return {"model": name, "revision": record(name)["revision"], "settings_sha256": adapter.settings_sha256(),
            "signal": oracle.SIGNAL}


def runner_identity(name, reader="nir3"):
    """The model part of the key and fingerprint of nir2/runner.py (stage test). Reader nir2: as
    nir2.runner.model_identity (the records of NIR-2); reader nir3: the same with the settings and the code hash of
    the NIR-3 adapter, as scripts/nir3_regression.py::identity. The stub answers alike with either reader."""
    if reader not in READERS:
        raise RegistryError(f"неизвестный читатель {reader!r}; есть: {', '.join(READERS)}")
    if origin(name) == "stub":
        return {"model": STUB, "revision": "0", "hf_id": None, "files_sha256": {},
                "settings_sha256": stub_settings_sha256()}
    facts = record(name)
    base = {"model": name, "revision": facts["revision"], "hf_id": facts["hf_id"],
            "files_sha256": {f: v["sha256"] for f, v in facts["files"].items()},
            "settings_sha256": models.settings_sha256()}
    if reader == "nir2":
        return base
    from nir3 import adapter
    return {**base, "settings_sha256": adapter.settings_sha256(), "adapter": "nir3/adapter.py",
            "adapter_sha256": digest((ROOT / "nir3/adapter.py").read_bytes())}


def adapter_sha256(name, reader="nir3"):
    """The hash of the code of the adapter the answers of the model come from — a part of the directory of the
    prediction cache (PLAN_REVIEW_FIXES.md, Задача 5): "stub" for the stub, nir3/adapter.py for the reader nir3,
    nir2/models.py for the reader nir2."""
    if reader not in READERS:
        raise RegistryError(f"неизвестный читатель {reader!r}; есть: {', '.join(READERS)}")
    if origin(name) == "stub":
        return "stub"
    return digest((ROOT / ("nir3/adapter.py" if reader == "nir3" else "nir2/models.py")).read_bytes())


class LazyReader:
    """A reader loaded on the first pair it must answer, after `before` (the check of the card): answers taken from the
    cache never load the model."""

    def __init__(self, load, before=None):
        self._load, self._before, self._reader = load, before, None

    @property
    def loaded(self):
        return self._reader is not None

    def get(self):
        if self._reader is None:
            if self._before is not None:
                self._before()
            self._reader = self._load()
        return self._reader

    def predict_with_signal(self, pairs, golds=None):
        return self.get().predict_with_signal(pairs, golds)

    def predict(self, pairs):
        return self.get().predict(pairs)


def oracle(name, device="cuda", cache_dir=None, rows=(), before_load=None):
    """The oracle of NIR-3 (stages search and minimize) for the model: its cache under `cache_dir`; the reader of the
    NIR-3 adapter, or the stub (which needs the rows of the corpus), loaded on the first missing answer after
    `before_load`."""
    from nir3 import oracle as nir3_oracle
    reader = LazyReader(lambda: make_reader(name, "nir3", device, rows), before_load)
    return nir3_oracle.Oracle(name, device, cache_dir=cache_dir or nir3_oracle.CACHE, reader=reader,
                              identity=oracle_identity(name), adapter_sha256=adapter_sha256(name, "nir3"))


def make_reader(name, reader="nir3", device="cuda", rows=()):
    """The reader of the model: nir3.adapter.Reader or nir2.models.Reader (weights checked, GPU by default), or the
    stub, which needs the rows of the corpus (their contexts are the sources it always answers correctly)."""
    if origin(name) == "stub":
        return StubReader(rows)
    if origin(name) == "nir4":
        return new_reader(name, reader, device)
    if origin(name) == "nir3_copy":
        from scripts import nir3_ctrl_seeds
        nir3_ctrl_seeds.register()  # the copies in the registry of nir2/models.py for this process, as in NIR-3
    if reader == "nir3":
        from nir3 import adapter
        return adapter.Reader(name, device)
    return models.Reader(name, device)


# ---- the new model of semester 4 ---------------------------------------------------------------------------

def new_dir(name):
    spec = NEW[name]
    return NEW_CACHE / f"{spec['hf_id'].replace('/', '__')}@{spec['revision'][:12]}"


def new_files_changed(name):
    """The files of the new model whose SHA-256 differs from its record (a missing file counts as changed)."""
    recorded = record(name)["files"]
    directory = new_dir(name)
    return [f for f, facts in recorded.items()
            if not (directory / f).exists() or digest((directory / f).read_bytes()) != facts["sha256"]]


def download(name):
    """The pinned files of the new model once, and its record outputs/nir4/models/<name>/model.json in the form of the
    records of nir2/models.py::download. A second call checks the files against the record and does not rewrite it."""
    from huggingface_hub import hf_hub_download
    if origin(name) != "nir4":
        raise RegistryError(f"{name}: загружается только новая модель семестра 4 ({', '.join(NEW)})")
    spec, directory = NEW[name], new_dir(name)
    for file in spec["files"]:
        hf_hub_download(spec["hf_id"], file, revision=spec["revision"], local_dir=directory)
    files = {f: {"sha256": digest((directory / f).read_bytes()), "bytes": (directory / f).stat().st_size}
             for f in spec["files"]}
    path = record_path(name)
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf8"))
        if previous["files"] != files:
            raise RegistryError(f"{name}: файлы модели отличаются от записанных")
        return previous
    document = {"schema": "nir2_model", "name": name, "registry": "nir4",
                **{k: v for k, v in spec.items() if k != "files"}, "files": files, "diagnostic_only": False,
                "parameters": models.parameter_count(directory), "settings": models.SETTINGS,
                "settings_sha256": models.settings_sha256(),
                "url": f"https://huggingface.co/{spec['hf_id']}/tree/{spec['revision']}",
                "packages": models.packages()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(document, ensure_ascii=False, indent=1) + "\n").encode("utf8"))
    return document


def load_new(reader, name, device):
    """nir2.models.Reader.__init__ for the new model: the files checked against its record, the spec and the directory
    of this registry. The adapters and their settings are those of NIR-2 and NIR-3 unchanged."""
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    changed = new_files_changed(name)
    if changed:
        raise RegistryError(f"{name}: файлы модели изменены или отсутствуют: {changed} "
                            "(python scripts/nir4_protocol.py model --download)")
    reader.name, reader.spec, reader.torch = name, record(name), torch
    reader.device = models.pick_device(device)
    torch.backends.cuda.matmul.allow_tf32 = models.SETTINGS["tf32"]
    torch.backends.cudnn.allow_tf32 = models.SETTINGS["tf32"]
    directory = new_dir(name)
    reader.tokenizer = AutoTokenizer.from_pretrained(directory)
    if not reader.tokenizer.is_fast:
        raise RegistryError(f"{name}: для смещений символов нужен быстрый токенизатор")
    reader.model = AutoModelForQuestionAnswering.from_pretrained(directory, dtype=torch.float32).eval()
    reader.model.to(reader.device)
    reader.batch = models.BATCH_WINDOWS[reader.device]


def new_reader(name, reader="nir3", device="cuda"):
    """The reader of the new model: the adapter of NIR-3 (or of NIR-2) on its own files."""
    from nir3 import adapter

    class Nir3Reader(adapter.Reader):
        def __init__(self, name, device="cuda"):
            load_new(self, name, device)

    class Nir2Reader(models.Reader):
        def __init__(self, name, device="cuda"):
            load_new(self, name, device)

    return (Nir3Reader if reader == "nir3" else Nir2Reader)(name, device)


class StubReader:
    """Deterministic answers without weights; predict_with_signal for nir3/oracle.py, predict for nir2/runner.py."""

    def __init__(self, rows=()):
        self.sources = {row["context"] for row in rows}
        self.answers = {}
        for row in rows:
            known = self.answers.setdefault(row["question"], [])
            for text in row["answers"]["text"]:
                if text not in known:
                    known.append(text)
        self.pairs = 0

    @staticmethod
    def wrong(context):
        return int(digest(context)[-1], 16) < 4

    @staticmethod
    def margin(context):
        return round(int(digest(context)[:4], 16) / 65535 - 0.5, 4)

    def answer(self, context, references):
        if not references or (self.wrong(context) and context not in self.sources):
            return {"text": "", "start": -1, "end": -1, "score": 0.0, "empty": True}
        text, start = references[0]
        return {"text": text, "start": start, "end": start + len(text), "score": 1.0, "empty": False}

    def predict_with_signal(self, pairs, golds):
        self.pairs += len(pairs)
        result = []
        for (context, _), references in zip(pairs, golds):
            margin = self.margin(context)
            result.append((self.answer(context, references),
                           {"gold": 1.0, "competitor": 1.0 + margin, "abstain": None, "margin": margin}))
        return result

    def located(self, context, question):
        """The first reference text of the question found in the context: exactly, else ignoring case."""
        lowered = context.lower()
        same_length = len(lowered) == len(context)  # else offsets in the lowered text are not offsets of the context
        for text in filter(None, self.answers.get(question, [])):
            start = context.find(text)
            if start < 0 and same_length:
                start = lowered.find(text.lower())
            if start >= 0:
                return [(context[start:start + len(text)], start)]
        return []

    def predict(self, pairs):
        self.pairs += len(pairs)
        return [self.answer(context, self.located(context, question)) for context, question in pairs]


# ---- corpora -----------------------------------------------------------------------------------------------

def corpus_path(corpus):
    if corpus not in CORPORA:
        raise RegistryError(f"неизвестный корпус {corpus!r}; есть: {', '.join(CORPORA)}")
    return ROOT / CORPORA[corpus]["file"]


def expected_sha256(corpus):
    """The pinned SHA-256 of the corpus file: of the registry for the demonstration corpus, of the frozen part of the
    NIR-3 manifest for the corpora of NIR-2 and NIR-3."""
    if "sha256" in CORPORA[corpus]:
        return CORPORA[corpus]["sha256"]
    frozen = json.loads(NIR3_MANIFEST.read_text(encoding="utf8"))["frozen"]["data_sha256"]
    return frozen[CORPORA[corpus]["file"]]


def check_corpus(corpus):
    """The SHA-256 of the corpus file if it matches the pin; RegistryError otherwise."""
    path = corpus_path(corpus)
    if not path.exists():
        raise RegistryError(f"нет файла корпуса {corpus}: {CORPORA[corpus]['file']}")
    actual = digest(path.read_bytes())
    if actual != expected_sha256(corpus):
        raise RegistryError(f"файл корпуса {corpus} изменён: SHA-256 {actual[:12]}… вместо "
                            f"{expected_sha256(corpus)[:12]}…")
    return actual


def rows_of(corpus):
    """Rows of the corpus file in order (the file is checked against its pin first)."""
    check_corpus(corpus)
    lines = corpus_path(corpus).read_text(encoding="utf8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]
