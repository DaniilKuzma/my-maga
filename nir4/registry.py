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

Out of the protocol (second review, finding 11; PLAN_SECOND_REVIEW.md, Задача 17): a model of the user (settings
`custom_model`: a Hugging Face id, a pinned commit, abstains) and a corpus of the user (settings `corpus_file`: JSONL rows
of the project or a SQuAD JSON). The model is downloaded once at its commit into .cache/nir4_models/custom/<hf_id>@<rev12>
(the same files already under .cache are copied, not downloaded), its record nir4_model.json there holds the SHA-256 of
its files; a fast tokenizer and an AutoModelForQuestionAnswering are required; the readers are the adapters of NIR-2 and
NIR-3 unchanged. The corpus is brought to the rows of the project in .cache/nir4_corpora/<sha16>.jsonl (sha16 — of the
file given). Their names in normalized settings are custom__<hf_id with __>@<rev12> and custom__<sha16>. Such a run is
out of the protocol: its familiarity with the corpus is not checked (out_of_protocol), and a model of the user reads the
evaluation corpora only with that mark.

Generative models (PLAN_NIR4_FINISH.md, Задача 2): the model of the check on an LLM of the second review (LLM: its
record outputs/nir4/review2/llm/model.json, research/llm_protocol.md) and a generative model of the user (`custom_model`
with "kind": "generative": hf_id, a pinned commit, quantization "nf4" or null; its files under .cache/nir4_llm/<hf_id>@
<rev12> as those of the LLM, its record with their SHA-256 under .cache/nir4_models/custom/; out of the protocol). Their
reader is `llm` (nir4/llm_reader.py: the request, decoding, postprocessing and cache of nir4/llm.py); they have no signal
of logits, so S3 and S4 are refused (nir4/settings.py). The LLM is admitted to every corpus of the registry and runs on
all contexts (research/llm_protocol.md §5: no exclusions).

The stub is the fake model of tests/test_nir3_search.py made a registry model: it answers the first reference, except
an empty answer on a context that is not a context of the corpus and whose SHA-256 ends in 0–3 (a quarter of the
changed contexts); the margin of its signal is a function of the context hash. No weights, no randomness.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil

from nir2 import models
from scripts.audit_sberquad import canonical, digest

ROOT = Path(__file__).resolve().parents[1]
NIR3_MANIFEST = ROOT / "research/nir3_manifest.json"
E_A = "outputs/nir2/extension/suites/sberquad_train_free_a/sources.jsonl"
TYDIQA_ON_E = ROOT / "outputs/nir2/extension/data_manifest.json"
FIVE_ON_E_A = ("mbert_squad1", "xlmr_large_squad2", "mdeberta_squad2", "mbert_tydiqa", "mdeberta_ctrl")
COPIES = ("mdeberta_ctrl_20261002", "mdeberta_ctrl_20261003")  # scripts/nir3_ctrl_seeds.py
COPY_RECORDS = ROOT / "outputs/nir3/ctrl_seeds/models"
READERS = ("nir3", "nir2", "llm")  # llm — the reader of a generative model (PLAN_NIR4_FINISH.md, Задача 2)
LLM = "qwen2.5-7b-instruct-nf4"  # the model of the check on an LLM (second review, Задачи 14–15; nir4/llm.py::CANDIDATES)
GENERATIVE_MARK = "__gen-"  # in the name of a generative model of the user: custom__<hf_id>@<rev12>__gen-<nf4|bf16>
LLM_CODE = ("nir4/llm.py", "nir4/llm_reader.py")  # the code of the reader llm
LLM_RECORD = ROOT / "outputs/nir4/review2/llm/model.json"  # = nir4.llm.RECORD (tested): the report reads no code of llm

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


CUSTOM = "custom"  # the value of `model` or `corpus` in a settings file for a model or a corpus of the user
CUSTOM_PREFIX = "custom__"
CUSTOM_CACHE = NEW_CACHE / "custom"
CUSTOM_RECORD = "nir4_model.json"
CUSTOM_CORPORA = ROOT / ".cache/nir4_corpora"
HF_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
REVISION = re.compile(r"[0-9a-f]{40}")
# the files a model for extractive QA needs (weights in safetensors, else in pytorch_model*.bin)
CUSTOM_FILES = re.compile(r"(config\.json|tokenizer\.json|tokenizer_config\.json|special_tokens_map\.json|"
                          r"added_tokens\.json|vocab\.txt|vocab\.json|merges\.txt|sentencepiece\.bpe\.model|"
                          r"spiece\.model|README\.md)")
OUT_OF_PROTOCOL = "вне протокола: знакомство модели с корпусом не проверено"
CLONE_COMMAND = "git clone -c core.autocrlf=false https://github.com/DaniilKuzma/my-maga.git"  # = nir4/doctor.py::CLONE


class RegistryError(ValueError):
    pass


# ---- models ------------------------------------------------------------------------------------------------

def model_names():
    return [*models.MODELS, *models.TRAINED, *COPIES, *NEW, LLM, STUB]


CUSTOM_TAIL = re.compile(r"@[0-9a-f]{12}(" + re.escape(GENERATIVE_MARK) + r"(nf4|bf16))?")


def generative(name):
    """A generative model: the LLM of the second review or a generative model of the user. The kind of a model of the
    user is that of its `custom_model` (custom_name): the name ends in @<commit>__gen-<quantization> only for
    "kind": "generative" — read after the commit, not as a substring of the name, so an extractive model whose hf_id
    holds __gen- stays extractive (THIRD_REVIEW.md, finding 5)."""
    if name == LLM:
        return True
    if not (isinstance(name, str) and name.startswith(CUSTOM_PREFIX) and "@" in name):
        return False
    tail = CUSTOM_TAIL.fullmatch(name[name.rindex("@"):])
    return bool(tail and tail.group(1))


def origin(name):
    if name == STUB:
        return "stub"
    if isinstance(name, str) and name.startswith(CUSTOM_PREFIX):
        return "custom"
    if name in models.MODELS:
        return "nir2"
    if name in models.TRAINED:
        return "nir2_trained"
    if name in COPIES:
        return "nir3_copy"
    if name in NEW:
        return "nir4"
    if name == LLM:
        return "llm"
    raise RegistryError(f"неизвестная модель {name!r}; есть: {', '.join(model_names())}")


def record_path(name):
    kind = origin(name)
    if kind == "stub":
        return None
    if kind == "nir4":
        return NEW_RECORDS / name / "model.json"
    if kind == "llm":
        return LLM_RECORD
    if kind == "custom":
        return custom_dir(name) / CUSTOM_RECORD
    return COPY_RECORDS / name / "model.json" if name in COPIES else models.record_path(name)


def record(name):
    path = record_path(name)
    if path is None:
        return None
    if not path.exists():
        if origin(name) == "custom":
            raise RegistryError(f"своя модель {name} не загружена: python scripts/nir4.py model <файл настроек>")
        raise RegistryError(f"нет записи модели {name}: {path.relative_to(ROOT).as_posix()}")
    return json.loads(path.read_text(encoding="utf8"))


def needs_gpu(name):
    return origin(name) != "stub"


def admitted(name, corpus):
    """(admitted, reason) of the model on the corpus. A model or a corpus of the user is admitted out of the protocol
    (second review, Задача 17): a model of the user reads every corpus, the evaluation ones with that mark."""
    if is_custom_corpus(corpus):
        return True, f"свой корпус — {OUT_OF_PROTOCOL}"
    if corpus not in CORPORA:
        raise RegistryError(f"неизвестный корпус {corpus!r}; есть: {', '.join(CORPORA)}")
    if origin(name) == "custom":
        return True, f"своя модель — {OUT_OF_PROTOCOL}"
    if origin(name) == "llm":
        return True, "модель проверки на LLM (research/llm_protocol.md §5) открыта всем корпусам реестра"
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
    if origin(name) in ("stub", "custom", "llm"):
        return set()
    excluded = set(record(name)["excluded_contexts"].get(corpus, []))
    if name == "mbert_tydiqa" and corpus == "sberquad_train_free":
        excluded |= set(json.loads(TYDIQA_ON_E.read_text(encoding="utf8"))["tydiqa_on_E"]["excluded_contexts_sha256"])
    return excluded


def stub_settings_sha256():
    return digest(canonical(STUB_SETTINGS))


def llm_facts(name):
    """The facts of a generative model in the form of nir4/llm.py (name, hf_id, revision, quantization, files,
    chat_template_sha256, eos_token_id): the record of the LLM or of a generative model of the user."""
    if not generative(name):
        raise RegistryError(f"{name}: не генеративная модель")
    return record(name)


def llm_settings_sha256(name):
    from nir4 import llm
    return llm.settings_sha256(llm_facts(name))


LLM_OUT_OF_PROTOCOL = ("вне протокола LLM (research/llm_protocol.md §5): протокол проверки на LLM — только ALLOW-тесты "
                       "S2, без слоёв DEFER и B и цепочек")


def min_free_mib(name):
    """The free video memory a generative model needs before it is loaded (its record), else None."""
    if not generative(name):
        return None
    facts = llm_facts(name)
    return facts.get("min_free_mib_before_load", facts.get("min_free_mib"))


def oracle_identity(name):
    """The model part of the cache key of nir3/oracle.py (stages search and minimize): as nir3.oracle.identity_of; a
    generative model has no signal (S3 and S4 are refused)."""
    from nir3 import adapter, oracle
    if generative(name):
        return {"model": name, "revision": record(name)["revision"], "settings_sha256": llm_settings_sha256(name),
                "signal": "none: a generative model (nir4/llm_reader.py)"}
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
    if generative(name) != (reader == "llm"):
        raise RegistryError(f"читатель llm — для генеративной модели и только для неё ({name}, {reader})")
    if generative(name):
        facts = llm_facts(name)
        return {"model": name, "revision": facts["revision"], "hf_id": facts["hf_id"],
                "files_sha256": {f: v["sha256"] for f, v in facts["files"].items()},
                "settings_sha256": llm_settings_sha256(name)}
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
    if reader == "llm":
        return digest(canonical({path: digest((ROOT / path).read_bytes()) for path in LLM_CODE}))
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
    kind = "llm" if generative(name) else "nir3"
    reader = LazyReader(lambda: make_reader(name, kind, device, rows), before_load)
    return nir3_oracle.Oracle(name, device, cache_dir=cache_dir or nir3_oracle.CACHE, reader=reader,
                              identity=oracle_identity(name), adapter_sha256=adapter_sha256(name, kind))


def make_reader(name, reader="nir3", device="cuda", rows=(), cache_dir=None, before_load=None):
    """The reader of the model: nir3.adapter.Reader or nir2.models.Reader (weights checked, GPU by default), or the
    stub, which needs the rows of the corpus (their contexts are the sources it always answers correctly); for a
    generative model the reader llm (nir4/llm_reader.py) with its raw answers under <cache_dir>/llm_raw, its model
    loaded on the first missing answer after before_load."""
    if generative(name):
        from nir4 import llm_reader
        directory = Path(cache_dir or ROOT / "outputs/nir4/cache/llm") / llm_reader.RAW
        return llm_reader.Reader(llm_facts(name), device, directory, before_load=before_load)
    if origin(name) == "stub":
        return StubReader(rows)
    if origin(name) == "nir4":
        return new_reader(name, reader, device)
    if origin(name) == "custom":
        return new_reader(name, reader, device, custom_dir(name))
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


def new_files_changed(name, directory=None):
    """The files of the new model whose SHA-256 differs from its record (a missing file counts as changed)."""
    recorded = record(name)["files"]
    directory = directory or new_dir(name)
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


def load_new(reader, name, device, directory=None):
    """nir2.models.Reader.__init__ for the new model (or a model of the user in `directory`): the files checked against
    its record, the spec and the directory of this registry. The adapters and their settings are those of NIR-2 and
    NIR-3 unchanged."""
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    changed = new_files_changed(name, directory)
    if changed:
        bring = "python scripts/nir4.py model <файл настроек>" if directory else \
            "python scripts/nir4_protocol.py model --download"
        raise RegistryError(f"{name}: файлы модели изменены или отсутствуют: {changed} ({bring})")
    reader.name, reader.spec, reader.torch = name, record(name), torch
    reader.device = models.pick_device(device)
    torch.backends.cuda.matmul.allow_tf32 = models.SETTINGS["tf32"]
    torch.backends.cudnn.allow_tf32 = models.SETTINGS["tf32"]
    directory = directory or new_dir(name)
    reader.tokenizer = AutoTokenizer.from_pretrained(directory)
    if not reader.tokenizer.is_fast:
        raise RegistryError(f"{name}: для смещений символов нужен быстрый токенизатор")
    reader.model = AutoModelForQuestionAnswering.from_pretrained(directory, dtype=torch.float32).eval()
    reader.model.to(reader.device)
    reader.batch = models.BATCH_WINDOWS[reader.device]


def new_reader(name, reader="nir3", device="cuda", directory=None):
    """The reader of the new model (or of a model of the user in `directory`): the adapter of NIR-3 (or of NIR-2) on its
    own files."""
    from nir3 import adapter

    class Nir3Reader(adapter.Reader):
        def __init__(self, name, device="cuda"):
            load_new(self, name, device, directory)

    class Nir2Reader(models.Reader):
        def __init__(self, name, device="cuda"):
            load_new(self, name, device, directory)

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


# ---- a model of the user (second review, Задача 17) ---------------------------------------------------------

def custom_name(spec):
    """The name of a model of the user in normalized settings (usable in paths); a generative one ends in
    __gen-nf4 or __gen-bf16."""
    name = f"{CUSTOM_PREFIX}{spec['hf_id'].replace('/', '__')}@{spec['revision'][:12]}"
    if spec.get("kind") == "generative":
        name += f"{GENERATIVE_MARK}{spec['quantization'] or 'bf16'}"
    return name


def custom_dir(name):
    return CUSTOM_CACHE / name[len(CUSTOM_PREFIX):]


CUSTOM_FIELDS = ("hf_id", "revision", "abstains")
GENERATIVE_FIELDS = ("kind", "hf_id", "revision", "quantization")


def custom_fields(spec):
    """The fields of a value `custom_model`: of a generative model ("kind": "generative") or of an extractive one."""
    return GENERATIVE_FIELDS if isinstance(spec, dict) and spec.get("kind") == "generative" else CUSTOM_FIELDS


def custom_problems(spec):
    """The problems of a settings value `custom_model`: {hf_id, revision, abstains} of an extractive model, or
    {"kind": "generative", hf_id, revision, quantization: "nf4" or null} of a generative one."""
    if not isinstance(spec, dict):
        return [f"значение {json.dumps(spec, ensure_ascii=False)} — нужен объект с полями hf_id, revision, abstains "
                "(или kind: generative, hf_id, revision, quantization)"]
    if "kind" in spec and spec["kind"] != "generative":
        return [f"поле `custom_model.kind`: значение {json.dumps(spec['kind'], ensure_ascii=False)} — допустимо "
                "только \"generative\" (без поля — модель для извлечения ответа)"]
    fields = custom_fields(spec)
    problems = [f"неизвестное поле `custom_model.{k}`" for k in spec if k not in fields]
    if not (isinstance(spec.get("hf_id"), str) and HF_ID.fullmatch(spec["hf_id"])):
        problems.append("поле `custom_model.hf_id`: нужен идентификатор Hugging Face вида «владелец/модель»")
    if not (isinstance(spec.get("revision"), str) and REVISION.fullmatch(spec["revision"])):
        problems.append("поле `custom_model.revision`: нужен коммит — 40 строчных шестнадцатеричных знаков")
    if fields == GENERATIVE_FIELDS:
        if "quantization" not in spec or spec["quantization"] not in ("nf4", None):
            problems.append("поле `custom_model.quantization`: \"nf4\" (4 бита) или null (bf16)")
    elif not isinstance(spec.get("abstains"), bool):
        problems.append("поле `custom_model.abstains`: true (модель SQuAD 2.0 может не отвечать) или false")
    return problems


def local_copy(spec, file):
    """The same file of the same commit already under .cache (the models of NIR-2 and semester 4), or None."""
    folder = f"{spec['hf_id'].replace('/', '__')}@{spec['revision'][:12]}"
    for base in (models.CACHE, NEW_CACHE):
        path = base / folder / file
        if path.is_file():
            return path
    return None


def prepare_model(spec, fetch=None, listing=None):
    """The record of a model of the user, downloaded once at its commit (second review, Задача 17): the files a QA
    model needs, copied from .cache when they are there, else from Hugging Face; config.json must name an
    architecture ...ForQuestionAnswering and the tokenizer must be fast. A record with other files or another
    `abstains` is refused. fetch(hf_id, file, revision, directory) and listing(hf_id, revision) — for tests."""
    problems = custom_problems(spec)
    if problems:
        raise RegistryError("; ".join(problems))
    if spec.get("kind") == "generative":
        return prepare_generative(spec, fetch, listing)
    name = custom_name(spec)
    directory = custom_dir(name)
    path = directory / CUSTOM_RECORD
    if path.exists():
        found = json.loads(path.read_text(encoding="utf8"))
        if found["revision"] != spec["revision"] or found["abstains"] != spec["abstains"]:
            raise RegistryError(f"{name}: запись модели с другой ревизией или abstains — {path}")
        changed = new_files_changed(name, directory)
        if changed:
            raise RegistryError(f"{name}: файлы модели изменены после загрузки: {changed}")
        return found
    if listing is None:
        from huggingface_hub import HfApi
        listing = lambda hf_id, revision: HfApi().list_repo_files(hf_id, revision=revision)  # noqa: E731
    if fetch is None:
        from huggingface_hub import hf_hub_download
        fetch = lambda hf_id, file, revision, folder: hf_hub_download(hf_id, file, revision=revision,  # noqa: E731
                                                                      local_dir=folder)
    available = list(listing(spec["hf_id"], spec["revision"]))
    root = [f for f in available if "/" not in f]  # the weights of the root of the repository, not its checkpoints
    weights = [f for f in root if f.endswith(".safetensors") or f == "model.safetensors.index.json"]
    if not weights:
        weights = [f for f in root if re.fullmatch(r"pytorch_model.*\.bin(\.index\.json)?", f)]
    files = sorted({f for f in root if CUSTOM_FILES.fullmatch(f)} | set(weights))
    if "config.json" not in files or not weights:
        raise RegistryError(f"{spec['hf_id']}@{spec['revision'][:12]}: нет config.json или весов модели")
    directory.mkdir(parents=True, exist_ok=True)
    copied = []

    def bring(file):
        source = local_copy(spec, file)
        if source is not None:
            (directory / file).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, directory / file)
            copied.append(file)
        else:
            fetch(spec["hf_id"], file, spec["revision"], directory)
    bring("config.json")  # the architecture is checked before any weights are brought (THIRD_REVIEW.md, finding 9)
    config = json.loads((directory / "config.json").read_text(encoding="utf8"))
    architectures = config.get("architectures") or []
    if not any(str(a).endswith("ForQuestionAnswering") for a in architectures):
        raise RegistryError(f"{spec['hf_id']}: поддерживается только AutoModelForQuestionAnswering, а в config.json "
                            f"архитектуры {architectures}")
    for file in files:
        if file != "config.json":
            bring(file)
    from transformers import AutoTokenizer
    if not AutoTokenizer.from_pretrained(directory).is_fast:
        raise RegistryError(f"{spec['hf_id']}: для смещений символов нужен быстрый токенизатор")
    hashes = {f: {"sha256": digest((directory / f).read_bytes()), "bytes": (directory / f).stat().st_size}
              for f in files}
    document = {"schema": "nir4_custom_model", "name": name, "registry": "custom", "hf_id": spec["hf_id"],
                "revision": spec["revision"], "abstains": spec["abstains"], "architectures": architectures,
                "files": hashes, "copied_from_cache": copied, "excluded_contexts": {}, "sberquad_metrics": None,
                "xquad_metrics": None, "license": "не проверялась (своя модель пользователя)",
                "out_of_protocol": OUT_OF_PROTOCOL, "settings": models.SETTINGS,
                "settings_sha256": models.settings_sha256(),
                "url": f"https://huggingface.co/{spec['hf_id']}/tree/{spec['revision']}", "packages": models.packages()}
    path.write_bytes((json.dumps(document, ensure_ascii=False, indent=1) + "\n").encode("utf8"))
    return document


# the files of a generative model (PLAN_NIR4_FINISH.md, Задача 2): configuration, generation settings, tokenizer, chat
# template and the weights in safetensors
GENERATIVE_FILES = re.compile(r"(config\.json|generation_config\.json|tokenizer\.json|tokenizer_config\.json|"
                              r"special_tokens_map\.json|added_tokens\.json|vocab\.json|merges\.txt|"
                              r"chat_template\.jinja|README\.md|LICENSE)")
LOAD_OVERHEAD_MIB = 1024


def weights_mib(files):
    return sum(v["bytes"] for f, v in files.items() if f.endswith(".safetensors")) / 2 ** 20


def nf4_share():
    """The share of the bf16 weights an NF4 model needs on the card, calibrated by the LLM of the registry: its record
    keeps the free memory before a load (7680 MiB for 14 526 MiB of weights, above the measured peaks 5845–5933 MiB),
    so the estimate of a model of that size is that memory (THIRD_REVIEW.md, finding 5; the former 0.3 gave 5382)."""
    facts = json.loads(LLM_RECORD.read_text(encoding="utf8"))
    return (facts["min_free_mib_before_load"] - LOAD_OVERHEAD_MIB) / weights_mib(facts["files"])


def chat_template(directory):
    """The chat template of a model as the Generator reads it (AutoTokenizer.from_pretrained(directory).chat_template,
    transformers 5.17): chat_template.jinja first, then tokenizer_config.json (chat_template); None if none, or if the
    model has several named templates (a list, or the directory additional_chat_templates/) — the protocol knows one
    (THIRD_REVIEW.md, finding 5)."""
    if (directory / "additional_chat_templates").is_dir():
        return None
    jinja = directory / "chat_template.jinja"
    if jinja.is_file():
        return jinja.read_text(encoding="utf8")
    config = directory / "tokenizer_config.json"
    if config.is_file():
        template = json.loads(config.read_text(encoding="utf8")).get("chat_template")
        if isinstance(template, str):
            return template
    return None


def prepare_generative(spec, fetch=None, listing=None):
    """The record of a generative model of the user (PLAN_NIR4_FINISH.md, Задача 2), downloaded once at its commit into
    the directory of nir4/llm.py (.cache/nir4_llm/<hf_id>@<rev12>; files already there are kept): config.json must name
    an architecture ...ForCausalLM, a chat template and the end tokens must be there; the record (in the form of
    outputs/nir4/review2/llm/model.json: name, hf_id, revision, quantization, files with SHA-256, chat_template_sha256,
    eos_token_id) goes to .cache/nir4_models/custom/<name>/nir4_model.json. The free video memory before a load is an
    estimate from the size of the weights. A record of another commit or quantization, or changed files, is refused."""
    from nir4 import llm
    name = custom_name(spec)
    path = custom_dir(name) / CUSTOM_RECORD
    facts = {"hf_id": spec["hf_id"], "revision": spec["revision"]}
    directory = llm.model_dir(facts)
    if path.exists():
        found = json.loads(path.read_text(encoding="utf8"))
        if found["revision"] != spec["revision"] or found["quantization"] != spec["quantization"]:
            raise RegistryError(f"{name}: запись модели с другой ревизией или квантованием — {path}")
        changed = llm.verify_files(found)
        if changed:
            raise RegistryError(f"{name}: файлы модели изменены после загрузки: {changed}")
        return found
    if listing is None:
        from huggingface_hub import HfApi
        listing = lambda hf_id, revision: HfApi().list_repo_files(hf_id, revision=revision)  # noqa: E731
    if fetch is None:
        from huggingface_hub import hf_hub_download
        fetch = lambda hf_id, file, revision, folder: hf_hub_download(hf_id, file, revision=revision,  # noqa: E731
                                                                      local_dir=folder)
    available = list(listing(spec["hf_id"], spec["revision"]))
    weights = [f for f in available if f.endswith(".safetensors") or f == "model.safetensors.index.json"]
    files = sorted({f for f in available if GENERATIVE_FILES.fullmatch(f)} | set(weights))
    if "config.json" not in files or not weights:
        raise RegistryError(f"{spec['hf_id']}@{spec['revision'][:12]}: нет config.json или весов safetensors")
    directory.mkdir(parents=True, exist_ok=True)
    for file in files:
        if not (directory / file).is_file():
            fetch(spec["hf_id"], file, spec["revision"], directory)
    config = json.loads((directory / "config.json").read_text(encoding="utf8"))
    architectures = config.get("architectures") or []
    if not any(str(a).endswith("ForCausalLM") for a in architectures):
        raise RegistryError(f"{spec['hf_id']}: генеративная модель — AutoModelForCausalLM, а в config.json "
                            f"архитектуры {architectures}")
    template = chat_template(directory)
    if template is None:
        raise RegistryError(f"{spec['hf_id']}: нет единственного шаблона чата (chat_template.jinja или строка "
                            "chat_template в tokenizer_config.json)")
    generation = directory / "generation_config.json"
    eos = json.loads(generation.read_text(encoding="utf8")).get("eos_token_id") if generation.is_file() else None
    if eos is None:
        eos = config.get("eos_token_id")
    if eos is None:
        raise RegistryError(f"{spec['hf_id']}: нет eos_token_id в generation_config.json и config.json")
    hashes = {f: {"sha256": digest((directory / f).read_bytes()), "bytes": (directory / f).stat().st_size}
              for f in files}
    share = nf4_share() if spec["quantization"] == "nf4" else 1.0
    document = {"schema": "nir4_custom_llm", "name": name, "registry": "custom", "kind": "generative",
                "hf_id": spec["hf_id"], "revision": spec["revision"], "quantization": spec["quantization"],
                "architectures": architectures, "files": hashes, "chat_template_sha256": digest(template),
                "eos_token_id": eos if isinstance(eos, list) else [eos],
                "min_free_mib": round(weights_mib(hashes) * share + LOAD_OVERHEAD_MIB),
                "min_free_mib_rule": f"weights MiB × {share:.4f} (nf4: calibrated by the LLM of the registry) or × 1 "
                                     f"(bf16) + {LOAD_OVERHEAD_MIB}",
                "license": "не проверялась (своя модель пользователя)", "out_of_protocol": OUT_OF_PROTOCOL,
                "url": f"https://huggingface.co/{spec['hf_id']}/tree/{spec['revision']}"}
    document["settings"] = llm.settings(document)
    document["settings_sha256"] = llm.settings_sha256(document)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(document, ensure_ascii=False, indent=1) + "\n").encode("utf8"))
    return document


# ---- a corpus of the user (second review, Задача 17) --------------------------------------------------------

def is_custom_corpus(corpus):
    return isinstance(corpus, str) and corpus.startswith(CUSTOM_PREFIX)


def jsonl_lines(text):
    """(number, line) of a JSONL text split at \\n only, a preceding \\r dropped — as nir1/inputs.py::jsonl_lines:
    U+2028, U+2029 and U+0085 are legal raw inside JSON strings and do not split a record (THIRD_REVIEW.md, finding
    4; the patch of NIR-2, Задача 9а)."""
    for number, line in enumerate(text.split("\n"), 1):
        yield number, line[:-1] if line.endswith("\r") else line


def squad_rows(document):
    """(rows, dropped) of a SQuAD JSON; RegistryError at the first value of a wrong type (THIRD_REVIEW.md, finding 4)."""
    rows, dropped = [], 0
    if not isinstance(document["data"], list):
        raise RegistryError("поле data: нужен список статей")
    for a, article in enumerate(document["data"]):
        if not isinstance(article, dict) or not isinstance(article.get("paragraphs", []), list):
            raise RegistryError(f"data[{a}]: нужна статья — объект со списком paragraphs")
        for p, paragraph in enumerate(article.get("paragraphs", [])):
            where = f"data[{a}].paragraphs[{p}]"
            if not isinstance(paragraph, dict) or not isinstance(paragraph.get("context"), str)                     or not isinstance(paragraph.get("qas", []), list):
                raise RegistryError(f"{where}: нужен объект с context — строкой и qas — списком")
            for q, qa in enumerate(paragraph.get("qas", [])):
                answers = qa.get("answers", []) if isinstance(qa, dict) else None
                if not isinstance(qa, dict) or not isinstance(qa.get("question"), str)                         or not isinstance(answers, list) or not all(isinstance(x, dict) for x in answers):
                    raise RegistryError(f"{where}.qas[{q}]: нужен объект с question — строкой и answers — списком "
                                        "объектов {text, answer_start}")
                answers = [x for x in answers if x.get("text")]
                if not answers:
                    dropped += 1
                    continue
                rows.append({"id": str(qa.get("id", len(rows))), "title": str(article.get("title", "")),
                             "context": paragraph["context"], "question": qa["question"],
                             "answers": {"text": [x["text"] for x in answers],
                                         "answer_start": [x.get("answer_start") for x in answers]}})
    return rows, dropped


def corpus_rows(data):
    """The rows of the project (id, context, question, answers {text, answer_start}) of a corpus file: JSONL of such
    rows (kept as they are), or a SQuAD JSON (data → paragraphs → qas → rows with the title of the article; questions
    without an answer are left out and counted). A value of a wrong type is a RegistryError, never another exception
    (THIRD_REVIEW.md, finding 4)."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise RegistryError(f"файл корпуса не в UTF-8: {error}") from None
    try:
        document = json.loads(text)
    except ValueError:
        document = None  # JSONL of several lines
    if isinstance(document, dict) and "data" in document:
        rows, dropped = squad_rows(document)
        return rows, "squad_json", dropped
    rows = []
    for number, line in jsonl_lines(text):
        if line.strip():
            try:
                row = json.loads(line)
            except ValueError as error:
                raise RegistryError(f"строка {number}: не JSON — {error}") from None
            if not isinstance(row, dict) or not all(k in row for k in ("id", "context", "question", "answers")):
                raise RegistryError(f"строка {number}: нужен объект с полями id, context, question, answers")
            if not isinstance(row["id"], (str, int)) or isinstance(row["id"], bool):
                raise RegistryError(f"строка {number}: id — строка или целое")
            rows.append(row)  # rows of the project are kept as they are
    return rows, "jsonl", 0


def check_rows(rows):
    """The input contract of the generator (nir1/generator.py::input_schema_ok) for every row; the number of answers
    whose start does not point at their text (as in SberQuAD: the generator itself refuses such a question)."""
    if not rows:
        raise RegistryError("в корпусе нет ни одного вопроса с ответом")
    from nir1.generator import input_schema_ok
    misaligned = 0
    for number, row in enumerate(rows, 1):
        if not input_schema_ok(row):
            raise RegistryError(f"вопрос {row.get('id', number) if isinstance(row, dict) else number}: нужны непустые "
                                "context и question, answers.text — строки, answers.answer_start — целые, поровну и "
                                "не меньше одного")
        misaligned += sum(row["context"][s:s + len(t)] != t
                          for t, s in zip(row["answers"]["text"], row["answers"]["answer_start"]))
    return misaligned


LINE_SEPARATORS = (" ", " ", "\x85")


def line_separator_in(rows):
    """[id of the question, «U+XXXX»] of the first row one of whose answers holds a Unicode line separator, else None.
    The records of the search of NIR-3 carry the text of the answer (the prediction on the source, the minimal state)
    and are read line by line (scripts/nir3_eval.py::complete_questions, summary_of, done_minimized): such a text cuts
    a record in two, and the stage `search` never completes, so the schema refuses "kind": "chains" with such a corpus
    (nir4/settings.py::check_line_separator; FOURTH_REVIEW.md, О2). A separator elsewhere in the context is read whole
    by every stage (THIRD_REVIEW.md, finding 4; tests/test_nir4_corpus_files.py) — unless a model's prediction spans
    it, which stays a recorded risk (research/NIR4.md §34.2). The corpora of the registry hold none."""
    for row in rows:
        for text in row["answers"]["text"]:
            for separator in LINE_SEPARATORS:
                if separator in text:
                    return [row["id"], f"U+{ord(separator):04X}"]
    return None


def custom_line_separator(corpus):
    """The line separator of a corpus of the user ([id, «U+XXXX»] or None); facts written before this field are read
    from the rows."""
    facts = custom_corpus(corpus)
    if "line_separator" in facts:
        return facts["line_separator"]
    return line_separator_in(rows_of(corpus))


def evaluation_corpus_of(sha):
    """The evaluation corpus of the registry whose pinned SHA-256 is `sha`, else None."""
    return next((corpus for corpus, entry in CORPORA.items() if entry["evaluation"] and expected_sha256(corpus) == sha),
                None)


def prepare_corpus(path_text):
    """(name, facts) of a corpus file of the user: it is read, checked and written as rows of the project to
    .cache/nir4_corpora/<sha16>.jsonl with its facts <sha16>.json (once: the same file gives the same name)."""
    source = ROOT / path_text
    try:
        data = source.read_bytes()
    except OSError as error:
        raise RegistryError(f"файл корпуса не читается: {error}") from None
    sha = digest(data)
    evaluation = evaluation_corpus_of(sha)
    if evaluation is not None:  # THIRD_REVIEW.md, finding 4: the admission of the models and the reveals log stay
        raise RegistryError(f"файл совпадает с оценочным корпусом реестра {evaluation} (SHA-256 {sha[:12]}…): "
                            f"выберите корпус {evaluation} из реестра — для него действуют допуск моделей и журнал "
                            "раскрытий")
    name = f"{CUSTOM_PREFIX}{sha[:16]}"
    facts_path = CUSTOM_CORPORA / f"{sha[:16]}.json"
    if facts_path.exists():
        facts = json.loads(facts_path.read_text(encoding="utf8"))
        if facts["source_sha256"] == sha and (ROOT / facts["file"]).exists():
            return name, facts
    try:
        rows, kind, dropped = corpus_rows(data)
        misaligned = check_rows(rows)
    except RegistryError as error:
        raise RegistryError(f"файл корпуса не разбирается как строки JSONL проекта или SQuAD JSON: {error}") from None
    out = CUSTOM_CORPORA / f"{sha[:16]}.jsonl"
    CUSTOM_CORPORA.mkdir(parents=True, exist_ok=True)
    out.write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf8"))
    facts = {"schema": "nir4_custom_corpus", "name": name, "source": path_text, "source_sha256": sha, "format": kind,
             "file": out.relative_to(ROOT).as_posix(), "sha256": digest(out.read_bytes()), "questions": len(rows),
             "contexts": len({r["context"] for r in rows}), "dropped_without_answer": dropped,
             "answers_misaligned": misaligned, "role": "custom", "line_separator": line_separator_in(rows),
             "evaluation": False, "out_of_protocol": OUT_OF_PROTOCOL}
    facts_path.write_bytes((json.dumps(facts, ensure_ascii=False, indent=1) + "\n").encode("utf8"))
    return name, facts


def custom_corpus(corpus):
    path = CUSTOM_CORPORA / f"{corpus[len(CUSTOM_PREFIX):]}.json"
    if not path.exists():
        raise RegistryError(f"свой корпус {corpus} не подготовлен: проверьте файл настроек (поле corpus_file)")
    return json.loads(path.read_text(encoding="utf8"))


def corpus_entry(corpus):
    """The facts of a corpus (file, role, evaluation, ...): of CORPORA, or of a corpus of the user."""
    if is_custom_corpus(corpus):
        return custom_corpus(corpus)
    if corpus not in CORPORA:
        raise RegistryError(f"неизвестный корпус {corpus!r}; есть: {', '.join(CORPORA)}")
    return CORPORA[corpus]


def out_of_protocol(s):
    """The mark of a run with a model or a corpus of the user; of a run of the LLM of the registry on an evaluation
    corpus (its layers DEFER and B and its chains are outside research/llm_protocol.md §5; THIRD_REVIEW.md, finding 5);
    None for the others."""
    if s.get("task") == NER_TASK:  # the models and corpora of NER are those of the experiment (PLAN_NER.md)
        return None
    if origin(s["model"]) == "custom" or is_custom_corpus(s["corpus"]):
        return OUT_OF_PROTOCOL
    if s["model"] == LLM and CORPORA.get(s["corpus"], {}).get("evaluation"):
        return LLM_OUT_OF_PROTOCOL
    return None


# ---- corpora -----------------------------------------------------------------------------------------------

def corpus_path(corpus):
    return ROOT / corpus_entry(corpus)["file"]


def expected_sha256(corpus):
    """The pinned SHA-256 of the corpus file: of the registry for the demonstration corpus, of the frozen part of the
    NIR-3 manifest for the corpora of NIR-2 and NIR-3, of its facts for a corpus of the user."""
    if is_custom_corpus(corpus):
        return custom_corpus(corpus)["sha256"]
    if "sha256" in CORPORA[corpus]:
        return CORPORA[corpus]["sha256"]
    frozen = json.loads(NIR3_MANIFEST.read_text(encoding="utf8"))["frozen"]["data_sha256"]
    return frozen[CORPORA[corpus]["file"]]


def check_corpus(corpus):
    """The SHA-256 of the corpus file if it matches the pin; RegistryError otherwise."""
    path = corpus_path(corpus)
    if not path.exists():
        raise RegistryError(f"нет файла корпуса {corpus}: {corpus_entry(corpus)['file']}")
    data = path.read_bytes()
    actual = digest(data)
    if actual != expected_sha256(corpus):
        if digest(data.replace(b"\r\n", b"\n")) == expected_sha256(corpus):  # THIRD_REVIEW.md, finding 2
            raise RegistryError(f"файл корпуса {corpus} с концами строк CRLF ({corpus_entry(corpus)['file']}): клон "
                                "сделан с core.autocrlf=true (так Git для Windows делает по умолчанию), и закреплённые "
                                f"хеши расходятся — {CLONE_COMMAND}; все такие файлы покажет python scripts/nir4.py "
                                "doctor")
        raise RegistryError(f"файл корпуса {corpus} изменён: SHA-256 {actual[:12]}… вместо "
                            f"{expected_sha256(corpus)[:12]}…")
    return actual


def rows_of(corpus):
    """Rows of the corpus file in order (the file is checked against its pin first)."""
    check_corpus(corpus)
    return [json.loads(line) for _, line in jsonl_lines(corpus_path(corpus).read_text(encoding="utf8")) if line.strip()]


# ---- NER — the second task (PLAN_NER.md, задачи 13–15) ------------------------------------------------------------
#
# A run with "task": "ner" (nir4/settings.py) reads the NER models of the experiment (nir_ner/models.py; their records
# outputs/ner/models/<name>.json, the weights of the transformers in .cache/ner_models/) and the NER corpora below. They
# are kept apart from the models and corpora of QA: model_names(), CORPORA and admitted() do not change, an NER model is
# admitted to the NER corpora only and a QA model to the QA corpora only. The NER corpora are the windows of the
# experiment (outputs/ner/data/, Задача 2) and the demonstration corpus demo_ner (nir4/data/demo_ner.jsonl, chosen by
# nir_ner/demo.py: a few windows of dev where Natasha loses a person moved to the start of a sentence — a demonstration,
# not a measurement; decision of the user 16.10.2026). The demonstration runs on the real Natasha (CPU, weights inside
# the package); stub_ner is only for the tests of the complex.

NER_TASK = "ner"
NER_READER = "ner"
NER_STUB = "stub_ner"
NER_STUB_SETTINGS = {
    "rule": "every maximal run of words that begin with a capital letter (separated by single spaces) is a PER, "
            "except a run that begins a sentence (at the start of the text or after . ! ? and spaces or quotes)",
    "purpose": "artificial: tests of the complex without weights and GPU; it is not a measurement"}
NER_STUB_CORPORA = ("demo_ner", "ner_dev")
NER_CORPORA = {
    "demo_ner": {"file": "nir4/data/demo_ner.jsonl", "role": "demonstration", "evaluation": False,
                 "sha256": "0b25be55a49d54bbddc35276681d9eebac976a6197efeb8d11ca01692dcdf2be",
                 "note": "демонстрация, а не измерение: окна, где Natasha теряет перенесённое в начало имя"},
    "ner_dev": {"file": "outputs/ner/data/dev.jsonl", "role": "development", "evaluation": False,
                "sha256": "27488ead1361b839523264f245a9c50cb1c833fd14c741c3acf67f8d9423accf"},
    "ner_eval": {"file": "outputs/ner/data/eval.jsonl", "role": "evaluation", "evaluation": True,
                 "sha256": "b1b1b516e7275aaed1a93be12858d4f8966700294c216ff37dc29f4a30cad50d"},
}


def ner_model_names():
    from nir_ner import models as ner_models
    return [*ner_models.MODELS, NER_STUB]


def is_ner_model(name):
    return name in ner_model_names()


def is_ner_corpus(corpus):
    return corpus in NER_CORPORA


def ner_admitted(name, corpus):
    """(admitted, reason) of an NER model on an NER corpus."""
    if corpus not in NER_CORPORA:
        return False, "NER-модель допущена только к корпусам NER: " + ", ".join(NER_CORPORA)
    if name == NER_STUB:
        if corpus in NER_STUB_CORPORA:
            return True, "подставная модель NER: демонстрационный корпус и dev"
        return False, "подставная модель NER допущена только к корпусам " + ", ".join(NER_STUB_CORPORA)
    return True, "модели NER-эксперимента открыты всем корпусам NER (research/NER.md §3)"


def ner_devices(name):
    """The devices an NER model may run on: Natasha and the stub — the CPU only; a transformer — the GPU or the CPU."""
    if name == NER_STUB:
        return ("cpu",)
    from nir_ner import models as ner_models
    return ("cpu",) if ner_models.MODELS[name]["kind"] == "natasha" else ("cuda", "cpu")


def ner_identity(name):
    """The model part of the key of the NER prediction cache (nir_ner/runner.py::Cache)."""
    if name == NER_STUB:
        return {"model": NER_STUB, "version": "0", "settings_sha256": digest(canonical(NER_STUB_SETTINGS)),
                "files_sha256": "none"}
    from nir_ner import models as ner_models
    return ner_models.identity(name)


def ner_model(name, device=None):
    """The NER model with predict(text) -> [(type, start, end)]: the stub, or nir_ner.models.load."""
    if name == NER_STUB:
        return StubNer()
    from nir_ner import models as ner_models
    return ner_models.load(name, device)


def ner_rows(corpus):
    """The windows of an NER corpus in order, the file checked against its pinned SHA-256."""
    entry = NER_CORPORA[corpus]
    path = ROOT / entry["file"]
    if not path.exists():
        raise RegistryError(f"нет файла корпуса {corpus}: {entry['file']} (python scripts/ner_eval.py data)")
    data = path.read_bytes()
    if digest(data) != entry["sha256"]:
        raise RegistryError(f"файл корпуса {corpus} изменён: SHA-256 {digest(data)[:12]}… вместо {entry['sha256'][:12]}…")
    return [json.loads(line) for _, line in jsonl_lines(data.decode("utf8")) if line.strip()]


class StubNer:
    """The rule of NER_STUB_SETTINGS: deterministic, no weights; it loses a capitalized run at the start of a sentence
    on purpose, so the tests see violations. Not a measurement."""

    WORD = re.compile(r"[A-ZА-ЯЁ][\w-]*")

    def __init__(self):
        self.long_texts = 0

    @staticmethod
    def starts_sentence(text, start):
        before = text[:start].rstrip(" \t«\"'„“—-")
        return not before or before[-1] in ".!?"

    def predict(self, text):
        runs, current = [], None
        for match in self.WORD.finditer(text):
            if current and text[current[1]:match.start()] == " ":
                current[1] = match.end()
            else:
                current = [match.start(), match.end()]
                runs.append(current)
        return [("PER", s, e) for s, e in runs if not self.starts_sentence(text, s)]
