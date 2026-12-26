"""The page «Прогоны» (PLAN_NIR4.md, Задача 16; research/NIR4.md §20).

The form is built from the schema of the settings (nir4/settings.py: FIELDS, DEFAULTS, the choices of the generator):
every field of the schema has a widget, the defaults are filled in, and the posted form is turned back into a settings
object and checked by the same schema (normalize), whose messages the page shows. Because the form covers every field,
a settings file uploaded into it comes back unchanged: the job queued from the form and the same file given to
`scripts/nir4.py run` are one run (the same settings_sha256). The list of jobs shows their progress by the manifests
of the stages and the estimate of the remaining time (nir4/jobs.py::stage_progress); a job has its page with the
stages, the settings and the log; stop and continue go through the queue. HTMX refreshes the parts of the pages
without reloading them.

A generative model (PLAN_NIR4_FINISH.md, Задача 2) — the LLM of the registry or a model of the user with the kind
«generative» — is read by the reader llm: the form puts it in place of the default reader; the schema refuses S3 and S4
for it, and the page shows its message.

The button «Рекомендуемые настройки» (PLAN_NIR4_FINISH.md, Задача 3) puts into the form the profile, the strategies, the
budgets and the guards of nir4/data/recommended_settings.json; the model, the corpus and the other fields stay as they
are. The defaults of the schema do not change.

NER — the second task (PLAN_NER.md, Задача 15): the field «Задача» (`task`) is among the main fields; a change of it
draws the form again (POST /runs/task). For "ner" the selects of the model and the corpus offer the NER models and
corpora of the registry only, and the fields an NER run takes by default (nir4/settings.py::NER_FIXED, the kind, the
reader, a model or a corpus of the user) are not shown and not sent: the schema fills them in. The check shows the
windows of the sample, the admission of nir4/registry.py::ner_admitted, the stages search, minimize and packet as
skipped, and the readiness of the NER model (nir4/doctor.py::ner_model_state: the packages and the weights against the
record). The tables of the page list the NER corpora and models apart. The button of the recommended settings leaves
an NER form as it is (its fields are those of the chains).

Requests that change something (check, upload, submit, stop, continue) must come from the pages: HTMX marks them with
the header HX-Request, and an Origin, when the browser sends one, must be the local address.
"""
from __future__ import annotations

import copy
import json
import re
from functools import lru_cache
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse

from nir4 import jobs as jobs_module, pipeline, registry, settings as settings_module
from nir4.web.views import STAGE_STATUS, duration, job_view, stages_of, units_of
from scripts.audit_sberquad import digest

JOB_ID = re.compile(r"j\d{8}T\d{6}-[0-9a-f]{8}(-\d{1,2})?")
# ASCII digits only and at most 18 of them (REVIEW.md, finding 12; PLAN_REVIEW_FIXES.md, Задача 11): «²», digits of
# other scripts, 5000 digits or «inf» stay text, and the schema reports them instead of an error 500
INT = re.compile(r"[+-]?[0-9]{1,18}")
# the form shows small fractions as Python does (1e-09): an exponent of at most 3 digits is read too; 1e400 gives
# infinity, which the schema refuses (nir4/settings.py::finite)
DECIMAL = re.compile(r"[+-]?[0-9]{1,18}([.,][0-9]{1,18})?([eE][+-]?[0-9]{1,3})?")
UPLOAD_LIMIT = 64 * 1024  # bytes of an uploaded settings file
LOCAL_HOSTS = ("127.0.0.1", "localhost")

LABELS = {
    "schema": "Тип записи", "name": "Имя прогона", "model": "Модель", "corpus": "Корпус", "kind": "Вид прогона",
    "chain_mode": "Режим цепочек", "profile": "Профиль", "strategies": "Стратегии", "budgets": "Бюджеты запросов",
    "depth": "Глубина D", "depth_cap": "Ограничение тяжёлых вопросов", "seed": "Семя стратегий",
    "strategy_params": "Параметры стратегий", "k_int": "Предел полной проверки взаимодействия",
    "generator": "Генератор", "reader": "Читатель", "sample": "Выборка", "device": "Устройство",
    "prediction_cache": "Кэш предсказаний", "review": "Пакет разбора", "bootstrap": "Интервалы (бутстреп)",
    "min_free_disk_gb": "Наименьшее свободное место, ГБ", "output": "Каталог прогона",
    "strategy_params.S1.tries": "S1: число попыток N_try", "strategy_params.S4.beam": "S4: ширина луча b",
    "generator.candidates": "кандидаты", "generator.positions": "позиции вставки",
    "generator.families": "семейства правил", "generator.casing": "регистр", "generator.parser_check": "проверка разбором",
    "generator.locality": "локальность", "generator.attachment_guards": "охрана привязки (НИР-1)",
    "generator.guards": "детекторы риска семестра 4 (опция; в профиль по умолчанию не приняты)",
    "sample.fraction": "доля контекстов", "sample.seed": "семя выборки", "sample.limit": "первые N вопросов (пусто — все)",
    "review.cap_per_group": "предел на группу", "review.new_labels_limit": "предел новых меток",
    "review.order_seed": "семя порядка", "bootstrap.resamples": "перевыборок", "bootstrap.seed": "семя",
    "custom_model": "Своя модель (вне протокола)", "custom_model.hf_id": "идентификатор Hugging Face (владелец/модель)",
    "custom_model.revision": "коммит (40 знаков)", "custom_model.abstains": "может не отвечать (SQuAD 2.0)",
    "custom_model.kind": "вид модели: пусто — извлечение ответа, generative — генеративная (LLM)",
    "custom_model.quantization": "квантование генеративной модели: nf4 или bf16 (без квантования)",
    "corpus_file": "Свой корпус (вне протокола): файл JSONL или SQuAD JSON в проекте",
    "task": "Задача",
    "validity": "Доля ошибок на пригодных тестах: пакет из двух выборок",
    "validity.violations": "нарушений в слоях ALLOW, DEFER, REJECT (пусто — обычный пакет)",
    "validity.others": "тестов без нарушения в слоях ALLOW, DEFER, REJECT",
}
MAIN = ("name", "task", "model", "corpus", "device", "kind", "chain_mode", "profile", "strategies", "budgets", "depth", "sample")
NESTED_CHOICES = {"generator.families": settings_module.FAMILIES, "generator.guards": settings_module.DETECTORS,
                  **{f"generator.{k}": v for k, v in settings_module.GENERATOR_CHOICES.items()}}
WIDGETS = {"list": "checkboxes", "list[int]": "intlist", "int": "int", "number": "number", "path|null": "path",
           "file|null": "path"}
# the fields of a model of the user (second review, Задача 17): left out of the settings while they are empty
CUSTOM_SPECS = (("custom_model.kind", "select", ("", "generative")), ("custom_model.hf_id", "text", ()),
                ("custom_model.revision", "text", ()), ("custom_model.abstains", "select", ("false", "true")),
                ("custom_model.quantization", "select", ("nf4", "bf16")))
BF16 = "bf16"  # the form's name of "quantization": null
RECOMMENDED = registry.ROOT / "nir4/data/recommended_settings.json"  # PLAN_NIR4_FINISH.md, Задача 3
RECOMMENDED_FIELDS = ("profile", "strategies", "budgets", "generator.guards")  # what the button fills in
# the fields an NER form does not show and does not send (PLAN_NER.md, Задача 15): the schema fills them in
NER_HIDDEN = (*settings_module.NER_FIXED, "kind", "reader", "custom_model", "corpus_file", "validity")
NER_HELP = {"model": "модель NER из реестра: natasha — только CPU; трансформеры — GPU или CPU; stub_ner — подставная "
                     "(demo_ner и ner_dev)",
            "corpus": "корпус NER из реестра (окна FactRuEval-2016): demo_ner — демонстрация, а не измерение; ner_dev; "
                      "ner_eval — оценочный"}


def is_ner(value):
    return isinstance(value, dict) and value.get("task") == registry.NER_TASK


# ---- the form from the schema ------------------------------------------------------------------------------

def nested_specs(prefix, default):
    for key, value in default.items():
        path = f"{prefix}.{key}"
        if isinstance(value, dict):
            yield from nested_specs(path, value)
            continue
        if path in NESTED_CHOICES:
            widget = "checkboxes" if isinstance(value, list) else "select"
        elif isinstance(value, bool):
            raise TypeError(f"{path}: в схеме нет логических полей")
        elif isinstance(value, int):
            widget = "int"
        elif isinstance(value, float):
            widget = "number"
        elif value is None:
            widget = "int_or_null"  # sample.limit
        else:
            widget = "text"
        yield {"path": path, "widget": widget, "label": LABELS.get(path, key), "help": None,
               "choices": list(NESTED_CHOICES.get(path, ())), "min": 1 if widget in ("int", "int_or_null") else None,
               "max": None}


@lru_cache(maxsize=1)
def specs():
    """[(top-level field, [widget specs])] in the order of the schema; an object has several specs, other fields one."""
    result = []
    for name, facts in settings_module.FIELDS.items():
        if facts["type"] == "custom_model":
            result.append((name, [{"path": path, "widget": widget, "label": LABELS.get(path, path), "help": None,
                                   "choices": list(choices), "min": None, "max": None, "optional": True}
                                  for path, widget, choices in CUSTOM_SPECS]))
            continue
        if facts["type"] == "validity":  # PLAN_VALIDITY.md, Задача 8: left out of the settings while both are empty
            result.append((name, [{"path": f"{name}.{sample}", "widget": "intlist", "label": LABELS[f"{name}.{sample}"],
                                   "help": None, "choices": [], "min": None, "max": None, "optional": True}
                                  for sample in settings_module.VALIDITY_SAMPLES]))
            continue
        if facts["type"] == "object":
            result.append((name, list(nested_specs(name, settings_module.DEFAULTS[name]))))
            continue
        if name == "schema":
            widget = "hidden"
        elif facts["type"] == "string":
            widget = "select" if "choices" in facts else "text"
        else:
            widget = WIDGETS[facts["type"]]
        result.append((name, [{"path": name, "widget": widget, "label": LABELS.get(name, name), "help": facts["help"],
                               "choices": list(facts.get("choices", ())), "min": facts.get("min"),
                               "max": facts.get("max"), "required": bool(facts.get("required")),
                               "optional": name in settings_module.OPTIONAL}]))
    return result


def flat_specs():
    return [spec for _, group in specs() for spec in group]


def lookup(value, path):
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def place(target, path, value):
    keys = path.split(".")
    for key in keys[:-1]:
        target = target.setdefault(key, {})
    target[keys[-1]] = value


def deep_merge(default, value):
    if not isinstance(default, dict) or not isinstance(value, dict):
        return copy.deepcopy(value)
    result = copy.deepcopy(default)
    for key, item in value.items():
        result[key] = deep_merge(default.get(key), item) if key in default else copy.deepcopy(item)
    return result


def shown(value, widget):
    """The text (or the list of checked values) a widget shows for a value of the settings."""
    if widget == "checkboxes":
        return [str(v) for v in value] if isinstance(value, list) else []
    if widget == "intlist":
        return ", ".join(str(v) for v in value) if isinstance(value, list) else ("" if value is None else str(value))
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value)
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def layout(raw=None):
    """The form for a settings object (raw: as written in a file, not normalized; None — the defaults):
    {"main": [...], "more": [...]} of items {"name", "label", "help", "fields": [spec + "value"]}."""
    values = deep_merge({"schema": settings_module.SCHEMA, **settings_module.DEFAULTS}, raw or {})
    for field in ("model", "corpus"):  # normalized settings of a model or a corpus of the user: the choice "custom"
        if isinstance(values.get(field), str) and values[field].startswith(registry.CUSTOM_PREFIX):
            values[field] = registry.CUSTOM
    if isinstance(lookup(values, "custom_model.abstains"), bool):
        values["custom_model"] = {**values["custom_model"],
                                  "abstains": "true" if values["custom_model"]["abstains"] else "false"}
    if isinstance(values.get("custom_model"), dict) and values["custom_model"].get("kind") == "generative" \
            and values["custom_model"].get("quantization") is None:
        values["custom_model"] = {**values["custom_model"], "quantization": BF16}
    ner = is_ner(values)
    choices = {"model": registry.ner_model_names(), "corpus": list(registry.NER_CORPORA)} if ner else {}
    groups = {"main": [], "more": []}
    for name, group in specs():
        if ner and name in NER_HIDDEN:
            continue
        fields = [{**spec, "value": shown(lookup(values, spec["path"]), spec["widget"]),
                   **({"choices": choices[name], "help": NER_HELP[name]} if name in choices else {})}
                  for spec in group]
        facts = settings_module.FIELDS[name]
        groups["main" if name in MAIN else "more"].append(
            {"name": name, "label": LABELS.get(name, name), "help": facts["help"],
             "object": facts["type"] in ("object", "custom_model", "validity"),
             "fields": fields})
    groups["main"].sort(key=lambda item: MAIN.index(item["name"]))
    return groups


def number(text):
    text = text.strip()
    if INT.fullmatch(text):
        return int(text)
    if DECIMAL.fullmatch(text):
        return float(text.replace(",", "."))
    return text


def parse(form):
    """The settings object of a posted form (values the schema rejects are kept as typed, so its message shows them).
    An empty name, model or corpus is left out: the schema reports the missing field."""
    value = {}
    custom = {}
    for spec in flat_specs():
        path, widget = spec["path"], spec["widget"]
        if path.startswith("custom_model."):  # a model of the user: only when one of its fields is filled in
            text = (form.get(path) or "").strip()
            if text:
                custom[path.split(".", 1)[1]] = {"true": True, "false": False}.get(text, text)                     if path.endswith("abstains") else text
            continue
        if path == "corpus_file":
            text = (form.get(path) or "").strip()
            if text:
                value["corpus_file"] = text
            continue
        if widget == "checkboxes":
            place(value, path, list(form.getlist(path)))
            continue
        text = form.get(path)
        if text is None:
            continue
        if widget == "select" or path == "name":
            text = text.strip()
            if not text:
                continue
            place(value, path, text)
        elif widget == "int":
            place(value, path, int(text.strip()) if INT.fullmatch(text.strip()) else text)
        elif widget == "int_or_null":
            place(value, path, None if not text.strip() else
                  int(text.strip()) if INT.fullmatch(text.strip()) else text)
        elif widget == "number":
            place(value, path, number(text))
        elif widget == "intlist":
            parts = [p for p in re.split(r"[\s,;]+", text) if p]
            if not parts and path.startswith("validity."):
                continue
            place(value, path, [int(p) if INT.fullmatch(p) else p for p in parts])
        elif widget == "path":
            place(value, path, text.strip() or None)
        else:  # text, hidden
            place(value, path, text)
    if any(k in custom for k in ("hf_id", "revision")):
        if custom.get("kind") == "generative":  # PLAN_NIR4_FINISH.md, Задача 2: no abstains, the quantization
            custom.pop("abstains", None)
            custom["quantization"] = None if custom.get("quantization") in (None, BF16) else custom["quantization"]
        else:
            custom.pop("quantization", None)
        value["custom_model"] = custom
    if is_ner(value):  # the fields an NER run takes by default: not sent, the schema fills them in
        for name in NER_HIDDEN:
            value.pop(name, None)
        return value
    generative = value.get("model") == registry.LLM or (value.get("model") == registry.CUSTOM and
                                                         custom.get("kind") == "generative")
    if generative and value.get("reader") == settings_module.DEFAULTS["reader"]:
        value["reader"] = "llm"  # the reader of a generative model; another reader chosen on purpose is refused
    elif not generative and value.get("reader") == "llm":
        value["reader"] = settings_module.DEFAULTS["reader"]  # back to an extractive model (THIRD_REVIEW.md, finding 5)
    return value


def recommended_values():
    """{field: value} of the recommended settings the button puts into the form."""
    source = json.loads(RECOMMENDED.read_text(encoding="utf-8"))
    return {path: copy.deepcopy(lookup(source, path)) for path in RECOMMENDED_FIELDS}


def recommended(value):
    """The settings object of the form with the fields of the recommended settings; the rest as it is. An NER form stays
    as it is: the recommended fields are those of the chains."""
    result = copy.deepcopy(value)
    if is_ner(result):
        return result
    for path, item in recommended_values().items():
        place(result, path, item)
    return result


def switched(value):
    """The settings object of the form after a change of the task: a model or a corpus of the other task is replaced by
    the first of this one (an NER model on the CPU when it runs only there), so the check does not refuse what the
    user did not choose."""
    result = copy.deepcopy(value)
    if is_ner(result):
        if result.get("model") not in registry.ner_model_names():
            result["model"] = registry.ner_model_names()[0]
        if result.get("corpus") not in registry.NER_CORPORA:
            result["corpus"] = next(iter(registry.NER_CORPORA))
        if result.get("device") not in registry.ner_devices(result["model"]):
            result["device"] = registry.ner_devices(result["model"])[0]
    else:
        for name, names in (("model", registry.ner_model_names()), ("corpus", list(registry.NER_CORPORA))):
            if result.get(name) in names:
                result.pop(name)
    return result


# ---- facts the page shows next to the form -----------------------------------------------------------------

@lru_cache(maxsize=32)
def file_facts(path, size, mtime_ns):
    """SHA-256, questions and distinct contexts of a corpus file (cached by its size and time; no text is kept)."""
    data = (registry.ROOT / path).read_bytes()
    contexts, questions = set(), 0
    for line in data.splitlines():
        if line.strip():
            questions += 1
            contexts.add(digest(json.loads(line)["context"]))
    return digest(data), questions, len(contexts)


def corpus_facts(name):
    facts = registry.CORPORA[name]
    path = registry.corpus_path(name)
    row = {"name": name, "file": facts["file"], "role": facts["role"], "evaluation": facts["evaluation"],
           "label": facts.get("label"), "pinned": registry.expected_sha256(name), "sha256": None, "questions": None,
           "contexts": None, "status": "нет файла"}
    if path.exists():
        stat = path.stat()
        row["sha256"], row["questions"], row["contexts"] = file_facts(facts["file"], stat.st_size, stat.st_mtime_ns)
        row["status"] = "совпадает" if row["sha256"] == row["pinned"] else "изменён"
    return row


def corpora():
    return [corpus_facts(name) for name in registry.CORPORA]


def ner_corpus_facts(name):
    """An NER corpus of the registry: its file against the pin, windows and documents (no text)."""
    facts = registry.NER_CORPORA[name]
    path = registry.ROOT / facts["file"]
    row = {"name": name, "file": facts["file"], "role": facts["role"], "note": facts.get("note"),
           "pinned": facts["sha256"], "windows": None, "documents": None, "status": "нет файла"}
    if path.exists():
        stat = path.stat()
        sha, row["windows"], row["documents"] = ner_file_facts(facts["file"], stat.st_size, stat.st_mtime_ns)
        row["status"] = "совпадает" if sha == facts["sha256"] else "изменён"
    return row


@lru_cache(maxsize=8)
def ner_file_facts(path, size, mtime_ns):
    """SHA-256, windows and documents of an NER corpus file (cached by its size and time; no text is kept)."""
    data = (registry.ROOT / path).read_bytes()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    return digest(data), len(rows), len({r["document"] for r in rows})


def ner_corpora():
    return [ner_corpus_facts(name) for name in registry.NER_CORPORA]


def ner_models():
    """The NER models: devices, admission to the NER corpora, readiness (packages and weights)."""
    from nir4 import doctor
    rows = []
    for name in registry.ner_model_names():
        ready, message, _ = doctor.ner_model_state(name)
        rows.append({"name": name, "devices": registry.ner_devices(name), "ready": ready, "message": message,
                     "admission": {c: registry.ner_admitted(name, c) for c in registry.NER_CORPORA}})
    return rows


def models():
    """The models of the registry with their admission to each corpus (the rule of nir4/registry.py::admitted)."""
    rows = []
    for name in registry.model_names():
        admission = {}
        for corpus in registry.CORPORA:
            try:
                admission[corpus] = registry.admitted(name, corpus)
            except (registry.RegistryError, OSError, KeyError) as error:
                admission[corpus] = (False, str(error))
        rows.append({"name": name, "origin": registry.origin(name), "needs_gpu": registry.needs_gpu(name),
                     "admission": admission})
    return rows


@lru_cache(maxsize=64)
def sample_size(corpus, size, mtime_ns, fraction, seed, limit):
    """(questions, contexts) of the sample (the rule of nir4/pipeline.py::in_sample)."""
    rule = {"fraction": fraction, "seed": seed, "limit": limit}
    questions, contexts = 0, set()
    for line in registry.corpus_path(corpus).read_bytes().splitlines():
        if not line.strip():
            continue
        context = json.loads(line)["context"]
        if pipeline.in_sample(context, rule):
            if limit is not None and questions >= limit:
                break
            questions += 1
            contexts.add(digest(context))
    return questions, len(contexts)


def deviation_rows(normalized):
    """[(field, value as JSON)] of the fields that differ from the defaults."""
    return [(k, json.dumps(v, ensure_ascii=False, sort_keys=True))
            for k, v in settings_module.deviations(normalized).items()]


def ner_summary(normalized):
    """What the check shows of valid settings of an NER run."""
    from nir4 import ner_stages
    size = None
    try:
        windows = ner_stages.sample_windows(normalized)
        size = (len(windows), len({w["document"] for _, w in windows}))
    except (registry.RegistryError, pipeline.PipelineError):
        pass
    return {"settings_sha256": settings_module.settings_sha256(normalized), "output": normalized["output"],
            "needs_gpu": normalized["device"] == "cuda", "deviations": deviation_rows(normalized),
            "admission": registry.ner_admitted(normalized["model"], normalized["corpus"])[1], "sample": size,
            "ner": True, "protocol_note": None, "skipped": ("search", "minimize", "packet"),
            "environment": ner_environment(normalized),
            "settings": json.dumps(normalized, ensure_ascii=False, indent=1, sort_keys=True)}


def ner_environment(normalized):
    """The readiness of an NER run: the corpus file against its pin, the NER model (packages and weights)."""
    from nir4 import doctor
    found = []
    try:
        registry.ner_rows(normalized["corpus"])
        found.append({"what": "Корпус", "ok": True, "message": "файл совпадает с закреплённым (SHA-256)"})
    except registry.RegistryError as error:
        found.append({"what": "Корпус", "ok": False, "message": str(error)})
    ready, message, fix = doctor.ner_model_state(normalized["model"])
    found.append({"what": "Модель NER", "ok": ready,
                  "message": message if ready or not fix else f"{message} — {fix['posix']}"})
    return found


def summary(normalized):
    """What the check shows of valid settings."""
    if is_ner(normalized):
        return ner_summary(normalized)
    sample = normalized["sample"]
    path = registry.corpus_path(normalized["corpus"])
    size = None
    if path.exists():
        stat = path.stat()
        size = sample_size(normalized["corpus"], stat.st_size, stat.st_mtime_ns, sample["fraction"], sample["seed"],
                           sample["limit"])
    skipped = ("search", "minimize") if normalized["kind"] == "single_step" else ()
    return {"settings_sha256": settings_module.settings_sha256(normalized), "output": normalized["output"],
            "needs_gpu": normalized["device"] == "cuda", "deviations": deviation_rows(normalized),
            "admission": registry.admitted(normalized["model"], normalized["corpus"])[1], "sample": size,
            "protocol_note": registry.out_of_protocol(normalized),
            "skipped": skipped, "environment": environment(normalized),
            "settings": json.dumps(normalized, ensure_ascii=False, indent=1, sort_keys=True)}


def environment(normalized):
    """The readiness of the environment for the settings, apart from the schema (THIRD_REVIEW.md, finding 2): the
    corpus file against its pin (CRLF told apart) and the model of UDPipe when a stage parses with it. [{what, ok,
    message}]; settings_sha256 does not depend on it."""
    found = []
    corpus = normalized["corpus"]
    path = registry.corpus_path(corpus)
    if not path.exists():
        found.append({"what": "Корпус", "ok": False, "message": f"нет файла {registry.corpus_entry(corpus)['file']}"})
    else:
        stat = path.stat()
        sha = file_facts(registry.corpus_entry(corpus)["file"], stat.st_size, stat.st_mtime_ns)[0]
        if sha == registry.expected_sha256(corpus):
            found.append({"what": "Корпус", "ok": True, "message": "файл совпадает с закреплённым (SHA-256)"})
        else:
            try:
                registry.check_corpus(corpus)
            except registry.RegistryError as error:
                found.append({"what": "Корпус", "ok": False, "message": str(error)})
    stages = sorted(pipeline.udpipe_stages(normalized), key=pipeline.IMPLEMENTED.index)
    if not stages:
        found.append({"what": "UDPipe", "ok": True, "message": "не нужен этим настройкам"})
    else:
        from nir1.second_parser import DEFAULT_MODEL
        stat = DEFAULT_MODEL.stat() if DEFAULT_MODEL.is_file() else None
        state = pipeline.udpipe_state(str(DEFAULT_MODEL), stat and stat.st_size, stat and stat.st_mtime_ns)
        found.append({"what": "UDPipe", "ok": state is None,
                      "message": f"модель есть, нужна этапам {', '.join(stages)}" if state is None else
                      f"нужна этапам {', '.join(stages)}: {state} — {pipeline.UDPIPE_COMMAND}"})
    return found


def check(value):
    """{"problems": [...]} or {"summary": ...} of a settings object."""
    try:
        normalized = settings_module.normalize(value)
    except settings_module.SettingsError as error:
        return {"problems": error.problems}
    return {"summary": summary(normalized), "normalized": normalized}


def check_rows(queue, job):
    """The checks of a job of checks by its result file, read now."""
    from nir4 import checks
    document = queue.checks_result(job) or {"checks": []}
    done = {c["name"]: c for c in document["checks"]}
    return [{"stage": name, "status": done[name]["status"] if name in done else None,
             "status_label": done[name]["status"] if name in done else "не выполнена",
             "unit": checks.CHECKS[name][0], "done": None, "total": None,
             "seconds": duration(done[name]["seconds"]) if name in done else None, "eta": None, "reason": None}
            for name in job["settings"]["checks"]]


def stage_rows(queue, job):
    """The stages of a job by their manifests, read now: status, progress, working time, remaining time."""
    if job["kind"] == "checks":
        return check_rows(queue, job)
    run = pipeline.Run(job["settings"], queue.root)
    units = units_of(job["settings"])
    rows = []
    for name in stages_of(job["until"]):
        stage = run.stage(name)
        manifest = stage.manifest
        if not manifest:
            rows.append({"stage": name, "status": None, "status_label": "не начат", "unit": units[name]})
            continue
        progress = jobs_module.stage_progress(stage) if manifest.get("progress") else {}
        rows.append({"stage": name, "status": manifest["status"],
                     "status_label": STAGE_STATUS.get(manifest["status"], manifest["status"]), "unit": units[name],
                     "done": progress.get("done") if progress.get("total") is not None else None,
                     "total": progress.get("total"),
                     "seconds": duration(progress.get("seconds")) if progress.get("seconds") else None,
                     "eta": duration(progress.get("eta_seconds")) if job["state"] == "running" else None,
                     "reason": manifest.get("reason")})
    return rows


# ---- requests ----------------------------------------------------------------------------------------------

def from_the_pages(request: Request):
    """A request that changes something must come from the pages of this server (HTMX marks its requests; a form or a
    script of another site cannot add the header without the server's consent)."""
    if request.headers.get("hx-request") != "true":
        raise HTTPException(403, "действие доступно только со страниц интерфейса")
    origin = request.headers.get("origin")
    if origin and urlsplit(origin).hostname not in LOCAL_HOSTS:
        raise HTTPException(403, "запрос с чужого адреса")


def router(queue, templates):
    routes = APIRouter()
    changed = {"HX-Trigger": "jobs-changed"}

    def job_or_404(job_id):
        if not JOB_ID.fullmatch(job_id):
            raise HTTPException(404, "нет такой задачи")
        try:
            return queue.get(job_id)
        except jobs_module.JobError:
            raise HTTPException(404, "нет такой задачи") from None

    def jobs_context():
        return {"jobs": [job_view(j) for j in reversed(queue.jobs())]}

    def page(request, name, context, headers=None):
        return templates.TemplateResponse(request, name, context, headers=headers)

    @routes.get("/runs", response_class=HTMLResponse)
    def runs_page(request: Request):
        return page(request, "runs.html", {"page": "runs", "form": layout(), "stages": pipeline.IMPLEMENTED,
                                           "until": pipeline.IMPLEMENTED[-1], "check": None, "corpora": corpora(),
                                           "models": models(), "corpus_names": list(registry.CORPORA),
                                           "ner_corpora": ner_corpora(), "ner_models": ner_models(),
                                           "ner_corpus_names": list(registry.NER_CORPORA),
                                           "recommended": recommended_values(), **jobs_context()})

    @routes.post("/runs/recommended", response_class=HTMLResponse, dependencies=[Depends(from_the_pages)])
    async def recommended_form(request: Request):
        async with request.form() as form:
            value, until = parse(form), (form.get("until") or "").strip() or pipeline.IMPLEMENTED[-1]
        value = recommended(value)
        context = {"form": layout(value), "check": check(value), "stages": pipeline.IMPLEMENTED, "until": until,
                   "oob": True}
        return page(request, "_form.html", context)

    @routes.post("/runs/task", response_class=HTMLResponse, dependencies=[Depends(from_the_pages)])
    async def task_form(request: Request):
        """The form drawn again after a change of the task (PLAN_NER.md, Задача 15)."""
        async with request.form() as form:
            value, until = parse(form), (form.get("until") or "").strip() or pipeline.IMPLEMENTED[-1]
        value = switched(value)
        context = {"form": layout(value), "check": check(value), "stages": pipeline.IMPLEMENTED, "until": until,
                   "oob": True}
        return page(request, "_form.html", context)

    @routes.post("/runs/check", response_class=HTMLResponse, dependencies=[Depends(from_the_pages)])
    async def check_form(request: Request):
        async with request.form() as form:
            value = parse(form)
        return page(request, "_check.html", {"check": check(value)})

    @routes.post("/runs/submit", response_class=HTMLResponse, dependencies=[Depends(from_the_pages)])
    async def submit(request: Request):
        async with request.form() as form:
            value, until = parse(form), (form.get("until") or "").strip() or None
        result = check(value)
        if "problems" in result:
            return page(request, "_check.html", {"check": result})
        try:
            job = queue.submit(value, until=until)
        except settings_module.SettingsError as error:  # the same schema; kept for safety
            return page(request, "_check.html", {"check": {"problems": error.problems}})
        except jobs_module.JobError as error:
            return page(request, "_check.html", {"check": {**result, "refused": str(error)}})
        return page(request, "_check.html", {"check": {**result, "queued": job_view(job)}}, headers=changed)

    @routes.post("/runs/upload", response_class=HTMLResponse, dependencies=[Depends(from_the_pages)])
    async def upload(request: Request):
        async with request.form(max_files=1) as form:
            file = form.get("settings_file")
            name = getattr(file, "filename", None)
            data = await file.read(UPLOAD_LIMIT + 1) if name and not isinstance(file, str) else None
        raw, problems = None, []
        if data is None:
            problems.append("файл настроек не выбран")
        else:
            if len(data) > UPLOAD_LIMIT:
                problems.append(f"файл больше {UPLOAD_LIMIT // 1024} КБ: это не файл настроек")
            else:
                try:
                    raw = json.loads(data.decode("utf-8-sig"))
                except UnicodeDecodeError:
                    problems.append("файл настроек не в кодировке UTF-8")
                except json.JSONDecodeError as error:
                    problems.append(f"ошибка JSON в строке {error.lineno}, столбце {error.colno}: {error.msg}")
                except ValueError as error:  # an integer of more than 4300 digits (PLAN_REVIEW_FIXES.md, Задача 24)
                    problems.append(f"файл настроек не разбирается: {error}")
                if raw is not None and not isinstance(raw, dict):
                    problems.append("настройки — один JSON-объект")
                    raw = None
        result = {"problems": problems} if problems else check(raw)
        if raw is not None:
            result["uploaded"] = name
        context = {"form": layout(raw if isinstance(raw, dict) else None), "check": result,
                   "stages": pipeline.IMPLEMENTED, "until": pipeline.IMPLEMENTED[-1], "oob": True}
        return page(request, "_form.html", context)

    @routes.get("/runs/jobs", response_class=HTMLResponse)
    def jobs_fragment(request: Request):
        return page(request, "_jobs.html", jobs_context())

    @routes.get("/runs/{job_id}", response_class=HTMLResponse)
    def job_page(request: Request, job_id: str):
        job = job_or_404(job_id)
        normalized = job["settings"]
        return page(request, "job.html", {
            "page": "runs", "job": job_view(job), "stages": stage_rows(queue, job),
            "device": job["device"], "settings": json.dumps(normalized, ensure_ascii=False, indent=1, sort_keys=True),
            "deviations": [] if job["kind"] == "checks" else deviation_rows(normalized), "log": queue.log_of(job),
            "log_path": job["log"]})

    @routes.get("/runs/{job_id}/state", response_class=HTMLResponse)
    def job_state(request: Request, job_id: str):
        job = job_or_404(job_id)
        return page(request, "_job_state.html", {"job": job_view(job), "stages": stage_rows(queue, job),
                                                 "device": job["device"]})

    @routes.get("/runs/{job_id}/log", response_class=HTMLResponse)
    def job_log(request: Request, job_id: str):
        job = job_or_404(job_id)
        return page(request, "_log.html", {"job": job_view(job), "log": queue.log_of(job), "log_path": job["log"]})

    @routes.post("/runs/{job_id}/stop", response_class=HTMLResponse, dependencies=[Depends(from_the_pages)])
    def stop(request: Request, job_id: str):
        job_or_404(job_id)
        try:
            job = queue.stop(job_id)
        except jobs_module.JobError as error:
            return page(request, "_notice.html", {"error": str(error)}, headers=changed)
        return page(request, "_notice.html", {"message": f"задача {job_id}: {job_view(job)['state_label']}"},
                    headers=changed)

    @routes.post("/runs/{job_id}/resume", response_class=HTMLResponse, dependencies=[Depends(from_the_pages)])
    def resume(request: Request, job_id: str):
        job_or_404(job_id)
        try:
            job = queue.resume(job_id)
        except jobs_module.JobError as error:
            return page(request, "_notice.html", {"error": str(error)}, headers=changed)
        return page(request, "_notice.html", {"message": f"задача {job_id} снова в очереди: прогон продолжится с "
                                                         "контрольных точек"}, headers=changed)

    return routes
