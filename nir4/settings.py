"""Settings file of the pipeline (PLAN_NIR4.md, Задача 2; contract research/NIR4.md §4.2).

load(path) / normalize(value) check one JSON object against the schema and return the normalized settings: every
field present, defaults filled in, lists in their canonical order, the run directory and the prediction cache as
project-relative paths. Every problem is reported at once, in Russian, with the field, the value and what is allowed;
an unknown field is an error with the nearest known name (a typo must not silently give a default).
FIELDS describes the schema for the web form (Задача 16): type, default, allowed values, help.
Two optional fields (second review, finding 11; PLAN_SECOND_REVIEW.md, Задача 17): `custom_model` ({hf_id, revision —
a commit of 40 hex digits, abstains}) with "model": "custom", and `corpus_file` (a JSONL of rows of the project or a SQuAD
JSON inside the project) with "corpus": "custom". They enter the normalized settings only when given, so the normalized
settings and settings_sha256 of every former file stay the same; `model` and `corpus` then get the names of the registry
(nir4/registry.py::custom_name, prepare_corpus), and normalizing normalized settings gives them again.
A generative model (PLAN_NIR4_FINISH.md, Задача 2: the LLM of the registry or `custom_model` with "kind": "generative",
hf_id, revision, quantization "nf4" or null) is read by the reader `llm` — given, or filled in when the field is absent
(another reader is refused, and `llm` for another model); it runs on the GPU only, and the strategies S3 and S4, which
need the signal of logits (research/method.md §16.8), are refused for it. DEFAULTS do not change.
NER — the second task (PLAN_NER.md, Задача 13): the optional field `task`, "qa" by default or "ner". It enters the
normalized settings only as "ner" (as custom_model and corpus_file), so settings_sha256 of every former file stays the
same. A run "ner" reads an NER model and an NER corpus of the registry (registry.ner_model_names, NER_CORPORA; an NER
model is not admitted to QA and back) with the reader "ner" (filled in when the field is absent), the kind
single_step only (filled in when absent); the fields of the chains, the generator and the review given otherwise than
by default are refused — the NER path of the complex has only single-step tests by the configuration S2. The device
follows the model: Natasha and the stub — the CPU, a transformer — the GPU or the CPU.
The error rate on the valid tests (PLAN_VALIDITY.md, Задача 8; research/validity.md §19): the optional field `validity`,
{"violations": [ALLOW, DEFER, REJECT], "others": [ALLOW, DEFER, REJECT]} — how many violating tests and how many tests
without a violation of every layer the packet takes. It enters the normalized settings only when given (null is the same
as no field); single-step runs of QA only, and the caps of `review`, which it replaces, stay at their defaults.
"""
from __future__ import annotations

import copy
import difflib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re

from nir3 import chain, moves, profiles, search
from nir4 import registry
from scripts.audit_sberquad import canonical, digest

ROOT = registry.ROOT
SCHEMA = "nir4_settings"
NAME = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
KINDS = ("single_step", "chains")
PROFILES = profiles.PROFILES
# P-guard = P-strict + the detectors accepted by the rule of research/method.md §18.7; at the acceptance (Задача 13)
# none was accepted, so the profile is not formed and the default stays P-strict (research/NIR4.md §17)
LATER_PROFILES = {"P-guard": "профиль P-guard не образован: при приёмке (Задача 13) ни один детектор не принят, "
                             "по умолчанию — P-strict; детекторы можно включить опцией `generator.guards`"}
# = nir4.detectors.detectors() (tested): the detectors of semester 4, the guards of the second review (Задача 11) and the
# guard case (PLAN_NIR4_FINISH.md, Задача 1)
DETECTORS = ("predicate_attachment", "group_integrity", "coordination", "focus", "boundaries", "case", "verb_final",
             "object_fronting")
DEVICES = ("cuda", "cpu")
GENERATIVE_REFUSED = ("S3", "S4")  # the strategies a generative model cannot run: no signal of logits (method.md §16.8)
GENERATOR_CHOICES = {"candidates": ("first", "all"), "positions": ("start", "clause"), "casing": ("strict", "lexicon"),
                     "parser_check": ("none", "subtree"), "locality": ("none", "boundary"),
                     "attachment_guards": ("none", "tree")}
FAMILIES = tuple(moves.CONFIG["families"])
OUTPUT_ROOT = "outputs/nir4"
RESERVED = ("cache", "logs")  # under OUTPUT_ROOT: prediction cache and job logs, never a run directory
CACHE_ROOTS = ("outputs", ".cache")

DEFAULTS = {
    "kind": "chains", "chain_mode": "R1", "profile": "P-strict", "strategies": ["S1"], "budgets": [16], "depth": 4,
    "depth_cap": search.CAP, "seed": 0, "strategy_params": {"S1": {"tries": 32}, "S4": {"beam": 4}}, "k_int": 4,
    "generator": {**moves.CONFIG, "attachment_guards": "none", "guards": []}, "reader": "nir3",
    "sample": {"fraction": 1.0, "seed": "nir4-sample", "limit": None}, "device": "cuda", "prediction_cache": None,
    "review": {"cap_per_group": 100, "new_labels_limit": 600, "order_seed": "nir4-review"},
    "bootstrap": {"resamples": 10000, "seed": 20260924}, "min_free_disk_gb": 20, "output": None}

FIELDS = {
    "schema": {"type": "string", "required": True, "choices": [SCHEMA], "help": "тип записи"},
    "name": {"type": "string", "required": True, "help": "имя прогона: строчные латинские буквы, цифры, «_», «.», «-»"},
    "model": {"type": "string", "required": True, "choices": [*registry.model_names(), registry.CUSTOM],
              "help": "модель из реестра; custom — своя модель (поле custom_model), вне протокола"},
    "corpus": {"type": "string", "required": True, "choices": [*registry.CORPORA, registry.CUSTOM],
               "help": "корпус из реестра; custom — свой корпус (поле corpus_file), вне протокола"},
    "kind": {"type": "string", "choices": list(KINDS),
             "help": "single_step — только одношаговые тесты; chains — ещё поиск цепочек и минимизация"},
    "chain_mode": {"type": "string", "choices": list(chain.MODES), "help": "режим цепочек (method.md §16.3)"},
    "profile": {"type": "string", "choices": list(PROFILES), "help": "профиль допустимости шага"},
    "strategies": {"type": "list", "choices": list(search.STRATEGIES),
                   "help": "стратегии поиска; для генеративной модели — только S0, S1, S2"},
    "budgets": {"type": "list[int]", "help": "бюджеты запросов на вопрос, по возрастанию"},
    "depth": {"type": "int", "min": 1, "max": 4, "help": "наибольшая длина цепочки D"},
    "depth_cap": {"type": "int", "min": 1, "help": "ограничение тяжёлых вопросов |S(d)|"},
    "seed": {"type": "int", "min": 0, "help": "семя стратегий"},
    "strategy_params": {"type": "object", "help": "S1: tries (N_try); S4: beam (ширина луча)"},
    "k_int": {"type": "int", "min": 2, "max": 8, "help": "предел полной проверки взаимодействия"},
    "generator": {"type": "object", "help": "конфигурация генератора этапа generate (по умолчанию S2 НИР-2)"},
    "reader": {"type": "string", "choices": list(registry.READERS),
               "help": "nir3 — окна до конца текста; nir2 — адаптер записей НИР-2 (эквивалентность); llm — "
                       "генеративная модель (ставится сам)"},
    "sample": {"type": "object", "help": "fraction — доля контекстов по хешу; seed; limit — первые N вопросов"},
    "device": {"type": "string", "choices": list(DEVICES), "help": "cuda; cpu — только явно"},
    "prediction_cache": {"type": "path|null", "help": "каталог кэша предсказаний (по умолчанию outputs/nir4/cache/<reader>)"},
    "review": {"type": "object", "help": "пакет разбора: предел на группу, предел новых меток, семя порядка"},
    "bootstrap": {"type": "object", "help": "интервалы: число перевыборок и семя"},
    "min_free_disk_gb": {"type": "number", "min": 0, "help": "наименьшее свободное место перед долгими этапами, ГБ"},
    "output": {"type": "path|null", "help": "каталог прогона внутри outputs/nir4/ (по умолчанию outputs/nir4/runs/<name>)"},
    # optional, without a default: present in normalized settings only when given (second review, Задача 17)
    "custom_model": {"type": "custom_model", "help": "своя модель Hugging Face для извлечения ответа: hf_id, revision "
                                                     "(коммит, 40 знаков), abstains; генеративная — kind: generative, "
                                                     "hf_id, revision, quantization (nf4 или null); при \"model\": "
                                                     "\"custom\""},
    "corpus_file": {"type": "file|null", "help": "свой корпус: путь внутри проекта к JSONL строк проекта или SQuAD JSON; "
                                                 "при \"corpus\": \"custom\""},
}
FIELDS["task"] = {"type": "string", "choices": ["qa", registry.NER_TASK],
                  "help": "qa — извлечение ответа (по умолчанию); ner — распознавание именованных сущностей: только "
                          "одношаговые тесты, модели и корпуса NER"}
FIELDS["validity"] = {"type": "validity", "help": "пакет из двух выборок для доли ошибок на пригодных тестах: violations — "
                                               "сколько нарушений, others — сколько тестов без нарушения взять в слоях "
                                               "ALLOW, DEFER, REJECT, например 200, 200, 400; только kind = single_step; "
                                               "пусто — обычный пакет разбора"}
OPTIONAL = ("custom_model", "corpus_file", "task", "validity")
VALIDITY_SAMPLES = ("violations", "others")  # research/validity.md §19.1; the numbers are those of the layers in the order
VALIDITY_LAYERS = ("ALLOW", "DEFER", "REJECT")  # = validity.LAYERS (tested)
# the fields an NER run may not set otherwise than by default (PLAN_NER.md, Задача 13)
NER_FIXED = ("chain_mode", "profile", "strategies", "budgets", "depth", "depth_cap", "strategy_params", "k_int",
             "generator", "review")
for _field, _default in DEFAULTS.items():
    FIELDS[_field]["default"] = _default
del _field, _default


class SettingsError(ValueError):
    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("файл настроек не прошёл проверку:\n" + "\n".join(f"- {p}" for p in self.problems))


def show(value):
    return json.dumps(value, ensure_ascii=False)


def unknown(where, keys, known):
    problems = []
    for key in keys:
        if key not in known:
            near = difflib.get_close_matches(str(key), list(known), n=1)
            hint = f"; возможно, имелось в виду `{near[0]}`" if near else f"; допустимые поля: {', '.join(known)}"
            problems.append(f"неизвестное поле `{where}{key}`{hint}")
    return problems


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def finite(value):
    """A number that is not a bool, infinity or NaN (REVIEW.md, finding 12; PLAN_REVIEW_FIXES.md, Задача 11)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def dumps(normalized):
    """The JSON of normalized settings: standard JSON only (allow_nan=False — no Infinity or NaN in a file)."""
    return json.dumps(normalized, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False) + "\n"


def integer(problems, field, value, low=None, high=None):
    if not is_int(value):
        problems.append(f"поле `{field}`: значение {show(value)} — нужно целое число")
        return False
    if (low is not None and value < low) or (high is not None and value > high):
        span = f"от {low} до {high}" if high is not None else f"не меньше {low}"
        problems.append(f"поле `{field}`: значение {value} — нужно целое {span}")
        return False
    return True


def choice(problems, field, value, allowed, later=None):
    # the type first: a list or an object is not a value of a choice, and `in` on a dict of later values would raise
    # TypeError (second review, finding 10: HTTP 500 on /runs/upload, a trace in scripts/nir4.py run)
    if not isinstance(value, str):
        problems.append(f"поле `{field}`: значение {show(value)} — нужна строка, допустимо: {', '.join(allowed)}")
        return False
    if value in allowed:
        return True
    if later and value in later:
        problems.append(f"поле `{field}`: {later[value]}")
    else:
        problems.append(f"поле `{field}`: значение {show(value)} — допустимо: {', '.join(allowed)}")
    return False


def merged(problems, field, value, default):
    """A nested object merged over its default; unknown keys are problems."""
    if not isinstance(value, dict):
        problems.append(f"поле `{field}`: значение {show(value)} — нужен объект с полями {', '.join(default)}")
        return copy.deepcopy(default)
    problems.extend(unknown(f"{field}.", value, list(default)))
    return {**copy.deepcopy(default), **{k: v for k, v in value.items() if k in default}}


def fold(path_text, windows=None):
    """A path for comparison: without case where the file system ignores it (os.path.normcase: Windows), with «/»
    (second review, finding 12: outputs/nir4/Cache/x is the cache on Windows). On Windows the dots and spaces at the
    end of a component are dropped too, as the file system drops them: outputs/nir4/cache./x and cache /x are the cache
    (THIRD_REVIEW.md, finding 9)."""
    windows = os.name == "nt" if windows is None else windows
    text = (path_text.lower() if windows else os.path.normcase(path_text)).replace("\\", "/")
    if windows:
        text = "/".join(part if part in (".", "..") else part.rstrip(". ") for part in text.split("/"))
    return text


def inside(path_text, roots):
    """The project-relative POSIX path if `path_text` is relative, has no '..' and lies under one of the roots."""
    if not isinstance(path_text, str) or not path_text.strip():
        return None
    path = PurePosixPath(path_text.replace("\\", "/"))
    if path.is_absolute() or re.match(r"^[A-Za-z]:", path_text) or ".." in path.parts:
        return None
    text = path.as_posix()
    return text if any(text == r or text.startswith(r + "/") for r in roots) else None


def project_file(path_text):
    """The POSIX path of a file inside the project (relative, without '..'), or None."""
    if not isinstance(path_text, str) or not path_text.strip():
        return None
    path = PurePosixPath(path_text.replace("\\", "/"))
    if path.is_absolute() or re.match(r"^[A-Za-z]:", path_text) or ".." in path.parts:
        return None
    return path.as_posix()


def check_model(problems, value, result):
    """`model` (and `custom_model`): a model of the registry, or a model of the user — then `model` becomes its name."""
    model = value["model"]
    if value.get("task") == registry.NER_TASK:
        if "custom_model" in value:
            problems.append("поле `custom_model`: своя модель для задачи ner не поддерживается")
            return False
        return choice(problems, "model", model, registry.ner_model_names())
    if isinstance(model, str) and registry.is_ner_model(model):
        problems.append(f'поле `model`: {show(model)} — модель NER, она работает только с "task": "ner"')
        return False
    if "custom_model" not in value and not (isinstance(model, str) and
                                            (model == registry.CUSTOM or model.startswith(registry.CUSTOM_PREFIX))):
        return choice(problems, "model", model, [*registry.model_names(), registry.CUSTOM])
    if "custom_model" not in value:
        problems.append(f"поле `model`: значение {show(model)} — своя модель задаётся полем custom_model")
        return False
    issues = registry.custom_problems(value["custom_model"])
    if issues:
        problems.extend(i if i.startswith("поле") or i.startswith("неизвестное") else f"поле `custom_model`: {i}"
                        for i in issues)
        return False
    spec = {k: value["custom_model"][k] for k in registry.custom_fields(value["custom_model"])}
    name = registry.custom_name(spec)
    if model not in (registry.CUSTOM, name):
        problems.append(f"поле `model`: значение {show(model)} — со своей моделью нужно \"custom\"")
        return False
    result["model"], result["custom_model"] = name, spec
    return True


def check_corpus(problems, value, result):
    """`corpus` (and `corpus_file`): a corpus of the registry, or a corpus file of the user — then `corpus` becomes its
    name (by the SHA-256 of the file: a changed file gives another name and a stored run refuses)."""
    corpus = value["corpus"]
    if value.get("task") == registry.NER_TASK:
        if "corpus_file" in value:
            problems.append("поле `corpus_file`: свой корпус для задачи ner не поддерживается")
            return False
        return choice(problems, "corpus", corpus, list(registry.NER_CORPORA))
    if isinstance(corpus, str) and registry.is_ner_corpus(corpus):
        problems.append(f'поле `corpus`: {show(corpus)} — корпус NER, он читается только с "task": "ner"')
        return False
    if "corpus_file" not in value and not (isinstance(corpus, str) and
                                           (corpus == registry.CUSTOM or corpus.startswith(registry.CUSTOM_PREFIX))):
        return choice(problems, "corpus", corpus, [*registry.CORPORA, registry.CUSTOM])
    if "corpus_file" not in value:
        problems.append(f"поле `corpus`: значение {show(corpus)} — свой корпус задаётся полем corpus_file")
        return False
    path = project_file(value["corpus_file"])
    if path is None:
        problems.append(f"поле `corpus_file`: значение {show(value['corpus_file'])} — относительный путь к файлу внутри "
                        "проекта, без «..»")
        return False
    try:
        if registry.is_custom_corpus(corpus) and not (registry.ROOT / path).is_file():
            # a stored run whose source file was moved: its copy is read (THIRD_REVIEW.md, finding 4)
            name = registry.custom_corpus(corpus)["name"]
        else:
            name, _ = registry.prepare_corpus(path)
    except registry.RegistryError as error:
        problems.append(f"поле `corpus_file`: {error}")
        return False
    if corpus not in (registry.CUSTOM, name):
        problems.append(f"поле `corpus`: значение {show(corpus)} — со своим корпусом нужно \"custom\" (файл {path} "
                        f"сейчас даёт {name}; если он изменился, это другой корпус)")
        return False
    result["corpus"], result["corpus_file"] = name, path
    return True


def check_line_separator(problems, result):
    """A corpus of the user one of whose answers holds U+2028, U+2029 or U+0085 runs single-step only: the records of
    the search of NIR-3 carry the text of the answer and are read line by line, and such a text cuts one
    (FOURTH_REVIEW.md, О2)."""
    if result["kind"] != "chains" or not registry.is_custom_corpus(result["corpus"]):
        return
    separator = registry.custom_line_separator(result["corpus"])
    if separator is not None:
        problems.append(f'поле `kind`: "chains" со своим корпусом, где ответ вопроса {separator[0]} содержит '
                        f"разделитель строк {separator[1]} (U+2028, U+2029 или U+0085), невозможен: записи поиска "
                        'цепочек несут текст ответа и читаются построчно, такой текст разорвал бы запись; укажите '
                        '"kind": "single_step" или уберите символ из ответа')


def check_strategies(problems, value):
    if not isinstance(value, list) or not value:
        problems.append(f"поле `strategies`: значение {show(value)} — нужен непустой список из "
                        + ", ".join(search.STRATEGIES))
        return value
    for item in value:
        choice(problems, "strategies", item, search.STRATEGIES)
    if len(set(map(str, value))) != len(value):
        problems.append(f"поле `strategies`: значение {show(value)} — стратегии повторяются")
    return sorted(value, key=lambda s: search.STRATEGIES.index(s) if s in search.STRATEGIES else 99)


def check_budgets(problems, value):
    if not isinstance(value, list) or not value:
        problems.append(f"поле `budgets`: значение {show(value)} — нужен непустой список целых чисел ≥ 1")
        return
    if not all(is_int(b) and b >= 1 for b in value):
        problems.append(f"поле `budgets`: значение {show(value)} — каждый бюджет — целое число ≥ 1")
    elif any(a >= b for a, b in zip(value, value[1:])):
        problems.append(f"поле `budgets`: значение {show(value)} — бюджеты идут по возрастанию без повторов, "
                        f"например {show(sorted(set(value)))}")


def check_validity(problems, value, result, ner):
    """`validity`: the two samples of the packet (research/validity.md §19.1), only for the single-step tests of QA."""
    if ner:
        problems.append("поле `validity`: для задачи ner не поддерживается — у прогона NER нет пакета разбора")
        return
    if result["kind"] != "single_step":
        problems.append('поле `validity`: только для одношаговых тестов — укажите "kind": "single_step"')
    if not isinstance(value, dict):
        problems.append(f"поле `validity`: значение {show(value)} — нужен объект с полями {', '.join(VALIDITY_SAMPLES)}")
        return
    problems.extend(unknown("validity.", value, list(VALIDITY_SAMPLES)))
    for sample in VALIDITY_SAMPLES:
        numbers = value.get(sample)
        if not (isinstance(numbers, list) and len(numbers) == len(VALIDITY_LAYERS) and all(is_int(n) and n >= 1 for n in numbers)):
            problems.append(f"поле `validity.{sample}`: значение {show(numbers)} — нужны три целых числа не меньше 1: сколько "
                            f"тестов взять в слоях {', '.join(VALIDITY_LAYERS)}")
    for field in ("cap_per_group", "new_labels_limit"):
        if isinstance(result["review"], dict) and result["review"].get(field) != DEFAULTS["review"][field]:
            problems.append(f"поле `review.{field}`: вместе с `validity` не действует — размер пакета задаёт `validity`; "
                            "уберите это поле")
    result["validity"] = {sample: value.get(sample) for sample in VALIDITY_SAMPLES}


def check_generator(problems, value):
    generator = merged(problems, "generator", value, DEFAULTS["generator"])
    for key, allowed in GENERATOR_CHOICES.items():
        choice(problems, f"generator.{key}", generator[key], allowed)
    families = generator["families"]
    if not isinstance(families, list) or not families:
        problems.append(f"поле `generator.families`: значение {show(families)} — нужен непустой список из "
                        + ", ".join(FAMILIES))
    else:
        for family in families:
            choice(problems, "generator.families", family, FAMILIES)
        if len(set(map(str, families))) != len(families):
            problems.append(f"поле `generator.families`: значение {show(families)} — семейства повторяются")
        generator["families"] = sorted(families, key=lambda f: FAMILIES.index(f) if f in FAMILIES else 99)
    guards = generator["guards"]
    if not isinstance(guards, list):
        problems.append(f"поле `generator.guards`: значение {show(guards)} — нужен список детекторов из "
                        + ", ".join(DETECTORS))
    else:
        for guard in guards:
            choice(problems, "generator.guards", guard, DETECTORS)
        if len(set(map(str, guards))) != len(guards):
            problems.append(f"поле `generator.guards`: значение {show(guards)} — детекторы повторяются")
        generator["guards"] = sorted(guards, key=lambda g: DETECTORS.index(g) if g in DETECTORS else 99)
    return generator


def normalize(value):
    """The normalized settings of research/NIR4.md §4.2; SettingsError with every problem otherwise."""
    if not isinstance(value, dict):
        raise SettingsError([f"настройки — один JSON-объект, а не {type(value).__name__}"])
    problems = unknown("", value, list(FIELDS))
    for field, facts in FIELDS.items():
        if facts.get("required") and field not in value:
            problems.append(f"нет обязательного поля `{field}`")
    result = {**copy.deepcopy(DEFAULTS), **{k: copy.deepcopy(v) for k, v in value.items() if k in FIELDS}}
    ner = "task" in value and choice(problems, "task", value["task"], FIELDS["task"]["choices"]) \
        and value["task"] == registry.NER_TASK
    result.pop("task", None)  # "qa" is the default: the normalized settings of a QA run have no `task`
    if ner:
        result["task"] = registry.NER_TASK
    if "schema" in value and value["schema"] != SCHEMA:
        problems.append(f"поле `schema`: значение {show(value['schema'])} — нужно {show(SCHEMA)}")
    if "name" in value and not (isinstance(value["name"], str) and NAME.fullmatch(value["name"])):
        problems.append(f"поле `name`: значение {show(value['name'])} — строчные латинские буквы, цифры, «_», «.», «-», "
                        "не длиннее 64 знаков, первым — буква или цифра")
    model_ok = "model" in value and check_model(problems, value, result)
    corpus_ok = "corpus" in value and check_corpus(problems, value, result)
    for field, base in (("custom_model", "model"), ("corpus_file", "corpus")):
        if field in value and base not in value:
            problems.append(f"поле `{field}`: нужно и поле `{base}` со значением \"custom\"")
    if ner:
        check_ner(problems, value, result, model_ok, corpus_ok)
    elif model_ok and corpus_ok:
        ok, reason = registry.admitted(result["model"], result["corpus"])
        if not ok:
            problems.append(f"модель `{result['model']}` не допущена к корпусу `{result['corpus']}`: {reason}")
    if choice(problems, "kind", result["kind"], KINDS) and corpus_ok and not ner:
        check_line_separator(problems, result)
    choice(problems, "chain_mode", result["chain_mode"], chain.MODES)
    choice(problems, "profile", result["profile"], PROFILES, LATER_PROFILES)
    result["strategies"] = check_strategies(problems, result["strategies"])
    check_budgets(problems, result["budgets"])
    integer(problems, "depth", result["depth"], 1, 4)
    integer(problems, "depth_cap", result["depth_cap"], 1)
    integer(problems, "seed", result["seed"], 0)
    integer(problems, "k_int", result["k_int"], 2, 8)
    params = merged(problems, "strategy_params", result["strategy_params"], DEFAULTS["strategy_params"])
    for strategy, key in (("S1", "tries"), ("S4", "beam")):
        params[strategy] = merged(problems, f"strategy_params.{strategy}", params[strategy],
                                  DEFAULTS["strategy_params"][strategy])
        integer(problems, f"strategy_params.{strategy}.{key}", params[strategy][key], 1)
    result["strategy_params"] = params
    result["generator"] = check_generator(problems, result["generator"])
    if ner:
        pass  # the reader and the device of an NER run: check_ner
    elif model_ok and registry.generative(result["model"]):  # PLAN_NIR4_FINISH.md, Задача 2
        if "reader" not in value:
            result["reader"] = "llm"
        elif result["reader"] != "llm":
            problems.append(f"поле `reader`: значение {show(result['reader'])} — генеративную модель читает только "
                            "\"llm\" (поле можно не указывать)")
        hidden = [x for x in result["strategies"] if x in GENERATIVE_REFUSED] if isinstance(result["strategies"],
                                                                                            list) else []
        if hidden:
            problems.append(f"поле `strategies`: стратегии {', '.join(hidden)} недоступны для генеративной модели — им нужен "
                            "сигнал логитов эталонного ответа (research/method.md §16.8); можно S0, S1, S2")
        if result["device"] == "cpu":
            problems.append('поле `device`: генеративная модель работает только на GPU (research/llm_protocol.md §2) — '
                            'укажите "device": "cuda"')
    elif model_ok and result["reader"] == "llm":
        problems.append(f"поле `reader`: \"llm\" — только для генеративной модели, а `{result['model']}` извлекает "
                        "ответ; допустимо nir3, nir2")
    if not ner:
        choice(problems, "reader", result["reader"], registry.READERS)
    sample = result["sample"] = merged(problems, "sample", result["sample"], DEFAULTS["sample"])
    if isinstance(sample["fraction"], int) and not isinstance(sample["fraction"], bool):
        # settings_sha256 hashes the canonical JSON, where 1 != 1.0: a whole number in this float field (typed into
        # the form, or written in a file) is the same share as its float (FOURTH_REVIEW.md, О3)
        sample["fraction"] = float(sample["fraction"])
    fraction = sample["fraction"]
    if not (finite(fraction) and 0 < fraction <= 1):
        problems.append(f"поле `sample.fraction`: значение {show(fraction)} — нужно число больше 0 и не больше 1")
    if not (isinstance(sample["seed"], str) and sample["seed"]):
        problems.append(f"поле `sample.seed`: значение {show(sample['seed'])} — нужна непустая строка")
    if sample["limit"] is not None:
        integer(problems, "sample.limit", sample["limit"], 1)
    if choice(problems, "device", result["device"], DEVICES) and model_ok and not ner:
        if result["device"] == "cuda" and not registry.needs_gpu(result["model"]):
            problems.append('поле `device`: модель stub не использует GPU — укажите "device": "cpu"')
    review = result["review"] = merged(problems, "review", result["review"], DEFAULTS["review"])
    integer(problems, "review.cap_per_group", review["cap_per_group"], 1)
    integer(problems, "review.new_labels_limit", review["new_labels_limit"], 1)
    if not (isinstance(review["order_seed"], str) and review["order_seed"]):
        problems.append(f"поле `review.order_seed`: значение {show(review['order_seed'])} — нужна непустая строка")
    if result.pop("validity", None) is not None:  # null or no field: the packet of every former run
        check_validity(problems, value["validity"], result, ner)
    boot = result["bootstrap"] = merged(problems, "bootstrap", result["bootstrap"], DEFAULTS["bootstrap"])
    integer(problems, "bootstrap.resamples", boot["resamples"], 1)
    integer(problems, "bootstrap.seed", boot["seed"], 0)
    free = result["min_free_disk_gb"]
    if isinstance(free, float) and free.is_integer():  # 20.0 is 20 — the type of the default (FOURTH_REVIEW.md, О3)
        free = result["min_free_disk_gb"] = int(free)
    if not (finite(free) and free >= 0):
        problems.append(f"поле `min_free_disk_gb`: значение {show(free)} — нужно конечное число ≥ 0")
    if result["prediction_cache"] is None:
        result["prediction_cache"] = f"{OUTPUT_ROOT}/cache/{result['reader']}"
    else:
        cache = inside(result["prediction_cache"], CACHE_ROOTS)
        if cache is None:
            problems.append(f"поле `prediction_cache`: значение {show(result['prediction_cache'])} — относительный путь "
                            "внутри outputs/ или .cache/, без «..»")
        result["prediction_cache"] = cache
    if result["output"] is None:
        if isinstance(value.get("name"), str):
            result["output"] = f"{OUTPUT_ROOT}/runs/{value['name']}"
    else:
        output = inside(result["output"], [OUTPUT_ROOT])
        if output is None or output == OUTPUT_ROOT:
            problems.append(f"поле `output`: значение {show(result['output'])} — относительный путь внутри "
                            f"{OUTPUT_ROOT}/, без «..»")
        elif inside(fold(output), [fold(f"{OUTPUT_ROOT}/{d}") for d in RESERVED]):
            problems.append(f"поле `output`: каталоги {', '.join(f'{OUTPUT_ROOT}/{d}/' for d in RESERVED)} заняты "
                            "кэшем и журналами задач")
        result["output"] = output
    if problems:
        raise SettingsError(problems)
    return result


def check_ner(problems, value, result, model_ok, corpus_ok):
    """The rules of an NER run (PLAN_NER.md, Задача 13): admission, kind and reader filled in or checked, the fields of
    the chains, the generator and the review only by default, the device of the model."""
    if model_ok and corpus_ok:
        ok, reason = registry.ner_admitted(result["model"], result["corpus"])
        if not ok:
            problems.append(f"модель `{result['model']}` не допущена к корпусу `{result['corpus']}`: {reason}")
    if "kind" not in value:
        result["kind"] = "single_step"
    elif result["kind"] != "single_step":
        problems.append(f'поле `kind`: значение {show(result["kind"])} — для задачи ner только "single_step": цепочек '
                        "NER в комплексе нет (поле можно не указывать)")
    if "reader" not in value:
        result["reader"] = registry.NER_READER
    elif result["reader"] != registry.NER_READER:
        problems.append(f'поле `reader`: значение {show(result["reader"])} — модель NER читает только '
                        f'"{registry.NER_READER}" (поле можно не указывать)')
    for field in NER_FIXED:
        if field in value and value[field] != DEFAULTS[field]:
            problems.append(f"поле `{field}`: для задачи ner задаётся только по умолчанию — в комплексе у NER только "
                            "одношаговые тесты в конфигурации генератора S2, без цепочек и пакета разбора")
    if model_ok and isinstance(result["device"], str) and result["device"] in DEVICES:
        if result["device"] not in registry.ner_devices(result["model"]):
            problems.append(f'поле `device`: модель {result["model"]} работает только на CPU — укажите "device": "cpu"')


def load(path):
    """The normalized settings of a JSON file; SettingsError with the place of a syntax error."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except OSError as error:
        raise SettingsError([f"файл настроек не читается: {error}"]) from None
    except UnicodeDecodeError:
        raise SettingsError(["файл настроек не в кодировке UTF-8"]) from None
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise SettingsError([f"ошибка JSON в строке {error.lineno}, столбце {error.colno}: {error.msg}"]) from None
    except ValueError as error:  # an integer of more than 4300 digits (PLAN_REVIEW_FIXES.md, Задача 24)
        raise SettingsError([f"файл настроек не разбирается: {error}"]) from None
    return normalize(value)


def settings_sha256(normalized):
    """SHA-256 of the canonical normalized settings without `name` and `output` (research/NIR4.md §4.2)."""
    return digest(canonical({k: v for k, v in normalized.items() if k not in ("name", "output")}))


def deviations(normalized):
    """Fields that differ from the defaults (the report lists them)."""
    defaults = {**DEFAULTS, "prediction_cache": f"{OUTPUT_ROOT}/cache/{normalized['reader']}",
                "output": f"{OUTPUT_ROOT}/runs/{normalized['name']}"}
    found = {k: normalized[k] for k in DEFAULTS if normalized[k] != defaults[k]}
    return {**found, **{k: normalized[k] for k in OPTIONAL if k in normalized}}


def output_dir(normalized):
    return ROOT / normalized["output"]
