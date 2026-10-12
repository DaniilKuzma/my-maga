"""The check on an LLM (the second review, finding 16; PLAN_SECOND_REVIEW.md, Задачи 13–15; research/llm_protocol.md).

install-check [--install] — §2: `pip install --dry-run` of requirements-llm.txt must add only its own packages; with
           --install they are installed, then `pip check` must be clean and `pip freeze` of every former package the same
           -> outputs/nir4/review2/llm/install.json with the branch of the rule (nf4 — Qwen2.5-7B-Instruct in 4 bits;
           bf16 — Qwen2.5-3B-Instruct).
download — the model of the branch at the commit of `main`: every file but .gitattributes into .cache/nir4_llm/, their
           SHA-256, the chat template, the end tokens -> model.json (written once; the files of a later download must be
           the same).
dev [--rows 50] [--passes 2] — §9, before the protocol is registered: the first rows of data/sberquad_val_dev.jsonl,
           generated `passes` times without the cache, the model loaded again for every pass; the raw answers of the
           passes compared byte for byte; the format of the answers -> dev.json (counts only).
sources [--ea], tests [--ea] — §5: the distinct (context, question) of the sources, then of the ALLOW tests of S2 on
           sberquad_val_eval and xquad_ru (E_A with --ea) into the cache; only when research/llm_protocol.md is
           registered (protocol_addendum llm_protocol with its current SHA-256) and the free memory of the card is enough
           -> runs.json (invocations: pairs, calls, seconds, the card before and the peak).
analysis [--ea] — §1, §4, §6, §7 from the cache only (no model): Л1–Л4 and the table with the four encoders of the main
           experiment -> analysis.json (counts, shares, intervals, hashes); the predictions with the texts of the answers
           -> outputs/nir4/review2/llm/predictions/ (not in git).
Only paths, hashes and counts are printed; the texts of the corpora and the answers are not.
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
from nir4 import llm  # noqa: E402
from scripts.audit_sberquad import canonical, digest, write_atomic  # noqa: E402

PROTOCOL = "research/llm_protocol.md"
PROTOCOL_KEY = "llm_protocol"
REQUIREMENTS = ROOT / "requirements-llm.txt"
DEV = llm.OUTPUT / "dev.json"
RUNS = llm.OUTPUT / "runs.json"
ANALYSIS = llm.OUTPUT / "analysis.json"
PREDICTIONS = llm.OUTPUT / "predictions"
DEV_INPUT = ("data/sberquad_val_dev.jsonl", "67befae1e1413238e921afab42e476aba87accc946414182e6996a523b45098a")
SUITES = {
    "sberquad_val_eval": ("outputs/nir2/eval/suites/sberquad_val_eval/S2/suite.jsonl",
                          "9a64b9b67e50ac00286903fe10dc900e8f6f525ec194eca50aee22f3de0ed733"),
    "xquad_ru": ("outputs/nir2/eval/suites/xquad_ru/S2/suite.jsonl",
                 "a326a9975e307d26bcf92224a35fcca25b105d2cddda27774f29964413a509bd"),
    "sberquad_train_free_a": ("outputs/nir2/extension/suites/sberquad_train_free_a/suite.jsonl",
                              "1a139a543bd6d8dea7a70b58baaa45b85e9c896f0f38efbdfc5ab5b906bd08ff"),
}
MAIN = ("sberquad_val_eval", "xquad_ru")
E_A = "sberquad_train_free_a"
ENCODERS = ("mbert_squad1", "xlmr_large_squad2", "mdeberta_squad2", "mbert_tydiqa")
EXTRA_TYPES = ("outside_text",)
EA_LIMIT_SECONDS = 1.5 * 3600  # §5: E_A only when the two corpora took no longer


class EvalError(Exception):
    pass


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def dump(value):
    return json.dumps(value, ensure_ascii=False, indent=1) + "\n"


def write(path, document):
    write_atomic(Path(path), dump(document))


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


# ---- install-check (§2) -------------------------------------------------------------------------------------------

def pins(path=REQUIREMENTS):
    """{normalised name: version} of the == lines of a requirements file."""
    found = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" in line and not line.startswith("-"):
            name, version = line.split("==", 1)
            found[name.strip().lower().replace("_", "-")] = version.strip()
    return found


def freeze_map(text):
    found = {}
    for line in text.splitlines():
        if "==" in line:
            name, version = line.split("==", 1)
            found[name.strip().lower().replace("_", "-")] = version.strip()
        elif line.strip():
            found[line.strip()] = None
    return found


def would_install(text):
    """{name: version} of the line «Would install a-1 b-2» of `pip install --dry-run`."""
    for line in text.splitlines():
        if line.startswith("Would install "):
            out = {}
            for item in line[len("Would install "):].split():
                name, _, version = item.rpartition("-")
                out[name.lower().replace("_", "-")] = version
            return out
    return {}


def pip(*args):
    done = subprocess.run([sys.executable, "-X", "utf8", "-m", "pip", *args], capture_output=True, text=True,
                          encoding="utf-8", cwd=ROOT)
    return done.returncode, done.stdout + done.stderr


def install_problems(before, dry, after, wanted):
    """The reasons the rule of §2 fails (empty when it holds): the dry run adds only the pinned packages of
    requirements-llm.txt, nothing pinned before changes, and after the install the new packages are exactly those."""
    problems = []
    for name, version in dry.items():
        if name in before:
            problems.append(f"dry run changes {name} {before[name]} -> {version}")
        elif wanted.get(name) != version:
            problems.append(f"dry run adds {name}=={version}, not pinned in requirements-llm.txt")
    if after is not None:
        changed = {n: (v, after.get(n)) for n, v in before.items() if after.get(n) != v}
        if changed:
            problems.append(f"pip freeze differs for former packages: {sorted(changed)}")
        new = {n: v for n, v in after.items() if n not in before}
        if new != wanted:
            problems.append(f"new packages {new} differ from requirements-llm.txt {wanted}")
    return problems


def install_check(install=False, output=llm.INSTALL):
    wanted = pins()
    code, freeze_text = pip("freeze")
    before = freeze_map(freeze_text)
    code, dry_text = pip("install", "--dry-run", "-c", "requirements-lock.txt", "-r", relative(REQUIREMENTS))
    if code:
        raise EvalError(f"pip install --dry-run failed: {dry_text[-2000:]}")
    dry = would_install(dry_text)
    problems = install_problems(before, dry, None, wanted)
    document = {"schema": "llm_install", "requirements": relative(REQUIREMENTS),
                "requirements_sha256": digest(REQUIREMENTS.read_bytes()), "python": sys.version.split()[0],
                "pinned": wanted, "dry_run_would_install": dry, "former_packages": len(before), "installed": False}
    if install and not problems:
        code, text = pip("install", "-c", "requirements-lock.txt", "-r", relative(REQUIREMENTS))
        if code:
            raise EvalError(f"pip install failed: {text[-2000:]}")
        check_code, check_text = pip("check")
        _, after_text = pip("freeze")
        after = freeze_map(after_text)
        problems = install_problems(before, dry, after, wanted)
        if check_code:
            problems.append("pip check: " + check_text.strip()[-1000:])
        document.update(installed=True, pip_check={"ok": not check_code, "output": check_text.strip()},
                        new_packages={n: v for n, v in after.items() if n not in before},
                        former_packages_unchanged=all(after.get(n) == v for n, v in before.items()))
    document["problems"] = problems
    document["branch"] = "nf4" if not problems and (document["installed"] or not install) else "bf16"
    document["model"] = next(n for n, c in llm.CANDIDATES.items() if c["quantization"] ==
                             (None if document["branch"] == "bf16" else "nf4"))
    write(output, document)
    return document


# ---- download (§2) ------------------------------------------------------------------------------------------------

def download(name=None):
    from huggingface_hub import HfApi, hf_hub_download
    install = read_json(llm.INSTALL)
    if name is None:
        if not install:
            raise EvalError("нет install.json: сначала install-check")
        if install["branch"] == "nf4" and not install.get("installed"):
            raise EvalError("ветка nf4 выбрана, но пакеты не установлены: install-check --install")
        name = install["model"]
    spec = llm.CANDIDATES[name]
    previous = read_json(llm.RECORD)
    api = HfApi()
    revision = previous["revision"] if previous else api.model_info(spec["hf_id"]).sha
    files = sorted(f for f in api.list_repo_files(spec["hf_id"], revision=revision) if f != ".gitattributes")
    facts = {"name": name, "hf_id": spec["hf_id"], "revision": revision}
    directory = llm.model_dir(facts)
    for file in files:
        hf_hub_download(spec["hf_id"], file, revision=revision, local_dir=directory)
    hashes = {f: {"sha256": digest((directory / f).read_bytes()), "bytes": (directory / f).stat().st_size}
              for f in files}
    if previous is not None and previous["files"] != hashes:
        raise EvalError("файлы модели отличаются от записанных в model.json")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(directory)
    generation = json.loads((directory / "generation_config.json").read_text(encoding="utf-8"))
    eos = generation["eos_token_id"]
    eos = eos if isinstance(eos, list) else [eos]
    from importlib.metadata import version
    document = previous or {
        "schema": "llm_model", "name": name, "hf_id": spec["hf_id"], "revision": revision,
        "url": f"https://huggingface.co/{spec['hf_id']}/tree/{revision}", "quantization": spec["quantization"],
        "license": spec["license"], "files": hashes, "parameters": parameter_count(directory, files),
        "chat_template_sha256": digest(tokenizer.chat_template), "eos_token_id": eos,
        "generation_config_json": {k: generation[k] for k in sorted(generation)},
        "tokenizer_is_fast": bool(tokenizer.is_fast), "install": install,
        "packages": {p: version(p) for p in ("torch", "transformers", "tokenizers", "safetensors", "huggingface_hub",
                                             "bitsandbytes", "accelerate") if installed(p)},
        "min_free_mib_before_load": spec["min_free_mib"]}
    document["settings"] = llm.settings(document)
    document["settings_sha256"] = llm.settings_sha256(document)
    write(llm.RECORD, document)
    return document


def installed(package):
    from importlib.metadata import PackageNotFoundError, version
    try:
        version(package)
        return True
    except PackageNotFoundError:
        return False


def parameter_count(directory, files):
    from safetensors import safe_open
    total = 0
    for file in files:
        if file.endswith(".safetensors"):
            with safe_open(str(directory / file), "pt") as weights:
                for key in weights.keys():
                    count = 1
                    for size in weights.get_slice(key).get_shape():
                        count *= size
                    total += count
    return total


# ---- the card (rule 8) ---------------------------------------------------------------------------------------------

def card():
    from nir4.pipeline import gpu_state
    return gpu_state()


def require_card(minimum):
    state = card()
    if state is None:
        raise EvalError("nvidia-smi недоступен: GPU не найден")
    if state["memory_free_mib"] < minimum:
        raise EvalError(f"карта занята: свободно {state['memory_free_mib']} МиБ из {state['memory_total_mib']}, нужно "
                        f"не меньше {minimum} (research/llm_protocol.md §10); освободите карту и повторите")
    return state


def required_mib(facts):
    """§10: before dev — the estimate of the record; after dev — its peak + 1 GiB (not below the estimate's floor of
    the peak, the CUDA context comes on top of the allocated memory)."""
    dev = read_json(DEV)
    if dev and dev.get("passes"):
        return max(p["device"]["peak_vram_mib"] for p in dev["passes"]) + 1024
    return facts["min_free_mib_before_load"]


# ---- dev (§9) -----------------------------------------------------------------------------------------------------

def dev_rows(rows):
    path, sha = DEV_INPUT
    data = (ROOT / path).read_bytes()
    if digest(data) != sha:
        raise EvalError(f"{path}: SHA-256 differs from the protocol")
    out = []
    for line in data.decode("utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
        if len(out) == rows:
            break
    return out


def format_counts(rows, answers):
    """The format of the answers (§9): placement, empties and refusals, the steps of the postprocessing, stops."""
    from nir2 import oracle
    em = f1 = 0.0
    counts = Counter()
    for row, entry in zip(rows, answers):
        view = llm.prediction(row["context"], entry)
        counts["verbatim"] += view["verbatim"]
        counts["located_ignoring_case"] += view["located"]
        counts["empty"] += view["empty"]
        counts["outside_text"] += (not view["empty"]) and not view["located"]
        for flag, value in view["flags"].items():
            counts[f"step_{flag}"] += value
        counts[f"stopped_{view['stopped']}"] += 1
        e, f = oracle.score(view["text"], row["answers"]["text"])
        em, f1 = em + e, f1 + f
    n = len(rows)
    return {"questions": n, **{k: counts[k] for k in sorted(counts)},
            "shares": {k: round(counts[k] / n, 4) for k in ("verbatim", "located_ignoring_case", "empty",
                                                             "outside_text")},
            "mean_em": round(em / n, 4), "mean_f1": round(f1 / n, 4),
            "max_prompt_tokens": max(a["prompt_tokens"] for a in answers),
            "max_new_tokens": max(a["new_tokens"] for a in answers)}


def dev(rows=50, passes=2, make_generator=None):
    facts = llm.record()
    data = dev_rows(rows)
    document = {"schema": "llm_dev", "protocol": PROTOCOL, "protocol_sha256": digest((ROOT / PROTOCOL).read_bytes()),
                "input": DEV_INPUT[0], "input_sha256": DEV_INPUT[1], "rows": len(data),
                "ids": [str(r["id"]) for r in data], "model": facts["name"], "revision": facts["revision"],
                "settings_sha256": llm.settings_sha256(facts), "postprocess_version": llm.POSTPROCESS_VERSION,
                "passes": []}
    answers_by_pass = []
    for number in range(passes):
        state = None if make_generator else require_card(required_mib(facts))
        started = time.perf_counter()
        generator = make_generator() if make_generator else llm.Generator(facts)
        loaded = time.perf_counter()
        answers = [generator.generate(r["context"], r["question"]) for r in data]
        done = time.perf_counter()
        answers_by_pass.append(answers)
        document["passes"].append({"pass": number + 1, "card_before": state, "load_seconds": round(loaded - started, 2),
                                   "generate_seconds": round(done - loaded, 2),
                                   "seconds_per_request": round((done - loaded) / len(data), 3),
                                   "device": generator.device_info(),
                                   "raw_sha256": digest(canonical([a["raw"] for a in answers]))})
        if hasattr(generator, "close"):
            generator.close()
    first = answers_by_pass[0]
    same = [all(p[i]["raw"].encode("utf-8") == first[i]["raw"].encode("utf-8") for p in answers_by_pass)
            for i in range(len(data))]
    document["repeatability"] = {"passes": passes, "equal_byte_for_byte": sum(same), "of": len(data),
                                 "differing_ids": [str(r["id"]) for r, s in zip(data, same) if not s]}
    document["format"] = format_counts(data, first)
    per_request = max(p["seconds_per_request"] for p in document["passes"])
    calls = {c: len(suite_pairs(c, "sources")) + len(suite_pairs(c, "tests")) for c in SUITES} \
        if all((ROOT / p).exists() for p, _ in SUITES.values()) else {}
    document["forecast"] = {"seconds_per_request": per_request,
                            **{f"{c}_calls": n for c, n in calls.items()},
                            **{f"{c}_minutes": round(n * per_request / 60, 1) for c, n in calls.items()},
                            "required_free_mib_after_dev": max(p["device"].get("peak_vram_mib") or 0
                                                               for p in document["passes"]) + 1024}
    write(DEV, document)
    return document


# ---- the suites (§5) ----------------------------------------------------------------------------------------------

_ITEMS = {}


def allow_items(corpus):
    """The ALLOW tests of S2 of a corpus in the order of the suite; the SHA-256 of the file must be that of §5."""
    if corpus not in _ITEMS:
        path, sha = SUITES[corpus]
        data = (ROOT / path).read_bytes()
        if digest(data) != sha:
            raise EvalError(f"{path}: SHA-256 differs from the protocol")
        _ITEMS[corpus] = [item for item in (json.loads(line) for line in data.decode("utf-8").splitlines() if line)
                          if "ALLOW" in item["layers"]]
    return _ITEMS[corpus]


def suite_pairs(corpus, kind):
    """The distinct (context, question) of the sources or of the tests, in the order of the suite."""
    seen, pairs = set(), []
    for item in allow_items(corpus):
        pair = (item["source"]["context"], item["question"]) if kind == "sources" else \
            (item["new_context"], item["question"])
        if pair not in seen:
            seen.add(pair)
            pairs.append(pair)
    return pairs


def registered():
    """The SHA-256 of the protocol when its last entry (llm_protocol or llm_protocol-N) pins the current file."""
    from scripts import review2
    entry = review2.last_entry(PROTOCOL_KEY)
    current = digest((ROOT / PROTOCOL).read_bytes())
    if entry is None or entry.get("kind") != "protocol_addendum" or \
            entry.get("files_sha256", {}).get(PROTOCOL) != current:
        raise EvalError(f"{PROTOCOL} не закреплён записью protocol_addendum {PROTOCOL_KEY} с текущим SHA-256: "
                        "оценочные корпуса не читаются (research/llm_protocol.md, порядок закрепления)")
    return current


def corpora(ea):
    if not ea:
        return MAIN
    runs = read_json(RUNS, {"invocations": []})
    spent = sum(i["seconds"] for i in runs["invocations"] if i["corpus"] in MAIN)  # a call's seconds hold its load
    if spent > EA_LIMIT_SECONDS:
        raise EvalError(f"E_A не прогоняется: два корпуса заняли {spent / 3600:.2f} ч > 1,5 ч (§5)")
    return MAIN + (E_A,)


def run_kind(kind, ea=False, make_generator=None, budget_seconds=None):
    """`sources` or `tests` of every corpus into the cache (one loaded model for all), invocations into runs.json."""
    protocol_sha = registered()
    facts = llm.record()
    cache = llm.Cache(facts)
    document = read_json(RUNS, {"schema": "llm_runs", "invocations": []})
    shared = {}

    def generator():
        if "g" not in shared:
            shared["card"] = None if make_generator else require_card(required_mib(facts))
            started = time.perf_counter()
            shared["g"] = make_generator() if make_generator else llm.Generator(facts)
            shared["load_seconds"] = round(time.perf_counter() - started, 2)
        return shared["g"]

    results = []
    for corpus in corpora(ea):
        pairs = suite_pairs(corpus, kind)
        state_before = None if make_generator else card()
        loaded_before = "g" in shared
        stats = llm.run(pairs, cache, generator, budget_seconds=budget_seconds)
        entry = {"corpus": corpus, "kind": kind, "protocol_sha256": protocol_sha, "settings_sha256": cache.settings_sha256,
                 "card_before": shared.get("card") if not loaded_before and "g" in shared else state_before,
                 "load_seconds": shared.get("load_seconds", 0) if not loaded_before and "g" in shared else 0, **stats,
                 "cache_composition_sha256": cache.composition_sha256(),
                 "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        document["invocations"].append(entry)
        write(RUNS, document)
        results.append(entry)
        if not stats["complete"]:
            break
    if "g" in shared and hasattr(shared["g"], "close"):
        shared["g"].close()
    return results


# ---- analysis (§1, §4, §6, §7) -----------------------------------------------------------------------------------

def llm_divergence(item, source, test, events):
    """§4: the type of an inconsistent pair with outside_text before the span rules of nir2/oracle.py::divergence."""
    from nir2 import oracle
    if events["consistent"]:
        if events["violation"]:
            raise EvalError("a violation with equal answers: the golds of source and test disagree")
        return None
    if events["test_correct"]:
        return "both_correct" if events["source_correct"] else "improved"
    if test["empty"]:
        return "empty"
    if not test["located"]:
        return "outside_text"
    return oracle.divergence(item, test, events)


def llm_records(corpus, cache, name):
    """Records of the ALLOW tests in the form of nir2/runner.py::record_for, the answers from the cache: `divergence`
    — the six types of NIR-2 (outside_text counted as wrong_span, which a span-less answer falls to), `divergence_llm`
    — §4 with outside_text. A missing answer stops the analysis."""
    from nir2 import oracle
    records, missing = [], 0
    for item in allow_items(corpus):
        source_entry = cache.get(item["source"]["context"], item["question"])
        test_entry = cache.get(item["new_context"], item["question"])
        if source_entry is None or test_entry is None:
            missing += 1
            continue
        source = llm.prediction(item["source"]["context"], source_entry)
        test = llm.prediction(item["new_context"], test_entry)
        events = oracle.pair_events(source["text"], item["source"]["answers"]["text"], test["text"],
                                    [a["text"] for a in item["mapped_answers"]])
        kind = llm_divergence(item, source, test, events)
        records.append({"schema": "llm_prediction", "model": name, "test_id": item["test_id"], "corpus": item["corpus"],
                        "context_cluster": item["context_cluster"], "family": item["primary"]["family"],
                        "position": item["primary"]["position"], "status": item["status"], "layers": item["layers"],
                        "source_prediction": source, "test_prediction": test, **events,
                        "divergence": "wrong_span" if kind == "outside_text" else kind, "divergence_llm": kind})
    if missing:
        raise EvalError(f"{corpus}: нет ответов в кэше для {missing} тестов — сначала sources и tests")
    return records


def encoder_runs(corpus):
    """(Corpus, {model: ALLOW records}) of the main experiment: the resampling matrix of a corpus is that of the
    encoders (the contexts of every run of summary.json, as nir2/metrics.py::summarize and measure_nir2 build it);
    for E_A — the contexts of the ALLOW tests of E_A and the records of the encoders on E kept to its test_id."""
    from nir2 import extension_reading as ext, metrics
    if corpus in MAIN:
        summary = read_json(ROOT / "outputs/nir2/eval/summary.json")
        runs = [metrics.read_run(ROOT / r["path"]) for r in summary["runs"] if r["corpus"] == corpus]
        kept = {(r["suite"], r["model"]): metrics.admitted(r["records"], r["model"], corpus)[0] for r in runs}
        matrix = metrics.Corpus({x["context_cluster"] for rs in kept.values() for x in rs})
        return matrix, {m: [x for x in rs if "ALLOW" in x["layers"]] for (s, m), rs in sorted(kept.items())
                        if s == "S2" and m in ENCODERS}
    ids = {item["test_id"] for item in allow_items(corpus)}
    _, kept, _ = ext.load()[ext.E]  # the records of corpus E with the exclusions of the extension (TyDi QA contexts)
    out = {model: [r for r in kept[("S2", model)] if r["test_id"] in ids and "ALLOW" in r["layers"]]
           for model in ENCODERS}
    return metrics.Corpus({item["context_cluster"] for item in allow_items(corpus)}), out


def model_row(matrix, records, golds):
    """The numbers of one model on one corpus: research/second_review_definitions.md (а), (б) through
    scripts/review2.py (measure_rows, layer_measure) and the quality on the sources (nir2/metrics.py::group)."""
    from nir2 import metrics
    from scripts import review2
    rows, problems = review2.measure_rows(records, golds)
    measure = review2.layer_measure(matrix, rows)
    group = metrics.group(matrix, records)[0]
    return {"measure": measure, "problems": dict(problems),
            "source_quality": {"source_em": group["source_em"], "source_f1": group["source_f1"],
                               "test_em": group["test_em"], "test_f1": group["test_f1"]}}


def table_line(name, row):
    m = row["measure"]
    return {"model": name, "tests": m["tests"],
            **{v: {k: m["variants"][v][k] for k in ("violations", "source_correct", "violation_rate")}
               for v in m["variants"]},
            "up": m["transitions"]["up"], "changed_answer_share": m["transitions"]["changed_answer_share"],
            "delta_f1": m["transitions"]["delta_f1"], **row["source_quality"]}


def llm_details(records, cache):
    """Л4 and the format of the answers: types of §4, placement, empties, refusals, steps, stops, prompt lengths."""
    violations = Counter(r["divergence_llm"] for r in records if r["violation"])
    inconsistent = Counter(r["divergence_llm"] for r in records if not r["consistent"])
    types = ("both_correct", "improved", "empty", "outside_text", "boundary_shift", "inside_moved_group", "wrong_span")
    side = {}
    for which in ("source_prediction", "test_prediction"):
        views = [r[which] for r in records]
        side[which.split("_")[0]] = {
            "answers": len(views), "verbatim": sum(v["verbatim"] for v in views),
            "located_ignoring_case": sum(v["located"] for v in views), "empty": sum(v["empty"] for v in views),
            "outside_text": sum((not v["empty"]) and not v["located"] for v in views),
            **{f"step_{f}": sum(v["flags"][f] for v in views) for f in ("newline", "quotes", "dot", "refusal")},
            **{f"stopped_{s}": sum(v["stopped"] == s for v in views) for s in ("eos", "newline", "length")},
            "max_prompt_tokens": max(v["prompt_tokens"] for v in views)}
    return {"divergence_of_violations": {k: violations[k] for k in types[2:]},
            "divergence_of_inconsistent": {k: inconsistent[k] for k in types},
            "answers": side}


def analysis(ea=False, output=ANALYSIS, cache_directory=llm.CACHE, write_predictions=True):
    """analysis.json from the cache only; the same bytes on every call with the same cache."""
    from scripts import review2
    protocol_sha = registered()
    facts = llm.record()
    cache = llm.Cache(facts, cache_directory)
    names = MAIN + ((E_A,) if ea else ())
    document = {"schema": "llm_analysis", "task": "Второе ревью, Задачи 14–15", "protocol": PROTOCOL,
                "protocol_sha256": protocol_sha, "definitions": {review2.DEFINITIONS: digest(
                    (ROOT / review2.DEFINITIONS).read_bytes())},
                "model": {k: facts[k] for k in ("name", "hf_id", "revision", "quantization", "license")},
                "model_json_sha256": digest(llm.RECORD.read_bytes()), "settings_sha256": cache.settings_sha256,
                "postprocess_version": llm.POSTPROCESS_VERSION, "corpora": {}}
    used = set()
    for corpus in names:
        records = llm_records(corpus, cache, facts["name"])
        for item in allow_items(corpus):
            used.add(cache.key(item["source"]["context"], item["question"]))
            used.add(cache.key(item["new_context"], item["question"]))
        golds = review2.gold_index([SUITES[corpus][0]])
        matrix, encoders = encoder_runs(corpus)
        llm_row = model_row(matrix, records, golds)
        rows = {name: model_row(matrix, recs, golds) for name, recs in encoders.items()}
        entry = {"suite": SUITES[corpus][0], "suite_sha256": SUITES[corpus][1], "llm": llm_row,
                 "llm_details": llm_details(records, cache),
                 "table": [table_line(facts["name"], llm_row)] + [table_line(n, r) for n, r in rows.items()],
                 "encoders_problems": {n: r["problems"] for n, r in rows.items()}}
        if corpus in MAIN:
            entry["encoders_match_measure_nir2"] = encoders_match(corpus, rows)
            if not entry["encoders_match_measure_nir2"] or not all(entry["encoders_match_measure_nir2"].values()):
                raise EvalError(f"{corpus}: числа энкодеров не совпали с measure_nir2.json (§1, Л3)")
        if write_predictions:
            path = PREDICTIONS / f"{corpus}.jsonl"
            write_atomic(path, "".join(canonical(r) + "\n" for r in records))
            entry["predictions"] = {"path": relative(path), "sha256": digest(path.read_bytes())}
        document["corpora"][corpus] = entry
    document["cache"] = {"answers_used": len(used),
                         "used_sha256": digest(canonical(sorted(digest(canonical(cache.entries[k])) for k in used)))}
    write(output, document)
    return document


def encoders_match(corpus, rows):
    """The V0–V6 counts and rates of the encoders here equal those of measure_nir2.json (Задача 2)."""
    stored = read_json(ROOT / "outputs/nir4/review2/measure_nir2.json")
    found = {}
    for pair in stored["pairs"]:
        if pair["group"] == "main" and pair["corpus"] == corpus and pair["model"] in rows:
            found[pair["model"]] = pair["layers"]["ALLOW"]["variants"] == rows[pair["model"]]["measure"]["variants"]
    return found


# ---- command line --------------------------------------------------------------------------------------------------

def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest="command", required=True)
    command = commands.add_parser("install-check", help="правило §2: пакеты requirements-llm.txt без смены закреплённых")
    command.add_argument("--install", action="store_true", help="установить, если пробная установка чиста")
    command = commands.add_parser("download", help="загрузить модель ветки и записать model.json")
    command.add_argument("--model", choices=sorted(llm.CANDIDATES), help="модель (по умолчанию — по install.json)")
    command = commands.add_parser("dev", help="§9: формат ответа и повторяемость на dev до регистрации")
    command.add_argument("--rows", type=int, default=50)
    command.add_argument("--passes", type=int, default=2)
    for kind in ("sources", "tests"):
        command = commands.add_parser(kind, help=f"§5: {kind} ALLOW-тестов S2 в кэш (после регистрации протокола)")
        command.add_argument("--ea", action="store_true", help="и E_A (по правилу 1,5 ч)")
        command.add_argument("--budget-seconds", type=float, help="остановиться после стольких секунд")
    command = commands.add_parser("analysis", help="Л1–Л4 из кэша, без модели")
    command.add_argument("--ea", action="store_true", help="и E_A")
    args = cli.parse_args(argv)
    try:
        if args.command == "install-check":
            document = install_check(args.install)
            print(json.dumps({k: document[k] for k in ("branch", "model", "installed", "problems",
                                                       "dry_run_would_install")}, ensure_ascii=False, indent=1))
        elif args.command == "download":
            document = download(args.model)
            print(json.dumps({"model": document["name"], "revision": document["revision"],
                              "files": len(document["files"]), "parameters": document["parameters"],
                              "settings_sha256": document["settings_sha256"]}, ensure_ascii=False, indent=1))
        elif args.command == "dev":
            document = dev(args.rows, args.passes)
            print(json.dumps({"repeatability": document["repeatability"], "format": document["format"],
                              "forecast": document["forecast"]}, ensure_ascii=False, indent=1))
        elif args.command in ("sources", "tests"):
            for entry in run_kind(args.command, args.ea, budget_seconds=args.budget_seconds):
                print(json.dumps({k: entry.get(k) for k in ("corpus", "kind", "pairs", "cached_before", "model_calls",
                                                            "seconds", "complete", "stopped_by")}, ensure_ascii=False))
        elif args.command == "analysis":
            document = analysis(args.ea)
            print(relative(ANALYSIS), digest(ANALYSIS.read_bytes()))
    except (EvalError, llm.LLMError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
