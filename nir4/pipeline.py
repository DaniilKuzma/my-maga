"""Pipeline of the complex (PLAN_NIR4.md, задачи 3–5; contract research/NIR4.md §4.3).

A run is the directory <output> of normalized settings (nir4/settings.py) with settings.json and one directory per
stage. Every stage writes stage.json (nir4_stage): the hashes of its inputs, of the code it calls and, once complete,
of its outputs; its progress and checkpoint. A complete stage with the same settings, inputs and code is not repeated;
a partial one continues from its checkpoint; a stage whose settings, inputs or code changed refuses to run in the
same directory (a new run goes to a new <output>).

generate — the sample of the corpus (protocol of NIR-3 §2: context hash against `sample.fraction`, then the first
  `sample.limit` questions) is written as the original lines of the corpus file; the generator of NIR-1 runs on it in
  the configuration `generator` (scripts/generate_qa.py, or scripts/generate_ext.py for the options after the freeze),
  as a separate process exactly as scripts/nir2_eval.py calls it, and continues with --resume after a stop; the whole
  ALLOW export goes through the standalone checker scripts/check_qa_export.py (0 failures).
test — the suite of NIR-2 from the generator run (nir2/suite.py); the model on the source questions of the sample and
  on the suite through the runner of NIR-2 (nir2/runner.py: prediction cache in chunks = checkpoints, --resume); the
  reader is the NIR-3 adapter or, for the equivalence with the records of NIR-2, the adapter of NIR-2 (`reader`); the
  metrics of NIR-2 per layer, family and position with bootstrap intervals over the source contexts (nir2/metrics.py,
  the same functions as the summary of NIR-2) and the divergence types; the excluded contexts of the model dropped.

Only counts are printed; the texts of the corpora stay in the records.
"""
from __future__ import annotations

from contextlib import chdir
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from nir2 import metrics, runner, suite
from nir4 import registry, settings as settings_module
from scripts.audit_sberquad import canonical, digest, write_atomic

ROOT = registry.ROOT
PYTHON = sys.executable
PARSE_CACHE = ROOT / ".cache/parses"
IMPLEMENTED = ("generate", "test")
CHUNK = runner.CHUNK  # pairs per cache chunk of the runner: its checkpoints
NIR4_CODE = ("nir4/__init__.py", "nir4/pipeline.py", "nir4/registry.py", "nir4/settings.py")
GENERATE_CODE = ("nir1/*.py", "nir1/ext/*.py", "scripts/generate_qa.py", "scripts/generate_ext.py",
                 "scripts/audit_sberquad.py", "scripts/check_qa_export.py", *NIR4_CODE)
TEST_CODE = ("nir2/suite.py", "nir2/runner.py", "nir2/models.py", "nir2/oracle.py", "nir2/metrics.py",
             "nir1/resources.py", "nir3/adapter.py", "nir3/signal.py", "scripts/check_qa_export.py",
             "scripts/qa_pilot.py", "scripts/main_experiment.py", "scripts/audit_sberquad.py", *NIR4_CODE)
# run.summary.json stays next to them but is not hashed: it counts the parse-cache hits of the last invocation
GENERATOR_OUTPUTS = ("input.jsonl", "run.jsonl", "run.allowed.jsonl", "run.manifest.json", "checker.json")
GENERATOR_DEFAULTS = {"casing": "strict", "parser_check": "none"}  # flags given only when they differ (as in NIR-2)


class PipelineError(RuntimeError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def code_hashes(patterns):
    paths = sorted({p.relative_to(ROOT).as_posix() for pattern in patterns for p in ROOT.glob(pattern)})
    return {path: digest((ROOT / path).read_bytes()) for path in paths}


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=1) + "\n"


def free_gb(path):
    probe = Path(path)
    while not probe.exists():
        probe = probe.parent
    return shutil.disk_usage(probe).free / 2 ** 30


class Run:
    """One run: normalized settings, its directory under `root` (the project unless tests give another one)."""

    def __init__(self, normalized, root=None):
        self.settings = normalized
        self.root = Path(root) if root else ROOT
        self.dir = self.root / normalized["output"]
        self.sha256 = settings_module.settings_sha256(normalized)
        self.cache = self.root / normalized["prediction_cache"]

    def relative(self, path):
        return Path(path).relative_to(self.root).as_posix()

    def open(self):
        """settings.json of the run; a directory holding other settings is refused."""
        path = self.dir / "settings.json"
        if path.exists():
            stored = json.loads(path.read_text(encoding="utf8"))
            if settings_module.settings_sha256(stored) != self.sha256:
                changed = sorted(k for k in set(stored) | set(self.settings)
                                 if k not in ("name", "output") and stored.get(k) != self.settings.get(k))
                raise PipelineError(f"каталог {self.relative(self.dir)} занят прогоном с другими настройками "
                                    f"(различаются: {', '.join(changed)}); укажите другой `output` или `name`")
        else:
            if self.dir.exists() and any(self.dir.iterdir()):
                raise PipelineError(f"каталог {self.relative(self.dir)} не пуст и не является прогоном")
            write_atomic(path, dump(self.settings))
        return self

    def stage(self, name):
        return Stage(self, name)


class Stage:
    def __init__(self, run, name):
        self.run, self.name = run, name
        self.dir = run.dir / name
        self.path = self.dir / "stage.json"
        self.manifest = json.loads(self.path.read_text(encoding="utf8")) if self.path.exists() else None
        self.started = None

    @property
    def complete(self):
        return bool(self.manifest) and self.manifest["status"] == "complete"

    def write(self):
        write_atomic(self.path, dump(self.manifest))

    def begin(self, inputs, code, total=None):
        """True if the stage is complete with these settings, inputs and code; else it is (re)started as partial."""
        if self.manifest:
            changed = [field for field, value in (("settings_sha256", self.run.sha256), ("inputs", inputs),
                                                  ("code", code)) if self.manifest[field] != value]
            if changed:
                detail = []
                for field in ("inputs", "code"):
                    if field in changed:
                        old, new = self.manifest[field], {"inputs": inputs, "code": code}[field]
                        detail += sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
                raise PipelineError(f"этап {self.name}: изменились {', '.join(changed)}"
                                    f"{' (' + ', '.join(detail) + ')' if detail else ''}; запустите прогон в новый "
                                    "каталог")
            if self.complete:
                return True
        else:
            if self.dir.exists() and any(self.dir.iterdir()):
                raise PipelineError(f"этап {self.name}: каталог {self.run.relative(self.dir)} не пуст, а stage.json нет")
            self.manifest = {"schema": "nir4_stage", "stage": self.name, "run": self.run.settings["name"],
                             "status": "partial", "settings_sha256": self.run.sha256, "inputs": inputs, "code": code,
                             "outputs": {}, "progress": {"done": 0, "total": total}, "checkpoint": None, "counts": {},
                             "device": None, "started_utc": now(), "finished_utc": None, "seconds": 0.0}
        free = free_gb(self.dir)
        if free < self.run.settings["min_free_disk_gb"]:
            raise PipelineError(f"этап {self.name}: свободно {free:.1f} ГБ, нужно не меньше "
                                f"{self.run.settings['min_free_disk_gb']} ГБ")
        self.started = time.perf_counter()
        self.write()
        return False

    def elapsed(self):
        seconds = self.manifest["seconds"] + (time.perf_counter() - self.started)
        self.started = time.perf_counter()
        return round(seconds, 2)

    def progress(self, done, total, checkpoint=None):
        self.manifest.update({"progress": {"done": done, "total": total}, "seconds": self.elapsed()})
        if checkpoint is not None:
            self.manifest["checkpoint"] = checkpoint
        self.write()

    def finish(self, outputs, counts, device=None):
        hashes = {self.run.relative(p): digest(Path(p).read_bytes()) for p in sorted(outputs)}
        self.manifest.update({"status": "complete", "outputs": hashes, "counts": counts, "device": device,
                              "finished_utc": now(), "seconds": self.elapsed()})
        self.write()
        return self.manifest


# ---- sample ------------------------------------------------------------------------------------------------

def in_sample(context, sample):
    if sample["fraction"] >= 1:
        return True
    return int(digest(sample["seed"] + "\n" + context)[:16], 16) / 2 ** 64 < sample["fraction"]


def sample_lines(corpus, sample):
    """The original lines (bytes, with their line ends) of the questions in the sample, in file order."""
    lines = [line for line in registry.corpus_path(corpus).read_bytes().splitlines(keepends=True) if line.strip()]
    chosen = [line for line in lines if in_sample(json.loads(line)["context"], sample)]
    if sample["limit"] is not None:
        chosen = chosen[:sample["limit"]]
    if not chosen:
        raise PipelineError("в выборке нет ни одного вопроса: увеличьте sample.fraction")
    if not chosen[-1].endswith(b"\n"):
        chosen[-1] += b"\n"
    return chosen


# ---- generate ----------------------------------------------------------------------------------------------

def generator_command(options, input_path, output_path, resume, max_records=None):
    after_freeze = options["locality"] != "none" or options["attachment_guards"] != "none"
    script = "scripts/generate_ext.py" if after_freeze else "scripts/generate_qa.py"
    command = [str(ROOT / script), input_path, "--output", output_path, "--candidates", options["candidates"],
               "--positions", options["positions"], "--families", ",".join(options["families"])]
    for key, default in GENERATOR_DEFAULTS.items():
        if options[key] != default:
            command += [f"--{key.replace('_', '-')}", options[key]]
    if after_freeze:
        command += ["--locality", options["locality"], "--attachment-guards", options["attachment_guards"]]
    command += ["--parse-cache", str(PARSE_CACHE), *(["--resume"] if resume else [])]
    if max_records is not None:  # a soft stop after so many new records (tests of the continuation)
        command += ["--max-records", str(max_records)]
    return command


def call(command, cwd):
    """A command-line step as a separate process (no shell); only the tail of stderr is reported on failure."""
    done = subprocess.run([PYTHON, *command], capture_output=True, text=True, encoding="utf-8", cwd=cwd,
                          env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if done.returncode:
        raise PipelineError(f"{Path(command[0]).name} завершился с кодом {done.returncode}:\n{done.stderr[-2000:]}")
    return done.stdout


def generator_complete(stage):
    summary = stage.dir / "run.summary.json"
    return summary.exists() and json.loads(summary.read_text(encoding="utf8"))["complete"]


def generate(run, max_records=None):
    s = run.settings
    stage = run.stage("generate")
    inputs = {registry.CORPORA[s["corpus"]]["file"]: registry.check_corpus(s["corpus"])}
    if stage.begin(inputs, code_hashes(GENERATE_CODE)):
        return stage.manifest
    input_path = stage.dir / "input.jsonl"
    if not input_path.exists():
        lines = sample_lines(s["corpus"], s["sample"])
        input_path.parent.mkdir(parents=True, exist_ok=True)
        pending = input_path.with_suffix(".jsonl.tmp")
        pending.write_bytes(b"".join(lines))
        pending.replace(input_path)
    questions = sum(1 for line in input_path.read_bytes().splitlines() if line.strip())
    stage.progress(0, questions, {"generator": "started"})
    resume = (stage.dir / "run.manifest.json").exists()
    call(generator_command(s["generator"], "input.jsonl", "run.jsonl", resume, max_records), cwd=stage.dir)
    if not generator_complete(stage):
        raise PipelineError("генератор остановился до конца входа; повторите запуск, он продолжит с контрольной точки")
    checked = json.loads(call([str(ROOT / "scripts/check_qa_export.py"), "run.allowed.jsonl"], cwd=stage.dir))
    write_atomic(stage.dir / "checker.json", dump(checked))
    summary = json.loads((stage.dir / "run.summary.json").read_text(encoding="utf8"))
    counts = {"questions": questions, "generator_records": summary["processed_records"],
              "sources_with_allow": summary["sources_with_allow"], "candidate_states": summary["candidate_states"],
              "allowed_exported": checked["records"], "checker_failures": 0}
    stage.progress(questions, questions, {"generator": "complete"})
    return stage.finish([stage.dir / f for f in GENERATOR_OUTPUTS], counts)


# ---- test --------------------------------------------------------------------------------------------------

class Heartbeat:
    """Passed to nir2/runner.py as its budget: asked before every cache chunk, it records the progress of the stage
    (pairs cached so far) and never stops the run."""

    def __init__(self, stage, part, cached, total, offset=0, overall=None):
        self.stage, self.part, self.done, self.total = stage, part, cached, total
        self.offset, self.overall = offset, overall

    def exceeded(self):
        self.stage.progress(self.offset + min(self.done, self.total), self.overall,
                            {"part": self.part, "pairs_cached": min(self.done, self.total), "pairs": self.total})
        self.done += CHUNK
        return None


def device_info(model, device):
    if not registry.needs_gpu(model):
        return {"device": device, "model": model}
    from nir2 import models
    return models.device_info(device)


def pairs_of(input_path, kind):
    """The distinct (context, question) pairs the runner asks for this input."""
    return {pair for _, pairs in runner.read_input(input_path, kind) for pair in pairs}


def model_run(run, stage, kind, input_path, output, reader_factory, offset, overall):
    s = run.settings
    identity = registry.runner_identity(s["model"], s["reader"])
    manifest_path = output / "run.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf8"))["status"] == "complete":
        return json.loads(manifest_path.read_text(encoding="utf8"))
    pairs = pairs_of(input_path, kind)
    cache = runner.Cache(run.cache, identity)
    cached = sum(cache.key(c, q) in cache.entries for c, q in pairs)
    with chdir(run.root):  # run.json keeps the input path: relative, not machine-dependent
        manifest = runner.run(run.relative(input_path), kind, run.relative(output), identity, reader_factory,
                              s["corpus"], resume=manifest_path.exists(), cache_dir=run.cache, chunk=CHUNK,
                              budget=Heartbeat(stage, kind, cached, len(pairs), offset, overall),
                              device_info=device_info(s["model"], s["device"]))
    if manifest["status"] != "complete":
        raise PipelineError(f"прогон модели ({kind}) остановлен; повторите запуск, он продолжит с кэша")
    return manifest


def records_of(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines() if line.strip()]


def layer_group(corpus, members):
    """The group of one model in one layer as in nir2.metrics.summarize: the measures, by family, by position and the
    differences between families, on the resampling of the corpus."""
    result, draws = metrics.group(corpus, members)
    for field in ("family", "position"):
        parts = {v: metrics.group(corpus, [x for x in members if x[field] == v])
                 for v in sorted({x[field] for x in members})}
        result[f"by_{field}"] = {v: p[0] for v, p in parts.items()}
        if field == "family":
            result["family_differences"] = metrics.differences({v: p[0] for v, p in parts.items()},
                                                               {v: p[1] for v, p in parts.items()})
    return result, draws


def source_measures(records, seed, count):
    """Share of correct sources and the mean EM and F1 on the source questions, intervals over their contexts."""
    import numpy as np
    if not records:
        return None
    corpus = metrics.Corpus({r["context_cluster"] for r in records}, seed, count)
    tests = corpus.vector(records, "tests")
    result = {"questions": len(records), "contexts": len(corpus.contexts)}
    for name, field in (("correct_share", "source_correct"), ("em", "source_em"), ("f1", "source_f1")):
        values = corpus.vector(records, field)
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = (corpus.weights @ values) / (corpus.weights @ tests)
        result[name] = {"value": round(float(values.sum() / tests.sum()), metrics.DIGITS),
                        "ci95": metrics.interval(draws)}
        if len(records) < metrics.LOW_DATA:
            result[name]["low_data"] = True
    return result


def test_metrics(s, suite_records, source_records):
    excluded = registry.excluded_contexts(s["model"], s["corpus"])
    kept = [r for r in suite_records if r["context_cluster"] not in excluded]
    sources = [r for r in source_records if r["context_cluster"] not in excluded]
    seed, count = s["bootstrap"]["seed"], s["bootstrap"]["resamples"]
    document = {"schema": "nir4_test_metrics", "definitions": "research/NIR2.md §6.2-6.7", "model": s["model"],
                "corpus": s["corpus"], "reader": s["reader"],
                "bootstrap": {"unit": "source context", "resamples": count, "seed": seed,
                              "interval": "percentile 95%", "low_data_below_source_correct": metrics.LOW_DATA},
                "excluded_contexts": len(excluded), "records_dropped_by_exclusion": len(suite_records) - len(kept),
                "sources": source_measures(sources, seed, count), "layers": {}, "layer_differences": {}}
    if kept:
        corpus = metrics.Corpus({r["context_cluster"] for r in kept}, seed, count)
        document["contexts"] = len(corpus.contexts)
        draws = {}
        for layer in suite.LAYERS:
            members = [r for r in kept if layer in r["layers"]]
            if members:
                document["layers"][layer], draws[layer] = layer_group(corpus, members)
        if "ALLOW" in draws:
            document["layer_differences"] = {
                f"{layer} - ALLOW": {n: metrics.difference(document["layers"]["ALLOW"], document["layers"][layer],
                                                           draws["ALLOW"], draws[layer], n)
                                     for n in ("violation_rate", "consistency_rate")}
                for layer in ("DEFER", "B") if layer in draws}
    return document


def test(run):
    s = run.settings
    generated = run.stage("generate")
    if not generated.complete:
        raise PipelineError("этап test требует завершённого этапа generate")
    stage = run.stage("test")
    inputs = dict(generated.manifest["outputs"])
    model_record = registry.record_path(s["model"])
    if model_record is not None:
        inputs[model_record.relative_to(ROOT).as_posix()] = digest(model_record.read_bytes())
    if stage.begin(inputs, code_hashes(TEST_CODE)):
        return stage.manifest
    if not (stage.dir / "suite.json").exists():
        with chdir(run.root):  # the suite keeps the path of the generator log: relative, not machine-dependent
            tests, summary = suite.build(run.relative(generated.dir / "run.jsonl"), s["corpus"], require_config=False)
        suite.write(tests, summary, stage.dir)
    built = json.loads((stage.dir / "suite.json").read_text(encoding="utf8"))
    rows = registry.rows_of(s["corpus"]) if not registry.needs_gpu(s["model"]) else ()
    factory = lambda: registry.make_reader(s["model"], s["reader"], s["device"], rows)  # noqa: E731
    source_input = generated.dir / "input.jsonl"
    source_pairs = len(pairs_of(source_input, "sources"))
    suite_pairs = len(pairs_of(stage.dir / "suite.jsonl", "suite")) if built["tests"] else 0
    overall = source_pairs + suite_pairs
    sources = model_run(run, stage, "sources", source_input, stage.dir / "sources", factory, 0, overall)
    outputs = [stage.dir / "suite.jsonl", stage.dir / "suite.json", stage.dir / "sources/predictions.jsonl"]
    suite_records = []
    if built["tests"]:
        model_run(run, stage, "suite", stage.dir / "suite.jsonl", stage.dir / "run", factory, source_pairs, overall)
        suite_records = records_of(stage.dir / "run/predictions.jsonl")
        outputs.append(stage.dir / "run/predictions.jsonl")
    document = test_metrics(s, suite_records, records_of(stage.dir / "sources/predictions.jsonl"))
    write_atomic(stage.dir / "metrics.json", dump(document))
    outputs.append(stage.dir / "metrics.json")
    layers = document["layers"]
    counts = {"tests": built["tests"], "build_errors": len(built["build_errors"]),
              "layers": {k: v["tests"] for k, v in built["layers"].items()},
              "source_questions": sources["items"], "source_pairs": source_pairs, "suite_pairs": suite_pairs,
              "violations": {k: v["violations"] for k, v in layers.items()},
              "source_correct": {k: v["source_correct"] for k, v in layers.items()}}
    stage.progress(overall, overall, {"part": "metrics"})
    return stage.finish(outputs, counts, device_info(s["model"], s["device"]))


STAGES = {"generate": generate, "test": test}


def run_stages(normalized, until="test", root=None):
    """The stages in their order up to `until` (included); returns the manifests of the stages."""
    if until not in IMPLEMENTED:
        raise PipelineError(f"этап {until!r} ещё не реализован; есть: {', '.join(IMPLEMENTED)}")
    run = Run(normalized, root).open()
    done = {}
    for name in IMPLEMENTED[:IMPLEMENTED.index(until) + 1]:
        done[name] = STAGES[name](run)
    return done
