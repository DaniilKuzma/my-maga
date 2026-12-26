"""Files a test needs that are not in git (REVIEW.md, finding 13; PLAN_REVIEW_FIXES.md, Задача 17; decision of the user
08.10.2026).

A clone of the repository has neither .cache/ (the weights of the models, the pinned SberQuAD download, the UDPipe model,
the parses) nor the files of outputs/ that .gitignore leaves out (the heavy records of runs: reproducible by their
scripts, their hashes are recorded in the manifests). One rule for every test: it is skipped only because such a file
is missing, and the reason names the file and the command that brings it; a missing file of this kind never ends a test
in FileNotFoundError. A file in git is never a reason to skip (tests/test_needs.py checks that every path named here is
ignored by git and every command names a script of the project).

Not a test module (tests/test*.py): the tests import it as `from tests import needs`.
"""
from __future__ import annotations

import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/archive"  # the plans, prompts and reviews moved there unchanged on 26.12.2026


def located(path):
    """A document named by its old place in the root: there, or in docs/archive (the snapshots and manifests keep the old names)."""
    return ROOT / path if (ROOT / path).exists() or not (ARCHIVE / path).is_file() else ARCHIVE / path


REVISION = "deb870ee29b280657470f2c3851e9b23899fdbc3"  # = scripts/audit_sberquad.py::REVISION (tests/test_needs.py)
UDPIPE = ".cache/udpipe/russian-syntagrus-ud-2.5-191206.udpipe"  # = nir1/second_parser.py::DEFAULT_MODEL
UDPIPE_URL = ("https://raw.githubusercontent.com/jwijffels/udpipe.models.ud.2.5/"  # = nir1/second_parser.py::MODEL_URL
              "17d6bbfb7f138f9ba2cf04692f15d892becf0246/inst/udpipe-ud-2.5-191206/russian-syntagrus-ud-2.5-191206.udpipe")
SBERQUAD = f".cache/sberquad-audit/train-{REVISION}.parquet"
SBERQUAD_SHA256 = f".cache/sberquad-audit/train-{REVISION}.sha256"
# FactRuEval-2016 at the commit of the NER pilot (= scripts/nir2_ner.py::CORPUS, REPOSITORY, COMMIT; tests/test_needs.py)
NER_CORPUS = ".cache/ner/factRuEval-2016"
NER_REPOSITORY = "https://github.com/dialogue-evaluation/factRuEval-2016"
NER_COMMIT = "dfe96237fce79fde13b2021d1938587e4ea3042e"

# what brings a file (a path, or a prefix of the paths): the longest matching prefix counts
COMMANDS = {
    UDPIPE: f"curl -L -o {UDPIPE} {UDPIPE_URL} (README.md; the hash is checked when it is opened)",
    ".cache/sberquad-audit/": "python scripts/audit_sberquad.py --output .cache/audit_pilot.jsonl --report "
                              ".cache/audit.md (downloads the pinned parquet and its .sha256)",
    ".cache/sberquad-audit/validation-": "python scripts/nir2_data.py verify (the rebuild downloads the pinned sources "
                                         "once and checks their hashes)",
    ".cache/sberquad-audit/test-": "python scripts/nir2_data.py verify (the rebuild downloads the pinned sources once "
                                   "and checks their hashes)",
    ".cache/xquad/": "python scripts/nir2_data.py verify (the rebuild downloads the pinned sources once and checks their "
                     "hashes)",
    ".cache/parses/": "python scripts/nir3_spaces.py dev (parses of the dev part into the parse cache)",
    ".cache/qa_model/salti__": "python scripts/qa_pilot.py model (the model of the QA pilot, README.md)",
    ".cache/qa_model/": "python scripts/nir2_train.py train (GPU; the trained control model)",
    ".cache/nir4_models/custom/": "python scripts/nir4.py model nir4/data/custom_demo_settings.json (a model of the "
                                  "user: copied from .cache or downloaded at its commit; second review, Задача 17)",
    ".cache/nir4_models/": "python scripts/nir4_protocol.py model --download (the new model of semester 4)",
    ".cache/nir2_models/": "python scripts/nir2_models.py download",
    "outputs/main_experiment/": "python scripts/main_experiment.py run sberquad --task З18 and run xquad --task З19 "
                                "(the runs of the main experiment; their hashes are in the addenda of "
                                "research/main_experiment_manifest.json)",
    "outputs/locality/fresh/": "python scripts/locality_experiment.py fresh",
    "outputs/confirmation/": "python scripts/confirm_parsers.py run",
    "outputs/parser_evaluation/": "python scripts/evaluate_parsers.py",
    "outputs/quality/": "python scripts/generate_qa.py outputs/quality/input.jsonl --output outputs/quality/run.jsonl "
                        "(its identity — outputs/quality/run.manifest.json)",
    "outputs/nir2/extension/suites/": "python scripts/nir2_extension.py suites",
    "outputs/nir4/detectors/dev/": "python scripts/nir4_detectors.py dev",
    "outputs/nir4/detectors/eval/": "python scripts/nir4_detectors.py eval-frame",
    "outputs/nir2/eval/suites/": "python scripts/nir2_eval.py suites (the suites S2 and S3 of the eval corpora; their "
                                 "hashes are in outputs/nir2/eval/suites/counts.json)",
    "outputs/nir4/review2/llm/cache/": "python scripts/llm_eval.py sources --ea and python scripts/llm_eval.py tests "
                                       "--ea (GPU; the answer cache of the LLM, research/llm_protocol.md)",
    "outputs/nir4/review2/eda/": "python scripts/review2.py eda-baseline --build --run (GPU; the EDA swap suites, runs "
                                 "and their prediction cache, research/eda_baseline_protocol.md)",
    "outputs/nir3/cache/":"python scripts/nir3_regression.py runs and the runs of scripts/nir3_eval.py (GPU; the "
                           "prediction cache of NIR-3)",
    # NER — the second task (PLAN_NER.md, Задача 1)
    ".cache/ner/": f"git clone {NER_REPOSITORY} {NER_CORPUS} and git -C {NER_CORPUS} checkout {NER_COMMIT} "
                      "(FactRuEval-2016, MIT; python scripts/ner_eval.py data checks the commit, research/NER.md §2)",
    ".cache/ner_models/": "python scripts/ner_eval.py models --download (the NER models of research/NER.md §3 at "
                          "their pinned versions, SHA-256 of the files in outputs/ner/models/)",
    "outputs/ner/cache/": "python scripts/ner_eval.py runs (the prediction cache of the NER models)",
    "outputs/ner/dev/suites/": "python scripts/ner_eval.py suites --part dev (the single-step tests of dev; hash in "
                               "outputs/ner/dev/suites/suite.json)",
    "outputs/ner/dev/runs/": "python scripts/ner_eval.py runs --part dev (the records of the runs on dev; hashes in "
                             "run.json; GPU)",
    "outputs/ner/eval/suites/": "python scripts/ner_eval.py suites --part eval (the single-step tests of eval; hash in "
                                "outputs/ner/eval/suites/suite.json)",
    "outputs/ner/eval/runs/": "python scripts/ner_eval.py runs --part eval (the records of the runs on eval; hashes in "
                              "run.json; GPU)",
    "outputs/ner/dev/chains/": "python scripts/ner_eval.py chains --part dev (the records of the chains on dev; hashes "
                               "in outputs/ner/dev/chains/counts.json)",
    "outputs/ner/eval/chains/": "python scripts/ner_eval.py chains --part eval (the records of the chains on eval; "
                                "hashes in outputs/ner/eval/chains/counts.json)",
}


def command_of(path):
    """The command of the longest prefix of COMMANDS the path starts with."""
    found = [prefix for prefix in COMMANDS if path.startswith(prefix)]
    if not found:
        raise KeyError(f"{path}: no command brings it (tests/needs.py, COMMANDS)")
    return COMMANDS[max(found, key=len)]


def missing(*paths):
    """The paths (relative to the project) that do not exist."""
    return [p for p in paths if not (ROOT / p).exists()]


def reason(*paths):
    """«missing (not in git): <files> — <command>», the missing paths grouped by their command."""
    groups = {}
    for path in missing(*paths):
        groups.setdefault(command_of(path), []).append(path)
    return "; ".join(f"missing (not in git): {', '.join(found)} — {command}" for command, found in groups.items())


def need(*paths):
    """A decorator of a test or a class: skipped while any of the paths is missing."""
    for path in paths:
        command_of(path)  # every path has its command
    return unittest.skipIf(bool(missing(*paths)), reason(*paths))


def require(*paths):
    """In a test, setUp or setUpClass: skip it while any of the paths is missing."""
    for path in paths:
        command_of(path)
    if missing(*paths):
        raise unittest.SkipTest(reason(*paths))


def weights(name):
    """The files of the weights of a model of the registry of NIR-2 (nir2/models.py), relative to the project."""
    from nir2 import models
    recorded = json.loads(models.record_path(name).read_text(encoding="utf8"))["files"]
    return [(models.model_dir(name) / f).relative_to(ROOT).as_posix() for f in recorded]


def new_weights(name):
    """The files of the weights of a new model of semester 4 (nir4/registry.py::NEW), relative to the project."""
    from nir4 import registry
    return [(registry.new_dir(name) / f).relative_to(ROOT).as_posix() for f in registry.record(name)["files"]]


# A GPU with CUDA is not a file, but a test that needs it is skipped by the same rule: with the reason and what brings
# it (second review, Задача 21; decision of the user 13.10.2026).
CUDA_REASON = ("нет GPU с CUDA — нужны NVIDIA GPU с драйвером CUDA 13 и torch 2.14.0+cu130 из requirements-qa.txt "
               "(python -m pip install -c requirements-lock.txt -r requirements-qa.txt)")


def cuda_available():
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        return False
    import torch
    return torch.cuda.is_available()


def require_cuda():
    """In a test, setUp or setUpClass: skip it without a GPU with CUDA (CUDA_REASON)."""
    if not cuda_available():
        raise unittest.SkipTest(CUDA_REASON)


def cuda(test):
    """A decorator of a test: skipped without a GPU with CUDA; torch is imported only when the test runs."""
    import functools

    @functools.wraps(test)
    def run(*args, **kwargs):
        require_cuda()
        return test(*args, **kwargs)
    return run


def main_experiment_runs():
    """The run files of the main experiment registered in its manifest (addenda of kind "run")."""
    document = json.loads((ROOT / "research/main_experiment_manifest.json").read_text(encoding="utf8"))
    return [a["path"] for a in document["addenda"] if a.get("kind") == "run"]


udpipe = need(UDPIPE)  # P-strict, the second parser, and environment() of the verifications hash it
sberquad = need(SBERQUAD, SBERQUAD_SHA256)
main_runs = need(*main_experiment_runs())
QUALITY_RUN = "outputs/quality/run.jsonl"
EXTENSION_SUITE = "outputs/nir2/extension/suites/sberquad_train_free/S2/suite.jsonl"
EXTENSION_SOURCES_A = "outputs/nir2/extension/suites/sberquad_train_free_a/sources.jsonl"
