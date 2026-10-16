"""The check of the environment of the complex (PLAN_NIR4_FINISH.md, Задача 5; THIRD_REVIEW.md, finding 2).

  python scripts/nir4.py doctor [--download-udpipe]

What a person with a fresh clone needs before the demonstration (the command line and the web interface), checked
without changing anything in the project:
- Python: 3.12 for the complex; the five verify and the eight checks are intact on 3.12.1 only (the frozen check of the
  environment of the main experiment);
- line endings: the files of the index with LF that the working tree holds with CRLF (git ls-files --eol; without git
  — the SHA-256 of the demonstration corpus with CRLF replaced by LF against its pin). Git for Windows clones with
  core.autocrlf=true by default, and every pinned hash of the project then differs;
- the model of UDPipe (the profile P-strict of the demonstration and the guards parse with it): present, its SHA-256;
- the packages: of the demonstration (requirements-demo.txt: the lock, the web layer, Jinja2), of the GPU runs (torch
  with CUDA, transformers — requirements-qa.txt);
- the free disk space against min_free_disk_gb of the settings (20 GB by default, checked before every stage);
- the card and its free video memory (the demonstration needs none);
- the NER models (PLAN_NER.md, Задача 15): Natasha — its package (requirements-lock.txt) and its packaged weights against
  the record; a transformer — torch and transformers (requirements-qa.txt: the NER experiment needed no new package, so
  requirements-ner.txt was not made, research/NER.md §3.2) and its weights in .cache/ner_models/ against the record. A
  note, not a problem: the demonstrations do not need the transformers.
For every problem — a ready command for PowerShell and for POSIX. The exit code is 0 when the demonstration (the
command line and the web interface) will run: problems of the GPU part are notes. --download-udpipe downloads the model
by nir1/second_parser.py::MODEL_URL with the standard library (no curl), creates its directory, checks the SHA-256 and
only then puts the file in place.
"""
from __future__ import annotations

from functools import lru_cache
from importlib import metadata
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PYTHON = (3, 12)
VERIFY_PYTHON = "3.12.1"
DEMO_REQUIREMENTS = "requirements-demo.txt"
GPU_REQUIREMENTS = "requirements-qa.txt"
GPU_PACKAGES = ("torch", "transformers")
CLONE = "git clone -c core.autocrlf=false https://github.com/DaniilKuzma/my-maga.git"
OK, PROBLEM, NOTE = "ok", "problem", "note"


def python_command(windows):
    return r".venv\Scripts\python.exe" if windows else ".venv/bin/python"


def commands(posix, powershell=None):
    """{"powershell", "posix"} of a fix; the PowerShell form defaults to the POSIX one with the interpreter of .venv."""
    return {"powershell": powershell if powershell is not None else posix.replace(".venv/bin/python",
                                                                                   python_command(True)),
            "posix": posix}


def result(name, status, message, fix=None, blocks_demo=None):
    return {"name": name, "status": status, "message": message, "commands": fix,
            "blocks_demo": status == PROBLEM if blocks_demo is None else blocks_demo}


# ---- Python ---------------------------------------------------------------------------------------------------

def check_python(version=None):
    version = version or sys.version_info[:3]
    text = ".".join(map(str, version))
    if tuple(version[:2]) != PYTHON:
        return result("python", PROBLEM, f"Python {text}: комплекс закреплён на Python 3.12 (пакеты "
                      "requirements-lock.txt); установите Python 3.12 и создайте .venv заново",
                      commands("py -3.12 -m venv .venv", "python3.12 -m venv .venv"))
    if text != VERIFY_PYTHON:
        return result("python", NOTE, f"Python {text}: демонстрация и тесты работают; пять verify и восемь проверок "
                      f"дают intact только на Python {VERIFY_PYTHON} (замороженная проверка окружения главного "
                      "эксперимента)")
    return result("python", OK, f"Python {text}")


# ---- line endings ---------------------------------------------------------------------------------------------

def crlf_files(root=ROOT, run=subprocess.run):
    """The files of the index with LF that the working tree holds with CRLF (git ls-files --eol), or None without
    git or outside a repository."""
    try:
        done = run(["git", "-C", str(root), "ls-files", "--eol"], capture_output=True, text=True, encoding="utf-8",
                   errors="replace", timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    found = []
    for line in done.stdout.splitlines():
        fields = line.split(None, 3)
        if len(fields) == 4 and fields[0] == "i/lf" and fields[1] == "w/crlf":
            found.append(fields[3].strip())
    return found


def corpus_with_crlf(root=ROOT):
    """True when the demonstration corpus differs from its pin and equals it with CRLF replaced by LF (no git)."""
    from nir4 import registry
    path = Path(root) / registry.CORPORA["demo"]["file"]
    if not path.is_file():
        return False
    from scripts.audit_sberquad import digest
    data, pinned = path.read_bytes(), registry.CORPORA["demo"]["sha256"]
    return digest(data) != pinned and digest(data.replace(b"\r\n", b"\n")) == pinned


LINE_ENDINGS_FIX = commands(
    f"{CLONE}   # или в этом клоне: git config core.autocrlf false && git rm -r --cached -q . && git reset --hard",
    f"{CLONE}   # или в этом клоне: git config core.autocrlf false; git rm -r --cached -q .; git reset --hard")


def check_line_endings(root=ROOT, run=subprocess.run):
    found = crlf_files(root, run)
    if found is None:
        if corpus_with_crlf(root):
            return result("line_endings", PROBLEM, "демонстрационный корпус с концами строк CRLF: копия сделана с "
                          "заменой LF на CRLF, закреплённые хеши не совпадут", LINE_ENDINGS_FIX)
        return result("line_endings", NOTE, "git недоступен: концы строк проверены по демонстрационному корпусу — LF")
    if found:
        return result("line_endings", PROBLEM, f"{len(found)} файлов хранятся в git с LF, а в рабочем дереве — с CRLF "
                      f"(например, {found[0]}): клон сделан с core.autocrlf=true, и все закреплённые хеши расходятся. "
                      "Клонируйте заново без замены концов строк (в этом клоне незакоммиченные правки пропадут)",
                      LINE_ENDINGS_FIX)
    return result("line_endings", OK, "концы строк как в git")


# ---- UDPipe ---------------------------------------------------------------------------------------------------

def udpipe_fix():
    return commands(".venv/bin/python scripts/nir4.py doctor --download-udpipe")


def check_udpipe(path=None):
    from nir1 import second_parser
    from scripts.audit_sberquad import digest
    path = Path(path or second_parser.DEFAULT_MODEL)
    shown = relative(path)
    if not path.is_file():
        return result("udpipe", PROBLEM, f"нет модели UDPipe {shown} (45,9 МБ, CC BY-NC-SA): она нужна профилю "
                      "P-strict демонстрации и стражам", udpipe_fix())
    if digest(path.read_bytes()) != second_parser.MODEL_SHA256:
        return result("udpipe", PROBLEM, f"модель UDPipe {shown} отличается от закреплённой (SHA-256): скачайте "
                      "заново", udpipe_fix())
    return result("udpipe", OK, f"модель UDPipe {shown}, SHA-256 совпадает")


def download_udpipe(target=None, url=None, sha256=None, opener=urllib.request.urlopen):
    """Download the model of UDPipe into `target` (nir1/second_parser.py by default): a temporary file in its directory,
    the SHA-256 checked, then the rename; a present file with the pinned hash is kept. Returns the path."""
    from nir1 import second_parser
    from scripts.audit_sberquad import digest
    target = Path(target or second_parser.DEFAULT_MODEL)
    url, sha256 = url or second_parser.MODEL_URL, sha256 or second_parser.MODEL_SHA256
    if target.is_file() and digest(target.read_bytes()) == sha256:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with opener(url, timeout=600) as response:
        data = response.read()
    if digest(data) != sha256:
        raise ValueError(f"скачанный файл {url} не совпадает с закреплённым SHA-256 {sha256[:12]}…")
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False, suffix=".part") as stream:
        stream.write(data)
    Path(stream.name).replace(target)
    return target


# ---- packages -------------------------------------------------------------------------------------------------

def pins(file, root=ROOT, seen=None):
    """{package: version} of a requirements file, following its -r lines."""
    seen = set() if seen is None else seen
    path = Path(root) / file
    if path in seen or not path.is_file():
        return {}
    seen.add(path)
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line.startswith("-r "):
            found.update(pins(line[3:].strip(), root, seen))
        elif "==" in line and not line.startswith("-"):
            name, version = (part.strip() for part in line.split("==", 1))
            found[name] = version
    return found


def installed(name, version_of=metadata.version):
    try:
        return version_of(name)
    except metadata.PackageNotFoundError:
        return None


def check_demo_packages(root=ROOT, version_of=metadata.version):
    pinned = pins(DEMO_REQUIREMENTS, root)
    missing = sorted(n for n in pinned if installed(n, version_of) is None)
    other = sorted(f"{n} {installed(n, version_of)} (закреплён {v})" for n, v in pinned.items()
                   if n not in missing and installed(n, version_of) != v)
    fix = commands(".venv/bin/python -X utf8 -m pip install -r requirements-demo.txt")
    if missing:
        return result("packages_demo", PROBLEM, f"не установлены пакеты демонстрации: {', '.join(missing)}", fix)
    if other:
        return result("packages_demo", PROBLEM, f"другие версии пакетов демонстрации: {'; '.join(other)}", fix)
    return result("packages_demo", OK, f"пакеты демонстрации ({len(pinned)}) — версии {DEMO_REQUIREMENTS}")


def check_gpu_packages(root=ROOT, version_of=metadata.version, cuda=None):
    pinned = pins(GPU_REQUIREMENTS, root)
    fix = commands(".venv/bin/python -X utf8 -m pip install -c requirements-lock.txt -r requirements-qa.txt")
    missing = [n for n in GPU_PACKAGES if installed(n, version_of) is None]
    if missing:
        return result("packages_gpu", NOTE, f"для прогонов моделей на GPU нет {', '.join(missing)} "
                      "(демонстрации они не нужны)", fix)
    other = [f"{n} {installed(n, version_of)} (закреплён {pinned.get(n)})" for n in GPU_PACKAGES
             if pinned.get(n) and installed(n, version_of) != pinned[n]]
    if other:
        return result("packages_gpu", NOTE, f"другие версии для прогонов на GPU: {'; '.join(other)}", fix)
    if cuda is None:
        cuda = cuda_available()
    if not cuda:
        return result("packages_gpu", NOTE, "torch без CUDA: прогоны моделей пойдут только с картой NVIDIA и torch "
                      "2.14.0+cu130 из requirements-qa.txt", fix)
    return result("packages_gpu", OK, "torch с CUDA и transformers — версии requirements-qa.txt")


def cuda_available():
    if importlib.util.find_spec("torch") is None:
        return False
    import torch
    return torch.cuda.is_available()


# ---- disk and card --------------------------------------------------------------------------------------------

def check_disk(root=ROOT, free=None):
    from nir4 import pipeline, settings
    need = settings.DEFAULTS["min_free_disk_gb"]
    free = pipeline.free_gb(root) if free is None else free
    if free < need:
        return result("disk", PROBLEM, f"свободно {free:.1f} ГБ, а этапы проверяют не меньше min_free_disk_gb = "
                      f"{need} ГБ (демонстрация пишет мегабайты, но проверка та же): освободите место или задайте "
                      "min_free_disk_gb в своём файле настроек",
                      commands("df -h .", "Get-PSDrive -PSProvider FileSystem"))
    return result("disk", OK, f"свободно {free:.1f} ГБ (нужно не меньше {need})")


def check_card(state=None, probe=None):
    from nir4 import pipeline
    state = (probe or pipeline.gpu_state)() if state is None else state
    if not state:
        return result("gpu", NOTE, "карта NVIDIA не найдена (nvidia-smi): демонстрация идёт на CPU, прогоны моделей "
                      "ей нужны")
    return result("gpu", OK, f"{state['gpu']}: свободно {state['memory_free_mib']} МиБ из "
                  f"{state['memory_total_mib']} (порог очереди {pipeline.MIN_FREE_VRAM_MIB}, у LLM — по её записи)")


# ---- NER models ---------------------------------------------------------------------------------------------

def ner_model_state(name, version_of=metadata.version):
    """(ready, message, commands) of an NER model of the registry (nir4/registry.py::ner_model_names): the packages it
    imports and its weights against its record (nir_ner/models.py::check_files); the stub needs nothing."""
    from nir4 import registry
    if name == registry.NER_STUB:
        return True, "подставная модель: пакеты и веса не нужны", None
    from nir_ner import models as ner_models
    spec = ner_models.MODELS[name]
    if spec["kind"] == "natasha":
        packages, fix = ("natasha",), commands(".venv/bin/python -X utf8 -m pip install -r requirements-lock.txt")
    else:
        packages = GPU_PACKAGES
        fix = commands(".venv/bin/python -X utf8 -m pip install -c requirements-lock.txt -r requirements-qa.txt")
    missing = [n for n in packages if installed(n, version_of) is None]
    if missing:
        return False, f"не установлены {', '.join(missing)}", fix
    problem = weights_problem(name, weights_signature(name))
    if problem:
        download = commands(f".venv/bin/python -X utf8 scripts/ner_eval.py models --download --model {name}")
        return False, f"веса не совпадают с записью модели или их нет: {problem}", download
    where = "веса пакета natasha" if spec["kind"] == "natasha" else f"веса в .cache/ner_models/{name}/"
    return True, f"{where} совпадают с записью outputs/ner/models/{name}.json", None


def weights_signature(name):
    """(file, size, mtime) of the weights of an NER model: what the cached check depends on."""
    from nir_ner import models as ner_models
    spec = ner_models.MODELS[name]
    files = ner_models.natasha_files().values() if spec["kind"] == "natasha" else         [ner_models.model_dir(name) / f for f in spec["files"]]
    found = []
    for path in files:
        try:
            stat = Path(path).stat()
            found.append((str(path), stat.st_size, stat.st_mtime_ns))
        except OSError:
            found.append((str(path), None, None))
    return tuple(found)


@lru_cache(maxsize=16)
def weights_problem(name, signature):
    """Why the weights of an NER model differ from its record, or None; cached by their sizes and times (a
    transformer has gigabytes to hash)."""
    from nir_ner import models as ner_models
    try:
        ner_models.check_files(name)
    except (OSError, ValueError, KeyError) as error:
        return f"{type(error).__name__}: {error}"
    return None


def check_ner_models(version_of=metadata.version):
    from nir4 import registry
    states = {name: ner_model_state(name, version_of) for name in registry.ner_model_names()
              if name != registry.NER_STUB}
    missing = {name: state for name, state in states.items() if not state[0]}
    if not missing:
        return result("ner_models", OK, f"модели NER готовы: {', '.join(states)}")
    first = next(iter(missing.values()))[2]
    text = "; ".join(f"{name} — {state[1]}" for name, state in missing.items())
    return result("ner_models", NOTE, f"модели NER не готовы (демонстрациям не нужны, кроме natasha для demo_ner): "
                  f"{text}", first, blocks_demo=False)


# ---- all ------------------------------------------------------------------------------------------------------

def relative(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def diagnose(root=ROOT):
    return [check_python(), check_line_endings(root), check_udpipe(), check_demo_packages(root),
            check_gpu_packages(root), check_disk(root), check_card(), check_ner_models()]


def render(results, windows=None):
    """The lines doctor prints: a mark, the name and the message; the commands of a problem or a note under it."""
    windows = sys.platform == "win32" if windows is None else windows
    marks = {OK: "✓", PROBLEM: "✗", NOTE: "·"}
    lines = []
    for entry in results:
        lines.append(f"{marks[entry['status']]} {entry['name']}: {entry['message']}")
        if entry["commands"] and entry["status"] != OK:
            first, second = ("powershell", "posix") if windows else ("posix", "powershell")
            lines.append(f"    {first}: {entry['commands'][first]}")
            lines.append(f"    {second}: {entry['commands'][second]}")
    ready = not any(e["blocks_demo"] for e in results)
    lines.append("демонстрация запустится" if ready else "демонстрация не запустится: исправьте отмеченное ✗")
    return lines, ready

