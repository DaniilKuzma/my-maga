"""generate_qa.py with generator options added after the main-experiment freeze.

Same arguments, outputs, checkpoints and resume rules as scripts/generate_qa.py, plus:
  --locality none|boundary          insertion-position locality by constituent boundaries (З28, method.md §13);
  --attachment-guards none|tree     attachment guards of NIR-2 (PLAN_NIR2.md, Задача 8; method.md §15).
The frozen generate_qa.py and nir1/*.py are not edited (research/main_experiment_manifest.json pins them), so
this wrapper substitutes the generator class and extends the run fingerprint. With both options `none` the run
identity and all outputs equal those of generate_qa.py. The two options are not combined in one run.
"""
from __future__ import annotations

import argparse
import functools
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir1.ext.attachment import MODES as ATTACHMENT_MODES, AttachmentGenerator
from nir1.ext.locality import MODES, LocalityGenerator
from scripts import generate_qa as base
from scripts.audit_sberquad import digest

EXTENSION_CODE = ["nir1/ext/__init__.py", "nir1/ext/locality.py", "scripts/generate_ext.py"]
ATTACHMENT_CODE = ["nir1/ext/__init__.py", "nir1/ext/attachment.py", "scripts/generate_ext.py"]
FROZEN_FINGERPRINT = base.fingerprint


def fingerprint(*args, locality="none", attachment_guards="none", **kwargs):
    identity = FROZEN_FINGERPRINT(*args, **kwargs)
    if locality != "none":
        # Key only for the new mode: locality=none manifests equal generate_qa.py manifests.
        identity["locality"] = locality
        for path in EXTENSION_CODE:
            identity["code_sha256"][path] = digest((ROOT / path).read_bytes())
    if attachment_guards != "none":
        identity["attachment_guards"] = attachment_guards
        for path in ATTACHMENT_CODE:
            identity["code_sha256"][path] = digest((ROOT / path).read_bytes())
    return identity


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument("--locality", choices=MODES, default="none")
    options.add_argument("--attachment-guards", choices=ATTACHMENT_MODES, default="none")
    known, rest = options.parse_known_args(argv)
    if "-h" in rest or "--help" in rest:
        print("Extra options: --locality {none,boundary}, --attachment-guards {none,tree} (default none); "
              "other options as in generate_qa.py:\n")
    if known.locality != "none" and known.attachment_guards != "none":
        sys.exit("--locality and --attachment-guards are not combined in one run")
    if known.attachment_guards != "none":
        base.Generator = functools.partial(AttachmentGenerator, attachment_guards=known.attachment_guards)
    else:
        base.Generator = functools.partial(LocalityGenerator, locality=known.locality)
    base.fingerprint = functools.partial(fingerprint, locality=known.locality,
                                         attachment_guards=known.attachment_guards)
    sys.argv = [sys.argv[0], *rest]
    base.main()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
