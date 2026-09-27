"""Persistent on-disk cache of Natasha parses (PLAN.md, З14; option --parse-cache DIR).

Key: SHA-256 of the text plus a fingerprint of everything that determines the parse (package
versions, model file hashes, the parsing code). An entry is used only if its stored fingerprint and
text hash match and every token still spans its own text; anything else is a miss, and the entry is
recomputed and atomically overwritten. The cache cannot change results; it only saves time.
"""
import json
import os
from pathlib import Path

from scripts import audit_sberquad as engine


def parse_fingerprint(packages, models):
    """Fingerprint of the primary parser: versions, model hashes and the frozen parsing code."""
    code = engine.digest((engine.ROOT / "scripts/audit_sberquad.py").read_bytes())
    return engine.digest(engine.canonical({"packages": packages, "models": models, "parser_code_sha256": code}))


def consistent(text, parse):
    try:
        return all(text[t["start"]:t["stop"]] == t["text"] for t in parse["tokens"]) and isinstance(parse["sentences"], list)
    except (KeyError, TypeError, IndexError):
        return False


class DiskParseCache:
    def __init__(self, directory, fingerprint):
        self.fingerprint = fingerprint
        self.root = Path(directory) / fingerprint[:16]
        self.hits = self.misses = self.rejected = 0

    def path(self, text_sha256):
        return self.root / text_sha256[:2] / f"{text_sha256}.json"

    def get(self, text):
        key = engine.digest(text)
        path = self.path(key)
        if not path.is_file():
            self.misses += 1
            return None
        try:
            entry = json.loads(path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            entry = None
        if (not isinstance(entry, dict) or entry.get("fingerprint") != self.fingerprint
                or entry.get("text_sha256") != key or not consistent(text, entry.get("parse"))):
            self.rejected += 1
            self.misses += 1
            return None
        self.hits += 1
        return entry["parse"]

    def put(self, text, parse):
        key = engine.digest(text)
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(f".{os.getpid()}.tmp")
        # Key order is preserved (no sort) so a cached parse is the same object as a fresh one.
        entry = {"fingerprint": self.fingerprint, "text_sha256": key, "parse": parse}
        pending.write_text(json.dumps(entry, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
        pending.replace(path)

    def stats(self):
        return {"hits": self.hits, "misses": self.misses, "rejected_entries": self.rejected}
