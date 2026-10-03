"""Compressed on-disk cache of Natasha parses (PLAN_NIR3.md, rule 8 and Задача 14г; research/NIR3.md §23).

The cache of nir1/parse_cache.py with zlib-compressed entries; the frozen class is not changed. The same fingerprint
(nir1.parse_cache.parse_fingerprint), the same key (SHA-256 of the text) and the same entry {"fingerprint",
"text_sha256", "parse"} serialized in the same way, then compressed. An entry is used only if it decompresses, its
stored fingerprint and text hash match and every token still spans its own text (nir1.parse_cache.consistent);
anything else is a miss, and the entry is recomputed and atomically overwritten. The cache cannot change results.
Processes of one run share the cache; on Windows an entry open in another process cannot be replaced, and after a few
attempts the write is skipped (counted).

Entries lie next to those of nir1/parse_cache.py: <directory>/<fingerprint[:16]>/<sha[:2]>/<sha>.json.zlib; the
scripts of NIR-1 and NIR-2 keep their uncompressed entries <sha>.json, which `migrate` moves to the compressed form:
each entry is compressed byte for byte, read back and compared with the original before the original is removed.

Free disk space: `require_free` stops a run if less than MIN_FREE_GB is free (checked when the parser of nir3.moves is
created and on every CHECK_EVERY-th write of the cache).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import time
import zlib

from nir1.parse_cache import consistent, parse_fingerprint
from scripts import audit_sberquad as engine

SUFFIX = ".json.zlib"
LEVEL = 6
MIN_FREE_GB = 20
CHECK_EVERY = 1000
RETRIES = 5
GB = 2 ** 30


class DiskSpaceError(RuntimeError):
    pass


def fingerprint():
    """The fingerprint of the primary parser in this environment (as scripts/generate_qa.py --parse-cache)."""
    from natasha.data import NEWS_EMBEDDING, NEWS_MORPH, NEWS_SYNTAX
    packages = {p: version(p) for p in ["natasha", "navec", "slovnet", "razdel", "numpy"]}
    models = {Path(p).name: engine.digest(Path(p).read_bytes()) for p in [NEWS_EMBEDDING, NEWS_MORPH, NEWS_SYNTAX]}
    return parse_fingerprint(packages, models)


def free_gb(path):
    path = Path(path).resolve()
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free / GB


def require_free(path, gigabytes=None):
    gigabytes = MIN_FREE_GB if gigabytes is None else gigabytes
    free = free_gb(path)
    if free < gigabytes:
        raise DiskSpaceError(f"{free:.1f} GB free on the disk of {path}, less than {gigabytes} GB: "
                             "free the disk before a long run (PLAN_NIR3.md, rule 8)")
    return free


def encode(entry):
    """The bytes of an entry of nir1/parse_cache.py (key order kept, no sort), before compression."""
    return json.dumps(entry, ensure_ascii=False, separators=(",", ":")).encode("utf8")


def write_atomic(path, data):
    """True if written. On Windows an entry open in another process (processes of one run share the cache and texts)
    cannot be replaced: after RETRIES attempts the write is skipped — the cache only saves time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    pending.write_bytes(data)
    for attempt in range(RETRIES):
        try:
            pending.replace(path)
            return True
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    pending.unlink(missing_ok=True)
    return False


def unpack(data):
    """The entry of compressed bytes, or None."""
    try:
        return json.loads(zlib.decompress(data).decode("utf8"))
    except (ValueError, zlib.error):
        return None


class CompressedParseCache:
    def __init__(self, directory, fingerprint, min_free_gb=None):
        self.fingerprint = fingerprint
        self.root = Path(directory) / fingerprint[:16]
        self.min_free_gb = min_free_gb
        self.hits = self.misses = self.rejected = self.written = self.skipped = 0

    def path(self, text_sha256):
        return self.root / text_sha256[:2] / f"{text_sha256}{SUFFIX}"

    def get(self, text):
        key = engine.digest(text)
        path = self.path(key)
        if not path.is_file():
            self.misses += 1
            return None
        try:
            entry = unpack(path.read_bytes())
        except OSError:
            entry = None
        if (not isinstance(entry, dict) or entry.get("fingerprint") != self.fingerprint
                or entry.get("text_sha256") != key or not consistent(text, entry.get("parse"))):
            self.rejected += 1
            self.misses += 1
            return None
        self.hits += 1
        return entry["parse"]

    def put(self, text, parse):
        if self.written % CHECK_EVERY == 0:
            require_free(self.root, self.min_free_gb)
        key = engine.digest(text)
        entry = {"fingerprint": self.fingerprint, "text_sha256": key, "parse": parse}
        if write_atomic(self.path(key), zlib.compress(encode(entry), LEVEL)):
            self.written += 1
        else:
            self.skipped += 1

    def stats(self):
        return {"hits": self.hits, "misses": self.misses, "rejected_entries": self.rejected, "written": self.written,
                "skipped_writes": self.skipped}


# ---- moving the entries of nir1/parse_cache.py ----------------------------------------------------------------

def same(target, raw):
    try:
        return zlib.decompress(target.read_bytes()) == raw
    except (OSError, zlib.error):
        return False


def migrate_entry(source, fingerprint):
    """(outcome, bytes before, bytes after) for one entry <sha>.json of nir1/parse_cache.py. An entry that is not
    readable or not of this fingerprint and its own text hash is left in place."""
    key = source.name[:-len(".json")]
    raw = source.read_bytes()
    try:
        entry = json.loads(raw.decode("utf8"))
    except ValueError:
        return "unreadable", len(raw), 0
    if (not isinstance(entry, dict) or entry.get("fingerprint") != fingerprint or entry.get("text_sha256") != key
            or not isinstance(entry.get("parse"), dict)):
        return "invalid", len(raw), 0
    target = source.with_name(key + SUFFIX)
    outcome = "migrated"
    if target.is_file() and same(target, raw):
        outcome = "already_compressed"  # an interrupted migration: the compressed entry was written
    else:
        write_atomic(target, zlib.compress(raw, LEVEL))
        if not same(target, raw):
            raise RuntimeError(f"compressed entry differs from {source}")
    source.unlink()
    return outcome, len(raw), target.stat().st_size


def migrate(directory, fingerprint, workers=8):
    """Move every entry of nir1/parse_cache.py under <directory>/<fingerprint[:16]> to the compressed form; remove the
    leftovers *.tmp of interrupted writes. Returns the counts."""
    root = Path(directory) / fingerprint[:16]
    counts = {"migrated": 0, "already_compressed": 0, "invalid": 0, "unreadable": 0, "tmp_removed": 0,
              "bytes_before": 0, "bytes_after": 0}
    if not root.is_dir():
        return counts
    for leftover in root.glob("*/*.tmp"):
        leftover.unlink()
        counts["tmp_removed"] += 1
    sources = sorted(root.glob("*/*.json"))
    with ThreadPoolExecutor(workers) as pool:
        for outcome, before, after in pool.map(lambda s: migrate_entry(s, fingerprint), sources):
            counts[outcome] += 1
            if outcome in ("migrated", "already_compressed"):
                counts["bytes_before"] += before
                counts["bytes_after"] += after
    counts["compressed_entries"] = sum(1 for _ in root.glob(f"*/*{SUFFIX}"))
    return counts
