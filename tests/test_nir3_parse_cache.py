"""Compressed parse cache (PLAN_NIR3.md, rule 8 and Задача 14г; nir3/parse_cache.py, scripts/nir3_parse_cache.py).

A parse read from a compressed entry equals the parse read from the entry of nir1/parse_cache.py it was moved from
(also the moves enumerated on it); bad entries are misses and are rewritten; the migration keeps foreign entries,
resumes after an interruption and removes leftovers; the free space guard; the cache of this environment gives the
fresh parses.
"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zlib

from nir1.generator import CachedParser
from nir1.parse_cache import DiskParseCache
from nir3 import moves as mv, parse_cache
from scripts import audit_sberquad as engine
from scripts import nir3_parse_cache as script
from scripts import nir3_spaces as spaces
from tests import needs

FINGERPRINT = "c" * 64
TEXTS = ["Москва — столица России. В ней живёт больше двенадцати миллионов человек.",
         "В 1812 году армия Наполеона вошла в город; «пожар» начался в ту же ночь."]


def roundtrip(parse):
    return json.loads(json.dumps(parse, ensure_ascii=False))


class CacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = engine.Parser()
        cls.rows = spaces.rows_of(spaces.DEV)[:3]

    def test_compressed_entry_gives_the_parse_of_the_old_entry(self):
        with tempfile.TemporaryDirectory() as temp:
            old = DiskParseCache(temp, FINGERPRINT)
            for text in TEXTS:
                old.put(text, self.parser.parse(text))
            # the sources of three dev questions and every candidate text of their moves
            moves_before = [mv.enumerate_moves(row, CachedParser(disk=old)) for row in self.rows]
            entries = sorted(old.root.glob("*/*.json"))
            raw = {p.name[:-len(".json")]: p.read_bytes() for p in entries}
            before = {text: old.get(text) for text in TEXTS}
            counts = parse_cache.migrate(temp, FINGERPRINT)
            self.assertEqual((counts["migrated"], counts["compressed_entries"]), (len(raw), len(raw)))
            self.assertGreater(len(raw), len(TEXTS) + len(self.rows))
            self.assertLess(counts["bytes_after"], counts["bytes_before"])
            self.assertEqual(list(old.root.glob("*/*.json")), [])
            new = parse_cache.CompressedParseCache(temp, FINGERPRINT)
            for key, data in raw.items():  # byte for byte, so the same parse with the same key order
                self.assertEqual(zlib.decompress(new.path(key).read_bytes()), data)
            for text in TEXTS:
                after = new.get(text)
                self.assertEqual(after, before[text])
                self.assertEqual(list(after), list(before[text]))
                self.assertEqual(after, roundtrip(self.parser.parse(text)))
                self.assertIsNone(DiskParseCache(temp, FINGERPRINT).get(text))  # the old entry is gone
            moves_after = [mv.enumerate_moves(row, CachedParser(disk=new)) for row in self.rows]
            self.assertEqual(moves_after, moves_before)
            self.assertEqual((new.misses, new.written), (0, 0))  # every parse came from a compressed entry

    def test_put_get_and_bad_entries(self):
        text = TEXTS[0]
        parse = roundtrip(self.parser.parse(text))
        with tempfile.TemporaryDirectory() as temp:
            cache = parse_cache.CompressedParseCache(temp, FINGERPRINT)
            self.assertIsNone(cache.get(text))
            cache.put(text, parse)
            self.assertEqual(cache.get(text), parse)
            path = cache.path(engine.digest(text))
            self.assertEqual(list(path.parent.glob("*.tmp")), [])
            entry = json.loads(zlib.decompress(path.read_bytes()))
            self.assertEqual(entry, {"fingerprint": FINGERPRINT, "text_sha256": engine.digest(text), "parse": parse})
            self.assertIsNone(parse_cache.CompressedParseCache(temp, "d" * 64).get(text))  # another fingerprint
            bad = [zlib.compress(parse_cache.encode({**entry, "fingerprint": "e" * 64})),
                   zlib.compress(parse_cache.encode({**entry, "text_sha256": "0" * 64})),
                   zlib.compress(parse_cache.encode({**entry, "parse": {**parse, "tokens": [
                       {**parse["tokens"][0], "text": "Ленинград"}] + parse["tokens"][1:]}})),
                   parse_cache.encode(entry),  # not compressed
                   b"\x78\x9c broken", b""]
            for data in bad:
                path.write_bytes(data)
                rejected = cache.rejected
                self.assertIsNone(cache.get(text))
                self.assertEqual(cache.rejected, rejected + 1)
            parser = CachedParser(disk=cache)  # a miss is parsed again and overwrites the entry
            self.assertEqual(roundtrip(parser.parse(text)), parse)
            self.assertEqual(cache.get(text), parse)

    def test_entry_open_in_another_process(self):
        text, parse = TEXTS[0], roundtrip(self.parser.parse(TEXTS[0]))
        with tempfile.TemporaryDirectory() as temp:
            cache = parse_cache.CompressedParseCache(temp, FINGERPRINT)
            replace = Path.replace
            failures = []

            def busy(self_, target):  # Windows refuses to replace a file another process holds open
                if len(failures) < parse_cache.RETRIES:
                    failures.append(target)
                    raise PermissionError(13, "in use")
                return replace(self_, target)
            with mock.patch.object(Path, "replace", busy), mock.patch.object(parse_cache.time, "sleep"):
                cache.put(text, parse)  # every attempt refused: skipped, nothing left behind
                self.assertEqual((cache.written, cache.skipped), (0, 1))
                self.assertEqual(list(Path(temp).rglob("*")), [p for p in Path(temp).rglob("*") if p.is_dir()])
                self.assertIsNone(cache.get(text))
                failures.clear()
                failures.extend([None] * (parse_cache.RETRIES - 2))  # two refusals, then the entry is written
                cache.put(text, parse)
                self.assertEqual((cache.written, cache.skipped), (1, 1))
            self.assertEqual(cache.get(text), parse)

    def test_migration_keeps_foreign_entries_and_resumes(self):
        text, other = TEXTS
        with tempfile.TemporaryDirectory() as temp:
            old = DiskParseCache(temp, FINGERPRINT)
            old.put(text, roundtrip(self.parser.parse(text)))
            old.put(other, roundtrip(self.parser.parse(other)))
            raw = old.path(engine.digest(text)).read_bytes()
            new = parse_cache.CompressedParseCache(temp, FINGERPRINT)
            new.path(engine.digest(text)).write_bytes(zlib.compress(raw))  # interrupted after the write
            foreign = old.path("ab" + "1" * 62)
            foreign.parent.mkdir(parents=True, exist_ok=True)
            foreign.write_bytes(parse_cache.encode({"fingerprint": "f" * 64, "text_sha256": "ab" + "1" * 62,
                                                    "parse": {}}))
            broken = old.path("ab" + "2" * 62)
            broken.write_bytes(b"{")
            leftover = old.root / "ab" / "x.123.tmp"
            leftover.write_bytes(b"")
            counts = parse_cache.migrate(temp, FINGERPRINT)
            self.assertEqual({k: counts[k] for k in ("migrated", "already_compressed", "invalid", "unreadable",
                                                     "tmp_removed", "compressed_entries")},
                             {"migrated": 1, "already_compressed": 1, "invalid": 1, "unreadable": 1,
                              "tmp_removed": 1, "compressed_entries": 2})
            self.assertTrue(foreign.exists() and broken.exists() and not leftover.exists())
            old_parse = json.loads(raw)["parse"]
            self.assertEqual(new.get(text), old_parse)
            self.assertEqual(new.get(other), roundtrip(self.parser.parse(other)))
            again = parse_cache.migrate(temp, FINGERPRINT)  # nothing left to move
            self.assertEqual((again["migrated"], again["already_compressed"], again["compressed_entries"]), (0, 0, 2))
            self.assertEqual(new.get(text), old_parse)

    def test_free_space_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            self.assertGreaterEqual(parse_cache.require_free(Path(temp) / "not" / "yet", 0), 0)
            with self.assertRaises(parse_cache.DiskSpaceError):
                parse_cache.require_free(temp, 10 ** 9)
            cache = parse_cache.CompressedParseCache(temp, FINGERPRINT, min_free_gb=10 ** 9)
            with self.assertRaises(parse_cache.DiskSpaceError):
                cache.put(TEXTS[0], {"tokens": [], "sentences": []})
            with mock.patch.object(parse_cache, "MIN_FREE_GB", 10 ** 9), self.assertRaises(parse_cache.DiskSpaceError):
                mv.parser()
            checked = []
            cache = parse_cache.CompressedParseCache(temp, FINGERPRINT, min_free_gb=0)
            with mock.patch.object(parse_cache, "require_free", lambda *a: checked.append(a)):
                for i in range(parse_cache.CHECK_EVERY + 1):
                    cache.put(f"{i}", {"tokens": [], "sentences": []})
            self.assertEqual(len(checked), 2)  # the first write and every CHECK_EVERY-th


@unittest.skipUnless(script.OUTPUT.exists(), "run scripts/nir3_parse_cache.py migrate")
class SavedTest(unittest.TestCase):
    def test_migration_record_and_cache_of_this_environment(self):
        runs = json.loads(script.OUTPUT.read_text(encoding="utf8"))["runs"]
        first = runs[0]
        # The fingerprint hashes scripts/audit_sberquad.py, the file of the parser. After a documented post-freeze patch
        # of that file outside the parser (PLAN_NIR4.md Задача 8) the record is the fingerprint of the frozen file; the
        # entries under it are the parses of this environment's parser (checked below), new parses go under the new one.
        from nir1.parse_cache import parse_fingerprint
        from scripts.main_experiment import MANIFEST, documented_patches
        current = parse_cache.fingerprint()
        patch = documented_patches(json.loads(MANIFEST.read_text(encoding="utf8"))).get("scripts/audit_sberquad.py")
        if patch is not None and patch["patched_sha256"] == engine.digest((engine.ROOT / "scripts/audit_sberquad.py")
                                                                           .read_bytes()):
            from importlib.metadata import version
            from natasha.data import NEWS_EMBEDDING, NEWS_MORPH, NEWS_SYNTAX
            packages = {p: version(p) for p in ["natasha", "navec", "slovnet", "razdel", "numpy"]}
            models = {Path(p).name: engine.digest(Path(p).read_bytes()) for p in [NEWS_EMBEDDING, NEWS_MORPH, NEWS_SYNTAX]}
            self.assertEqual(current, parse_fingerprint(packages, models))  # the inputs of the fingerprint, as there
            current = engine.digest(engine.canonical({"packages": packages, "models": models,
                                                      "parser_code_sha256": patch["frozen_sha256"]}))
        self.assertEqual(first["fingerprint"], current)
        self.assertGreater(first["migrated"], 0)
        self.assertEqual(first["unreadable"] + first["invalid"], 0)
        self.assertGreater(first["ratio"], 1)
        # the parses of this environment lie in .cache/parses, which a clone does not have
        needs.require((mv.PARSE_CACHE / first["fingerprint"][:16]).relative_to(needs.ROOT).as_posix())
        cache = parse_cache.CompressedParseCache(mv.PARSE_CACHE, first["fingerprint"])
        parser = engine.Parser()
        rows = spaces.rows_of(spaces.DEV)[:5]
        found = 0
        for row in rows:  # contexts of dev are in the cache since Задача 8
            cached = cache.get(row["context"])
            if cached is not None:
                found += 1
                self.assertEqual(cached, roundtrip(parser.parse(row["context"])))
        self.assertGreater(found, 0)


if __name__ == "__main__":
    unittest.main()
