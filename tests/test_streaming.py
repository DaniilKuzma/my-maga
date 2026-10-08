"""Streaming input/output and the persistent parse cache (PLAN.md, З14)."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from nir1.generator import CachedParser, Generator
from nir1.inputs import expand_paragraph, iter_sources, read_sources
from nir1.parse_cache import DiskParseCache
from scripts import audit_sberquad as audit
from scripts.generate_qa import iter_checkpoints, load_checkpoints, save_views

ROOT = audit.ROOT


def setUpModule():
    # the temporary directories of these tests live in .cache/, which a clone does not have
    # (REVIEW.md, finding 13; PLAN_REVIEW_FIXES.md, Задача 17)
    (ROOT / ".cache").mkdir(exist_ok=True)


def legacy_read_sources(path, input_format="auto"):
    """read_sources before З14 (whole file in memory), kept here as the reference behaviour."""
    if input_format == "auto":
        input_format = "squad" if path.suffix.lower() == ".json" else "jsonl"
    text = path.read_text(encoding="utf-8-sig")
    if input_format == "squad":
        document = json.loads(text)
        sources = []
        for ai, article in enumerate(document["data"]):
            for pi, paragraph in enumerate(article["paragraphs"]):
                sources.extend(expand_paragraph(paragraph, {"format": "squad", "article_index": ai,
                                                            "paragraph_index": pi}, article.get("title")))
        return sources
    sources = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON at line {number}: {error.msg}") from error
        if isinstance(record, dict) and "qas" in record:
            sources.extend(expand_paragraph(record, {"format": "jsonl", "line": number}, record.get("title")))
        elif isinstance(record, dict) and record.get("schema") == "qa_handoff":
            sources.append(record)
        else:
            sources.append(record.get("source", record) if isinstance(record, dict) else record)
    return sources


def outcome(function, path):
    try:
        return ("ok", function(path))
    except ValueError as error:
        return ("error", str(error))


class StreamingInputTest(unittest.TestCase):
    def test_streamed_sources_equal_the_whole_file_reader(self):
        qa = {"context": "Текст ответа.", "question": "Что?", "answers": {"text": ["Текст"], "answer_start": [0]}}
        group = {"context": "Текст.", "qas": [{"question": "Что?", "answers": [{"text": "Текст", "answer_start": 0}]}] * 2}
        cases = {
            "crlf_bom_blank.jsonl": ("\ufeff" + json.dumps(qa, ensure_ascii=False) + "\r\n\r\n"
                                     + json.dumps({"source": qa}, ensure_ascii=False) + "\r\n").encode("utf8"),
            "grouped.jsonl": (json.dumps(group, ensure_ascii=False) + "\n" + json.dumps(qa, ensure_ascii=False)).encode("utf8"),
            "bad.jsonl": b'{"context": 1}\n{broken\n',
            "squad.json": json.dumps({"data": [{"title": "T", "paragraphs": [group]}]}, ensure_ascii=False).encode("utf8"),
        }
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as name:
            for filename, content in cases.items():
                path = Path(name) / filename
                path.write_bytes(content)
                self.assertEqual(outcome(read_sources, path), outcome(legacy_read_sources, path), filename)
                self.assertEqual(outcome(lambda p: list(iter_sources(p)), path), outcome(legacy_read_sources, path), filename)

    def test_line_separators_inside_json_strings_are_read(self):
        """Post-freeze patch (NIR-2, Задача 9а): U+2028 and the other splitlines() boundaries inside a JSON string
        no longer split the record; the frozen whole-file reader (legacy) still fails on such a file. The other
        boundaries (VT, FF, FS, GS, RS) are control characters that JSON allows only escaped."""
        qa = {"context": "Текст ответа.", "question": "Что?", "answers": {"text": ["Текст"], "answer_start": [0]}}
        separators = [chr(c) for c in (0x2028, 0x2029, 0x85)]  # the splitlines() boundaries JSON allows raw in strings
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as name:
            for separator in separators:
                separated = dict(qa, context="Первая" + separator + "вторая.")
                path = Path(name) / "separator.jsonl"
                lines = [json.dumps(qa, ensure_ascii=False), json.dumps(separated, ensure_ascii=False)]
                path.write_bytes((lines[0] + chr(10) + lines[1] + chr(13) + chr(10)).encode("utf8"))
                self.assertEqual(list(iter_sources(path)), [qa, separated], repr(separator))
                self.assertEqual(outcome(legacy_read_sources, path)[0], "error", repr(separator))

    def test_real_inputs_are_unchanged(self):
        for name in ["generator_demo.jsonl", "extended_demo.jsonl", "sberquad_pilot.jsonl", "qa_annotations_demo.json"]:
            path = ROOT / "data" / name
            self.assertEqual(list(iter_sources(path)), legacy_read_sources(path), name)


class StreamingViewsTest(unittest.TestCase):
    def test_views_from_a_generator_equal_views_from_a_list(self):
        generator = Generator()
        sources = read_sources(ROOT / "data/generator_demo.jsonl")
        records = [dict(generator.generate(s), input_index=i) for i, s in enumerate(sources)]
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as name:
            first, second = Path(name) / "a" / "run.jsonl", Path(name) / "b" / "run.jsonl"
            save_views(first, records, len(records))
            save_views(second, (r for r in records), len(records))
            for suffix in [".jsonl", ".allowed.jsonl", ".review-template.jsonl", ".summary.json"]:
                self.assertEqual(first.with_suffix(suffix).read_bytes(), second.with_suffix(suffix).read_bytes(), suffix)
            self.assertFalse(list(Path(name).rglob("*.tmp")))

    def test_checkpoints_are_verified_against_streamed_sources(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as name:
            directory = Path(name)
            source = {"context": "Текст.", "question": "?", "answers": {"text": ["Текст"], "answer_start": [0]}}
            record = {"input_index": 0, "run_sha256": "run", "source_sha256": audit.digest(audit.canonical(source))}
            record["record_sha256"] = audit.digest(audit.canonical(record))
            (directory / "000000.json").write_text(audit.canonical(record) + "\n", encoding="utf8")
            self.assertEqual(load_checkpoints(directory, iter([source, source]), "run"), 1)
            self.assertEqual(list(iter_checkpoints(directory)), [record])
            with self.assertRaisesRegex(ValueError, "prefix"):
                load_checkpoints(directory, iter([]), "run")


class ParseCacheTest(unittest.TestCase):
    TEXT = "Карл Линней родился в 1707 году в Южной Швеции."

    def test_cached_parse_equals_fresh_parse_and_is_reused(self):
        fresh = audit.Parser().parse(self.TEXT)
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as name:
            cache = DiskParseCache(name, "f" * 64)
            self.assertEqual(CachedParser(disk=cache).parse(self.TEXT), fresh)
            self.assertEqual(cache.stats(), {"hits": 0, "misses": 1, "rejected_entries": 0})
            again = DiskParseCache(name, "f" * 64)
            self.assertEqual(CachedParser(disk=again).parse(self.TEXT), fresh)
            self.assertEqual(again.stats()["hits"], 1)

    def test_foreign_fingerprint_and_corrupted_entries_are_rejected(self):
        parse = audit.Parser().parse(self.TEXT)
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as name:
            cache = DiskParseCache(name, "a" * 64)
            cache.put(self.TEXT, parse)
            path = cache.path(audit.digest(self.TEXT))
            entry = json.loads(path.read_text(encoding="utf8"))
            path.write_text(json.dumps(dict(entry, fingerprint="a" * 63 + "b")), encoding="utf8")
            self.assertIsNone(cache.get(self.TEXT))
            broken = json.loads(json.dumps(parse))
            broken["tokens"][0]["start"] += 1
            path.write_text(json.dumps(dict(entry, parse=broken)), encoding="utf8")
            self.assertIsNone(cache.get(self.TEXT))
            path.write_text("{not json", encoding="utf8")
            self.assertIsNone(cache.get(self.TEXT))
            self.assertEqual(cache.stats()["rejected_entries"], 3)

    def test_cli_cache_hits_on_second_run_without_changing_results(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as name:
            directory = Path(name)

            def run(output, *args):
                result = subprocess.run([sys.executable, str(ROOT / "scripts/generate_qa.py"), str(ROOT / "data/generator_demo.jsonl"),
                                         "--output", str(directory / output / "run.jsonl"), *args],
                                        capture_output=True, text=True, encoding="utf8")
                self.assertEqual(result.returncode, 0, result.stderr)
                return directory / output / "run"
            plain = run("plain")
            cold = run("cold", "--parse-cache", str(directory / "parses"))
            warm = run("warm", "--parse-cache", str(directory / "parses"))
            for suffix in [".jsonl", ".allowed.jsonl", ".review-template.jsonl"]:
                self.assertEqual(plain.with_suffix(suffix).read_bytes(), cold.with_suffix(suffix).read_bytes())
                self.assertEqual(plain.with_suffix(suffix).read_bytes(), warm.with_suffix(suffix).read_bytes())
            stats = json.loads(warm.with_suffix(".summary.json").read_text(encoding="utf8"))["parse_cache"]
            self.assertGreater(stats["hits"], 0)
            self.assertEqual(stats["misses"], 0)
            self.assertNotIn("parse_cache", json.loads(plain.with_suffix(".summary.json").read_text(encoding="utf8")))


if __name__ == "__main__":
    unittest.main()
