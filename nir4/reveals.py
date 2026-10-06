"""The journal of the openings of the texts of an evaluation corpus (PLAN_NIR4.md, Задача 17, решение пользователя
06.10.2026; research/NIR4.md §21).

The page of a critical chain shows the texts of an evaluation corpus only after a separate action of the user. Every
such opening, and every download of the record of a chain with its texts, is appended to the journal of the run,
<run>/reveals.jsonl: the state, the question (its index in the corpus file), what was opened (`chain` — the page,
`record` — the download) and the time, UTC with microseconds (Задача 18: an opening and the write of a label in the
next request must not share a time). The texts of the demonstration corpus and of dev are
shown at once and are not journaled. The review (Задача 18) compares these times with the times its labels were
written: a label written after the texts of its chain were opened elsewhere is not blind.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import threading

from scripts.audit_sberquad import canonical

JOURNAL = "reveals.jsonl"
WHAT = ("chain", "record")
_lock = threading.Lock()  # the pages of one server append from several threads


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def moment(text):
    """A time of the journal (or of the log of labels) as a comparable value."""
    return datetime.fromisoformat(text)


def record(run_dir, state_id, input_index, what):
    """Append one opening to the journal of the run; returns the entry."""
    if what not in WHAT:
        raise ValueError(f"раскрытие {what!r}: допустимо {', '.join(WHAT)}")
    entry = {"state_id": state_id, "input_index": input_index, "what": what, "utc": now()}
    with _lock, open(Path(run_dir) / JOURNAL, "ab") as stream:
        stream.write((canonical(entry) + "\n").encode("utf-8"))
    return entry


def journal(run_dir):
    """The entries of the journal in their order; [] without a journal."""
    path = Path(run_dir) / JOURNAL
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summary(run_dir):
    entries = journal(run_dir)
    return {"reveals": len(entries), "states": len({e["state_id"] for e in entries}),
            "first_utc": entries[0]["utc"] if entries else None, "last_utc": entries[-1]["utc"] if entries else None}


def of_state(run_dir, state_id):
    return [e for e in journal(run_dir) if e["state_id"] == state_id]
