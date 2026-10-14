"""Protocol and freeze of the NIR-3 main experiment (PLAN_NIR3.md, Задача 16; research/nir3_protocol.md,
scripts/nir3_protocol.py).

The depth cap of the protocol (§4): a layer is not expanded when S(d) exceeds the cap, the space stays of depth d, the
search record carries depth_capped, nothing changes without a cap or below it, and on dev the cap of 1000 does not
fire; the manifest: sealed and intact, its scope, the settings of the protocol, admission, revisions and addenda.
"""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from nir3 import moves as mv, search
from scripts import nir3_protocol as protocol
from scripts import nir3_resources as res
from scripts.audit_sberquad import canonical, digest
from tests.test_nir3_search import FakeReader, fake_oracle
from tests import needs

HAS_NATASHA = importlib.util.find_spec("natasha") is not None
ROOT = protocol.ROOT
SPACES = res.OUTPUT / "spaces_dev.json"


def space_of(row, index, parse, cap=None):
    return search.Space(row, res.CORPUS, index, "R1", "P-wide", parse, [search.sentence_moves("P-wide")], cap=cap)


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class CapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parse = mv.parser()
        rows = res.rows_of(res.DEV)[:60]
        cls.cases = []
        for index, row in enumerate(rows):
            layers = space_of(row, index, cls.parse).layers(3)
            if layers[0] and layers[1] and layers[2]:
                cls.cases.append((index, row, layers))
        assert len(cls.cases) >= 3

    def test_a_layer_over_the_cap_is_not_expanded(self):
        for index, row, layers in self.cases:
            free = space_of(row, index, self.parse)
            capped = space_of(row, index, self.parse, cap=layers[0])  # S(1) fits, S(2) exceeds the cap
            self.assertEqual(capped.layers(4), [layers[0], layers[1], 0, 0])
            self.assertEqual(capped.depth_cap, 2)
            free_ids = [{s.state_id for s in layer} for layer in free.traverse(2)]
            self.assertEqual([{s.state_id for s in layer} for layer in capped.traverse(2)], free_ids)
            for state in capped.traverse(2)[1]:
                self.assertEqual(capped.children(state)[0], [])
            self.assertEqual(capped.sequences(4)[2:], [0, 0])
            with tempfile.TemporaryDirectory() as directory:
                model = fake_oracle(directory, FakeReader({row["context"]}))
                record, _, order = search.run(capped, model, "S2", {"depth": 4})
                self.assertEqual(len(order), layers[0] + layers[1])
                self.assertTrue(record["space"]["complete"])
                self.assertEqual(record["space"]["depth_capped"], 2)
                record, _, _ = search.run(capped, model, "S2", {"depth": 2})
                self.assertIsNone(record["space"]["depth_capped"])  # the cap lies below the depth of the search
                record, _, _ = search.run(free, model, "S2", {"depth": 4})
                self.assertNotIn("depth_capped", record["space"])  # development runs: no cap, no field

    def test_no_change_at_or_under_the_cap(self):
        for index, row, layers in self.cases:
            free = space_of(row, index, self.parse).layers(4)
            for cap in (sum(free[:3]), search.CAP):
                capped = space_of(row, index, self.parse, cap=cap)
                self.assertEqual(capped.layers(4), free)
                self.assertIsNone(capped.depth_cap)
            capped = space_of(row, index, self.parse, cap=0)  # S(1) > 0: only depth 1
            self.assertEqual(capped.layers(4), [free[0], 0, 0, 0])
            self.assertEqual(capped.depth_cap, 1)


@unittest.skipUnless(SPACES.exists(), "run scripts/nir3_resources.py spaces")
class DevCapTest(unittest.TestCase):
    def test_the_cap_does_not_fire_on_dev(self):
        combos = json.loads(SPACES.read_text(encoding="utf8"))["combos"]
        largest = max(combos[c][str(d)]["states"]["max"] for c in combos for d in (1, 2, 3))
        self.assertEqual(largest, 849)  # R2 / P-wide, S(3) (research/nir3_protocol.md §4)
        self.assertLessEqual(largest, search.CAP)
        self.assertEqual(search.CAP, protocol.PROTOCOL_SETTINGS["depth_cap_states"])


@unittest.skipUnless(protocol.MANIFEST.exists(), "NIR-3 manifest not frozen (python scripts/nir3_protocol.py freeze)")
class FreezeTest(unittest.TestCase):
    def setUp(self):
        self.document = json.loads(protocol.MANIFEST.read_text(encoding="utf8"))
        self.frozen = self.document["frozen"]

    @needs.udpipe
    @needs.need(needs.EXTENSION_SOURCES_A)  # verify compares the frozen E_A, left out of git (Задача 5: a fresh clone with UDPipe)
    def test_manifest_is_sealed_and_intact(self):
        self.assertEqual(digest(canonical(self.frozen)), self.document["frozen_sha256"])
        self.assertEqual(self.frozen["protocol_sha256"], digest(protocol.PROTOCOL.read_bytes()))
        self.assertEqual(protocol.verify(), [])

    def test_frozen_scope(self):
        code = self.frozen["code_sha256"]
        for path in ("nir3/search.py", "nir3/chain.py", "nir3/moves.py", "nir3/profiles.py", "nir3/minimize.py",
                     "nir3/oracle.py", "nir3/adapter.py", "nir3/parse_cache.py", "scripts/nir3_resources.py",
                     "scripts/nir3_protocol.py", "nir2/metrics.py", "nir2/extension_reading.py",
                     "scripts/check_qa_export.py", "scripts/generate_qa.py"):
            self.assertIn(path, code)
        self.assertEqual(set(self.frozen["models"]), set(protocol.MODELS))
        self.assertIn(protocol.E_A, self.frozen["data_sha256"])
        self.assertIn("outputs/nir3/resources/choice.json", self.frozen["basis_sha256"])

    def test_settings_are_the_protocol_ones(self):
        settings = self.frozen["settings"]
        p = settings["protocol"]
        self.assertEqual((p["depth"], p["depth_cap_states"], p["budgets"], p["strategies"]["S4"]["beam"], p["k_int"]),
                         (4, 1000, [8, 16, 32, 64], 4, 4))
        self.assertEqual((settings["depth_cap"], settings["k_int"], settings["r2_max_per_sentence"]), (1000, 4, 2))
        self.assertEqual((p["main_combo"], p["second_combo"], p["sample"]["fraction"]), ("R1|P-base", "R2|P-wide", 1.0))
        self.assertFalse(p["moves"]["sentence_swap"])
        self.assertEqual(settings["bootstrap"], {"seed": 20260924, "resamples": 10000, "low_data": 20})
        choice = json.loads((ROOT / "outputs/nir3/resources/choice.json").read_text(encoding="utf8"))["chosen"]
        self.assertEqual((choice["depth"], choice["budget_max"], choice["beam"], choice["fraction"]),
                         (p["depth"], max(p["budgets"]), p["strategies"]["S4"]["beam"], p["sample"]["fraction"]))

    @needs.need(needs.EXTENSION_SOURCES_A)
    def test_admission(self):
        corpora = self.frozen["settings"]["protocol"]["corpora"]
        self.assertTrue(all(len(c["models"]) == 5 for c in corpora.values()))
        self.assertNotIn("mbert_tydiqa", corpora["xquad_ru"]["models"])
        self.assertNotIn("xlmr_large_sberquad", corpora["sberquad_val_eval"]["models"])
        m = self.frozen["models"]
        self.assertFalse(m["xlmr_large_sberquad"]["sberquad_metrics"])
        self.assertFalse(m["mbert_tydiqa"]["xquad_metrics"])
        rows = sum(1 for line in (ROOT / protocol.E_A).read_text(encoding="utf8").splitlines() if line.strip())
        self.assertEqual(rows, corpora["sberquad_train_free"]["questions"])

    def with_copy(self, document, action):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "manifest.json"
            path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf8")
            return action(path)

    @needs.udpipe
    def test_code_changes_need_a_documented_revision(self):
        path = "nir3/search.py"
        changed = json.loads(json.dumps(self.document))
        changed["frozen"]["code_sha256"][path] = "0" * 64
        changed["frozen_sha256"] = digest(canonical(changed["frozen"]))
        self.assertIn(f"code changed: {path}", self.with_copy(changed, protocol.verify))

        def revised(manifest):
            protocol.revise(path, "test", "test", manifest)
            return protocol.verify(manifest)
        self.assertNotIn(f"code changed: {path}", self.with_copy(changed, revised))
        missing = json.loads(json.dumps(self.document))  # a new code file after the freeze
        del missing["frozen"]["code_sha256"][path]
        missing["frozen_sha256"] = digest(canonical(missing["frozen"]))
        self.assertIn(f"code changed: {path}", self.with_copy(missing, protocol.verify))
        self.assertNotIn(f"code changed: {path}", self.with_copy(missing, revised))

    @needs.udpipe
    @needs.need(needs.EXTENSION_SOURCES_A)  # verify compares the frozen E_A, left out of git (Задача 5: a fresh clone with UDPipe)
    def test_sealed_part_and_addenda(self):
        edited = json.loads(json.dumps(self.document))
        edited["frozen"]["settings"]["protocol"]["depth"] = 3
        self.assertIn("frozen part edited after freezing", self.with_copy(edited, protocol.verify))

        def register(manifest):
            entry = {"kind": "run", "key": "x", "sha256": "1"}
            first = protocol.add_addenda([entry], "test", manifest)
            again = protocol.add_addenda([entry], "test", manifest)
            with self.assertRaises(SystemExit):
                protocol.add_addenda([{**entry, "sha256": "2"}], "test", manifest)
            return len(first), len(again), protocol.verify(manifest)
        self.assertEqual(self.with_copy(self.document, register), (1, 0, []))


if __name__ == "__main__":
    unittest.main()
