"""The documented change of the NIR-1 manifest in the checks of NIR-2, its extension and NIR-3 (PLAN_NIR4.md,
Задача 8; scripts/nir2_protocol.py::nir1_manifest_problems, used by scripts/nir3_protocol.py).

Backward compatibility: the manifests of the tag nir3-frozen (before the patch) are intact. A changed NIR-1 manifest
is accepted only as exactly the registered patches: an unregistered change, a wrong chain of hashes, an entry with
other files and an edit of the frozen part next to a registered entry are refused.
"""
import copy
import json
import subprocess
import unittest

from scripts import nir2_protocol, nir3_protocol
from scripts.audit_sberquad import digest

TAG = "nir3-frozen"
PATHS = {"nir2": "research/nir2_manifest.json", "extension": "research/nir2_extension_manifest.json",
         "nir3": "research/nir3_manifest.json", "nir1": "research/main_experiment_manifest.json"}


def at_tag(path):
    done = subprocess.run(["git", "show", f"{TAG}:{path}"], capture_output=True, cwd=nir2_protocol.ROOT)
    return done.stdout.decode("utf-8") if done.returncode == 0 else None


def frozen_hash(document):
    frozen = document["frozen"]
    return frozen.get("nir1_manifest_sha256") or frozen["manifests"]["nir1_manifest_sha256"]


def dump(document):
    return json.dumps(document, ensure_ascii=False, indent=1) + "\n"


def patched(nir1_text, patch_id, files):
    """The NIR-1 manifest with one post_freeze_patches entry appended, as the patch writes it."""
    document = json.loads(nir1_text)
    document["addenda"].append({"kind": "post_freeze_patches", "patch_id": patch_id, "tag": TAG, "tag_commit": "c0",
                                "patches": [{"path": p, "frozen_sha256": a, "patched_sha256": b, "reason": "r"}
                                            for p, (a, b) in files.items()]})
    return dump(document)


def registered(document, patch_id, files, before, after):
    """The manifest of NIR-2 or NIR-3 with the code_revision entries of the patch."""
    document = copy.deepcopy(document)
    for path, (a, b) in files.items():
        document["addenda"].append({"kind": "code_revision", "path": path, "frozen_sha256": a, "revised_sha256": b,
                                    "nir1_patch": {"id": patch_id, "tag": TAG, "tag_commit": "c0", "frozen_sha256": a,
                                                   "patched_sha256": b, "nir1_manifest_sha256_before": before,
                                                   "nir1_manifest_sha256_after": after}})
    return document


class Nir1ManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.texts = {k: at_tag(p) for k, p in PATHS.items()}
        if any(t is None for t in cls.texts.values()):
            raise unittest.SkipTest(f"git or the tag {TAG} is not available")
        cls.documents = {k: json.loads(t) for k, t in cls.texts.items() if k != "nir1"}

    def test_the_manifests_of_the_tag_are_intact(self):
        for name, document in self.documents.items():
            self.assertEqual(digest(self.texts["nir1"].encode("utf-8")), frozen_hash(document), name)
            self.assertEqual(nir2_protocol.nir1_manifest_problems(document, frozen_hash(document), self.texts["nir1"]),
                             [], name)

    def test_the_current_checks_use_it(self):
        current = nir2_protocol.NIR1_MANIFEST.read_bytes().decode("utf-8")
        for name in ("nir2", "extension", "nir3"):
            document = json.loads((nir2_protocol.ROOT / PATHS[name]).read_text(encoding="utf8"))
            self.assertEqual(nir2_protocol.nir1_manifest_problems(document, frozen_hash(document), current), [], name)
        self.assertEqual(nir3_protocol.NIR1_MANIFEST, PATHS["nir1"])

    def test_exactly_the_registered_patches(self):
        nir1, document = self.texts["nir1"], self.documents["nir3"]
        before = digest(nir1.encode("utf-8"))
        files = {"nir1/families.py": ["a" * 64, "b" * 64], "scripts/audit_sberquad.py": ["c" * 64, "d" * 64]}
        after_text = patched(nir1, "p1", files)
        after = digest(after_text.encode("utf-8"))
        check = lambda doc, text: nir2_protocol.nir1_manifest_problems(doc, before, text)  # noqa: E731
        self.assertEqual(check(registered(document, "p1", files, before, after), after_text), [])
        self.assertEqual(check(document, after_text), ["NIR-1 manifest changed"])
        wrong_chain = registered(document, "p1", files, before, "e" * 64)
        self.assertIn("not the chain", check(wrong_chain, after_text)[0])
        other_files = registered(document, "p1", {**files, "nir1/generator.py": ["f" * 64, "0" * 64]}, before, after)
        self.assertIn("does not match the registered patch p1", check(other_files, after_text)[0])
        edited = json.loads(after_text)
        edited["frozen"]["note"] = "edited"
        edited_text = dump(edited)
        sneaky = registered(document, "p1", files, before, digest(edited_text.encode("utf-8")))
        self.assertIn("more than the registered patch entries", check(sneaky, edited_text)[0])
        second_files = {"nir1/generator.py": ["1" * 64, "2" * 64]}
        second_text = patched(after_text, "p2", second_files)
        second = registered(registered(document, "p1", files, before, after), "p2", second_files, after,
                            digest(second_text.encode("utf-8")))
        self.assertEqual(check(second, second_text), [])


if __name__ == "__main__":
    unittest.main()
