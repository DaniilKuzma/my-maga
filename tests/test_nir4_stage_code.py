"""The code lists of the stages (PLAN_REVIEW_FIXES.md, Задача 6; REVIEW.md, finding 14).

Every module of the project whose definitions the code of a stage uses lies in the code list of the stage, so a change
of it changes the code hashes of the stage (nir4/pipeline.py::stage_code) and a run in the same directory refuses. The
use is found statically (ast): from the function of the stage, the names and module attributes it references —
functions, classes and module-level assignments (constants), in this module and in the modules it imports, also inside
functions — transitively. A module only imported, none of its definitions used, does not count: its module-level code
does not change what the stage computes. The units that run only with generator.guards (the detectors and the
functions of the pipeline that call them) are checked against the code list with the detectors.
"""
from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path
import unittest

from nir4 import pipeline, reading, registry, report, review, settings, valid_rate

ROOT = pipeline.ROOT
PACKAGES = ("nir1", "nir2", "nir3", "nir4", "scripts", "validity")
PIPELINE = "nir4/pipeline.py"
GUARD_UNITS = {(PIPELINE, "guard_generator_run"), (PIPELINE, "guard_explanation"), (PIPELINE, "record_decision")}
# the reader llm runs only with a generative model (PLAN_NIR4_FINISH.md, Задача 2): its modules are checked against the
# code list of a stage with a generative model (pipeline.stage_code adds registry.LLM_CODE then)
LLM_MODULES = "nir4/llm"
# the error rate on the valid tests is counted only with the setting `validity` (PLAN_VALIDITY.md, Задача 8): the stages read
# and report add its code to their lists then, runs without the setting keep theirs
VALID_RATE = "nir4/valid_rate.py"
DEMO = settings.load(ROOT / "nir4/data/demo_settings.json")


def resolve(name):
    parts = name.split(".")
    if parts[0] not in PACKAGES:
        return None
    path = ROOT.joinpath(*parts)
    if path.with_suffix(".py").is_file():
        return path.with_suffix(".py").relative_to(ROOT).as_posix()
    if (path / "__init__.py").is_file():
        return (path / "__init__.py").relative_to(ROOT).as_posix()
    return None


@lru_cache(None)
def parsed(path):
    """(the top-level import statements, {name: its definition}: functions, classes, module-level assignments)."""
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    imports, definitions = [], {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            definitions[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                definitions.update({n.id: node for n in ast.walk(target) if isinstance(n, ast.Name)})
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append(node)
    return imports, definitions


def aliases(nodes):
    """{local name: (module file, imported name or None)} of the import statements among the nodes."""
    found = {}
    for node in nodes:
        for n in ast.walk(node):
            if isinstance(n, ast.Import):
                for alias in n.names:
                    name = alias.name if alias.asname else alias.name.split(".")[0]
                    if resolve(name):
                        found[alias.asname or name] = (resolve(name), None)
            elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                base = resolve(n.module)
                for alias in n.names:
                    module = resolve(f"{n.module}.{alias.name}")
                    if module:
                        found[alias.asname or alias.name] = (module, None)
                    elif base:
                        found[alias.asname or alias.name] = (base, alias.name)
    return found


def used(entries, stop=frozenset()):
    """The files whose definitions the units (file, name) use, transitively; the units of `stop` are not entered."""
    files, seen, todo = set(), set(), []

    def visit(path, name):
        _, definitions = parsed(path)
        if name in definitions and (path, name) not in seen and (path, name) not in stop \
                and not any(path.startswith(prefix) for prefix in stop if isinstance(prefix, str)):
            seen.add((path, name))
            files.add(path)
            todo.append((path, definitions[name]))

    for path, name in entries:
        visit(path, name)
    while todo:
        path, node = todo.pop()
        imports, definitions = parsed(path)
        local = {**aliases(imports), **aliases([node])}
        for n in ast.walk(node):
            if isinstance(n, ast.Name):
                if n.id in local:
                    if local[n.id][1]:
                        visit(*local[n.id])
                elif n.id in definitions:
                    visit(path, n.id)
            elif isinstance(n, ast.Attribute):
                chain, value = [], n
                while isinstance(value, ast.Attribute):
                    chain.append(value.attr)
                    value = value.value
                if isinstance(value, ast.Name) and value.id in local and local[value.id][1] is None:
                    target = local[value.id][0]
                    for attribute in reversed(chain):  # package.module.name
                        module = resolve(target[:-len("/__init__.py")].replace("/", ".") + "." + attribute) \
                            if target.endswith("/__init__.py") else None
                        if module:
                            target = module
                            continue
                        visit(target, attribute)
                        break
    return files


def listed(patterns):
    return {p.relative_to(ROOT).as_posix() for pattern in patterns for p in ROOT.glob(pattern) if p.is_file()}


def code_of(patterns, guards, generative=False):
    s = {**DEMO, "generator": {**DEMO["generator"], "guards": ["predicate_attachment"] if guards else []}}
    if generative:
        s["model"] = registry.LLM
    return set(pipeline.stage_code(patterns, s))


STAGES = {  # stage: (entry units, its code list)
    "generate": ([(PIPELINE, "generate"), ("scripts/generate_qa.py", "main"), ("scripts/generate_ext.py", "main")],
                 pipeline.GENERATE_CODE),
    "test": ([(PIPELINE, "test")], pipeline.TEST_CODE),
    "search": ([(PIPELINE, "search_stage")], pipeline.SEARCH_CODE),
    "minimize": ([(PIPELINE, "minimize_stage")], pipeline.MINIMIZE_CODE),
    "packet": ([("nir4/review.py", "packet_stage")], review.REVIEW_CODE),
    "read": ([("nir4/reading.py", "read_stage")], reading.READ_CODE),
}


class StageCodeTest(unittest.TestCase):
    def test_every_used_module_is_in_the_code_of_its_stage(self):
        for stage, (entries, patterns) in STAGES.items():
            with self.subTest(stage=stage, guards=False):
                found = used(entries, frozenset(GUARD_UNITS | {"nir4/detectors/", LLM_MODULES, VALID_RATE}))
                self.assertEqual(sorted(found - code_of(patterns, False)), [])
            with self.subTest(stage=stage, guards=True):
                self.assertEqual(sorted(used(entries, frozenset({LLM_MODULES, VALID_RATE})) - code_of(patterns, True)), [])
            with self.subTest(stage=stage, guards=True, generative=True):
                self.assertEqual(sorted(used(entries, frozenset({VALID_RATE})) - code_of(patterns, True, True)), [])

    def test_report(self):
        entry = [("nir4/report.py", "report_stage")]
        self.assertEqual(sorted(used(entry, frozenset({VALID_RATE})) - listed(report.REPORT_CODE)), [])
        self.assertEqual(sorted(used(entry) - listed(report.REPORT_CODE + valid_rate.CODE)), [])

    def test_the_valid_rate(self):
        """With the setting `validity` the stage read has the code of the estimate; the lists without it do not."""
        found = used(STAGES["read"][0], frozenset(GUARD_UNITS | {"nir4/detectors/", LLM_MODULES}))
        self.assertTrue(set(valid_rate.CODE) <= found)
        self.assertEqual(sorted(found - code_of(reading.READ_CODE + valid_rate.CODE, False)), [])
        self.assertFalse(set(valid_rate.CODE) & code_of(reading.READ_CODE, False))

    def test_the_finding_of_the_review(self):
        """REVIEW.md, finding 14: nir3/chain.py writes chain.certificate_sha256 by nir2/suite.py; the detectors call
        nir1/placement.py and nir1/ext/attachment.py."""
        found = used(STAGES["search"][0])
        self.assertIn("nir2/suite.py", found)
        self.assertIn("nir2/suite.py", code_of(pipeline.SEARCH_CODE, False))
        with_guards = used(STAGES["test"][0])
        for path in ("nir1/placement.py", "nir1/ext/attachment.py", "nir3/moves.py", "nir3/profiles.py"):
            self.assertIn(path, with_guards)
            self.assertIn(path, code_of(pipeline.TEST_CODE, True))

    def test_the_checkers_of_the_export(self):
        """PLAN_SECOND_REVIEW.md, Задача 10: generate runs scripts/check_qa_export.py and scripts/check_word_integrity.py
        as separate processes (by path, unseen by the analysis): both are listed by hand; the checks of a state and the
        profiles use the integrity of words, found by the analysis."""
        checkers = ("scripts/check_qa_export.py", "scripts/check_word_integrity.py")
        for path in checkers:
            self.assertIn(path, code_of(pipeline.GENERATE_CODE, False))
        self.assertIn("scripts/check_word_integrity.py", used(STAGES["search"][0]))
        for stage in ("search", "minimize", "packet"):
            self.assertIn("scripts/check_word_integrity.py", code_of(STAGES[stage][1], False))
        self.assertIn("scripts/check_word_integrity.py", used([("nir3/profiles.py", "apply")]))
        self.assertIn("scripts/check_word_integrity.py", code_of(pipeline.TEST_CODE, True))

    def test_the_analysis_sees_attributes_constants_and_local_imports(self):
        found = used([(PIPELINE, "search_stage")])
        self.assertIn("scripts/nir3_eval.py", found)  # nir3_eval.complete_questions, a local import
        self.assertIn("nir2/extension.py", found)  # the constant nir3_ctrl_seeds.BASE uses nir2/extension.TRAINING
        self.assertNotIn("scripts/nir3_protocol.py", found)  # imported by nir3_eval, none of it used by search
        self.assertNotIn("nir4/review.py", found)  # imported elsewhere in the pipeline, not used by search


if __name__ == "__main__":
    unittest.main()
