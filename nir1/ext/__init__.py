"""Generator options added after the main-experiment freeze (research/main_experiment_manifest.json).

The frozen manifest pins every top-level nir1/*.py file; modules here extend the generator without
editing those files, so `python scripts/main_experiment.py verify` stays intact. CLI: scripts/generate_ext.py.
"""
