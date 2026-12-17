"""Measurement harness code shared by the NavProbe Stage 4 and Stage 5 projects.

Each module here is imported by both stages, which each check that it is reached from
their entrypoints. A run stages this package beside its stage package (see
navprobe_harness.stage), and the launcher hash-checks it and checks where it loaded from.
"""
