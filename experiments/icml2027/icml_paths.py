"""Locations in the unpacked input snapshot. The runner sets an absolute root."""

import os
from pathlib import Path

ARCHIVE = Path(os.environ["GCNF_ARCHIVE_ROOT"])
TOOLS = ARCHIVE / ".tools"
DARCY = TOOLS / "darcy-transformer-ablation-20261201"
SUITE = TOOLS / "darcy-icml-suite-20261201"
BASE = TOOLS / "darcy-neural-basis-20261124/pca_std_suite"
PDE = TOOLS / "pde-repro-e551b35/datasets/pde"
