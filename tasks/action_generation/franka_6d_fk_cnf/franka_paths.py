"""Locate read-only Franka inputs independently of the source checkout."""

import os
from pathlib import Path
from xml.etree import ElementTree

HERE = Path(__file__).resolve().parent
ARCHIVE = Path(os.environ.get("GCNF_ARCHIVE_ROOT", HERE.parents[2] / "datasets/cvpr2027")).resolve()
FULL = ARCHIVE / "experiments/motion_field_fk_full_20261203"
FK_CNF = ARCHIVE / "experiments/motion_field_fk_cnf_20261203"
SIM = ARCHIVE / "experiments/motion_field_icml_20261202/sim"
SCENE = SIM / "franka_tabletop_free.xml"


def input_file(path: str | Path) -> Path:
    """Prefer local data or checkpoints, then the archived run and its baseline."""
    for root in (HERE, FULL, FK_CNF):
        candidate = root / path
        if candidate.is_file():
            return candidate
    return HERE / path


POSE_DATASET = input_file("data/pose_dataset_eval.npz")


def scene_xml() -> str:
    """Relocate the scene's archived mesh directory in memory for MuJoCo."""
    scene = ElementTree.parse(SCENE).getroot()
    compiler = scene.find("compiler")
    meshes = Path(compiler.attrib["meshdir"])
    if ".tools" in meshes.parts:
        meshes = ARCHIVE.joinpath(*meshes.parts[meshes.parts.index(".tools"):])
    compiler.set("meshdir", str(SIM / meshes))
    return ElementTree.tostring(scene, encoding="unicode")
