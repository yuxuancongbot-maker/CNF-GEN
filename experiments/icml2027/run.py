"""Stage an isolated run tree, then run a selected study from its own directory."""

import argparse
import os
import shutil
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parents[1]
TASKS = REPO / "tasks"
PDE = TASKS / "PDE_generation"
MODULES = [
    SOURCE,
    PDE / "neural_basis_darcy",
    PDE / "darcy_dit_suite",
    PDE / "burgers_sobolev_cnf",
    TASKS / "action_generation/franka_6d_fk_cnf",
    TASKS / "shape_completion/hunyuan3d_cnf_warp",
]
STUDIES = ("dec12", "dec13")
FILES = ("*.py", "*.md", "frozen.sha256")
HELPERS = {"inputs.py", "motstats.py", "stats4.py"}


def sources():
    for study in STUDIES:
        for pattern in FILES:
            for src in (SOURCE / study).rglob(pattern):
                yield src.relative_to(SOURCE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=REPO / "runs/icml2027")
    parser.add_argument("job", help="list, prepare, or a relative script path")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    work = args.work.resolve()
    files = sorted(sources())
    scripts = [str(p) for p in files if p.suffix == ".py" and p.name not in HELPERS]
    if args.job == "list":
        print(*scripts, sep="\n")
        return
    if work.is_relative_to(SOURCE):
        parser.error("Choose a working directory outside the study sources.")
    if args.job == "prepare":
        work.mkdir(parents=True, exist_ok=False)
        for relative in files:
            target = work / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SOURCE / relative, target)
        print(f"Prepared {len(scripts)} scripts in {work}")
        return
    if args.job not in scripts:
        parser.error("Unknown script. Use list for the available paths.")
    script = work / args.job
    if not script.is_file():
        parser.error("Run prepare first with the same --work directory.")
    archive = Path(os.environ.get("GCNF_ARCHIVE_ROOT", REPO / "datasets/cvpr2027"))
    os.environ["GCNF_ARCHIVE_ROOT"] = str(archive.expanduser().resolve())
    search = [str(path) for path in MODULES]
    if os.environ.get("PYTHONPATH"):
        search.append(os.environ["PYTHONPATH"])
    os.environ["PYTHONPATH"] = os.pathsep.join(search)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ.setdefault("MPLCONFIGDIR", str(work / ".matplotlib"))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.chdir(script.parent)
    os.execv(sys.executable, [sys.executable, "-Bu", script.name, *args.args])


if __name__ == "__main__":
    main()
