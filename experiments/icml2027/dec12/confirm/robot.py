"""Project and replay the velocity controls for a given seed."""

import csv
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import project_smooth
import replay as r

here = Path(__file__).resolve().parent
assert mujoco.__version__ == "2.3.7"


def trace(order):
    _, _, _, d, w = project_smooth.build_bspline_mats(order)
    return float(np.sum(w[:, None] * d**2))


def main(seed):
    path = str(r.SOURCE / "data/pose_dataset_eval.npz")
    data = r.src_common.load_pose_dataset(path)
    clips = data["physics_test_indices"][:100]
    arms = [("velocity", 0.1)] if seed == 211 else []
    arms.append(("matched" if seed == 211 else f"matched{seed}", 0.1 * trace(2) / trace(1)))
    for arm, lam in arms:
        out = here / (arm + ".npz")
        if not out.exists():
            subprocess.run([
                sys.executable, project_smooth.__file__, "project", "--derivative-order", "1",
                "--raw", str(r.SOURCE / f"predictions/raw_fm_seed{seed}.npz"),
                "--split", "test", "--lam", str(lam), "--prior-mode", "raw",
                "--method", arm, "--seed", str(seed), "--workers", "7",
                "--out", str(out), "--log", arm + ".log",
            ], check=True)
        jobs = [(arm, seed, str(out), int(c), d) for c in clips for d in range(10)]
        with r.ProcessPoolExecutor(max_workers=9, initializer=r._worker_init, initargs=(path,)) as pool:
            rows = list(pool.map(r._eval_one, jobs, chunksize=5))
        with (here / (arm + ".csv")).open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(arm, len(rows), sum(bool(x["exec_ok"]) for x in rows), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 211)
