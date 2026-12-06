"""Independently replay any physics arms absent from the first audit pass."""
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from audit_final import DATA, KEYS, PRED, RESULTS
from eval_common import load_pose_dataset, load_scene
from independent_audit import audit_prediction
from evaluation import dump_json


def replay(key):
    data = load_pose_dataset(DATA)
    model, site, elbow = load_scene()
    report, _ = audit_prediction(PRED / f"{key}.npz", data, model, site, elbow, data["physics_test_indices"][:100])
    dump_json(RESULTS / f"{key}_audit.json", report)
    return key, report["reproduced_phys_summary"]["exec_ok"]


def main():
    remaining = {key for key in KEYS if not (RESULTS / f"{key}_audit.json").is_file()}
    launched = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        while remaining or launched:
            ready = {key for key in remaining if (PRED / f"{key}.npz").is_file()}
            for key in sorted(ready):
                launched[key] = pool.submit(replay, key)
            remaining -= ready
            for key in list(launched):
                if launched[key].done():
                    print(launched.pop(key).result(), flush=True)
            if remaining or launched:
                time.sleep(5)


if __name__ == "__main__":
    main()
