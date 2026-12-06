"""Recompute benchmark quantities from saved coefficients and rollout ledgers."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation

from eval_common import KNOTS, POS, fk_full, load_pose_dataset, load_scene, model_hash, physical_joint_limits

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PRED = ROOT / "predictions"
DATA = ROOT.parent / "motion_field_fk_cnf_20261203" / "data" / "pose_dataset_eval.npz"
KEYS = (
    "continuous_ik_seed211", "anchor_ik_seed211", "anchor_ik_multi_seed211",
    "zero_prior_seed211", "raw_fm_seed211", "raw_fm_seed212", "raw_fm_seed213",
    "euclidean_seed211", "pcfm_seed211", "smooth_seed211", "smooth_seed212",
    "smooth_seed213", "pre_seed211", "ift_seed211",
)
CLASSIC = {"continuous_ik_seed211", "anchor_ik_seed211", "anchor_ik_multi_seed211"}
SPLINE = BSpline.design_matrix(np.linspace(0.0, 1.0, 65), KNOTS, 3).toarray()
NONANCHOR = np.ones(65, dtype=bool)
NONANCHOR[np.r_[0, POS]] = False


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def pair_rms(values):
    left, right = np.triu_indices(values.shape[1], 1)
    if not len(left):
        return np.zeros(len(values))
    distance = np.sqrt(np.sum((values[:, left] - values[:, right]) ** 2, axis=-1).mean(axis=-1))
    return distance.mean(axis=-1) * 1e3


def audit_plan(key, artifact, data, scene):
    model, site, elbow_id = scene
    n = len(data["q_test"])
    with np.load(artifact, allow_pickle=False) as archive:
        stored = archive["q"]
        controls = archive["controls"]
        draws = int(archive["distinct_draws"]) if "distinct_draws" in archive else stored.shape[1]
        assert np.array_equal(archive["episode_id"], data["episode_test"]), key
        assert np.array_equal(archive["start_frame"], data["start_test"]), key
    assert stored.shape == (n, 1 if key in CLASSIC - {"anchor_ik_multi_seed211"} else 10, 65, 7), key
    assert draws == (1 if key in {"continuous_ik_seed211", "anchor_ik_seed211", "zero_prior_seed211"} else 10), key
    fitted = SPLINE @ controls
    fit_delta = float(np.max(np.abs(fitted - stored)))
    if key not in CLASSIC:
        assert fit_delta < 1e-10, (key, fit_delta)
    if key == "zero_prior_seed211":
        assert np.array_equal(stored, np.broadcast_to(stored[:, :1], stored.shape))
    q = stored if key in CLASSIC else fitted
    q_eff = q[:, :draws]
    assert np.isfinite(q).all(), key
    limits = physical_joint_limits(model)
    outside = (q < limits[:, 0] - 1e-9) | (q > limits[:, 1] + 1e-9)
    pos, rot, elbow = fk_full(q_eff, model, site, elbow_id)
    gap = np.linalg.norm(pos[:, :, POS] - data["p_test"][:, None, POS], axis=-1)
    rot_err = np.swapaxes(data["R_test"][:, None, POS], -1, -2) @ rot[:, :, POS]
    angle = Rotation.from_matrix(rot_err.reshape(-1, 3, 3)).magnitude().reshape(gap.shape)
    feasible = (gap.max(-1) <= 1e-6) & (angle.max(-1) <= 1e-6) & (~outside[:, :draws].any(axis=(-2, -1)))
    x = q_eff[:, :, NONANCHOR].reshape(n, draws, -1)
    y = data["q_test"][:, NONANCHOR].reshape(n, 1, -1)
    distance = np.linalg.norm(x - y, axis=-1)
    rms = distance / np.sqrt(x.shape[-1])
    left, right = np.triu_indices(draws, 1)
    es = distance.mean(axis=1) - np.linalg.norm(x[:, left] - x[:, right], axis=-1).sum(axis=1) / draws**2
    path = pair_rms(pos[:, :, NONANCHOR])
    arm = pair_rms(elbow[:, :, POS])
    result = {
        "shape": list(q.shape),
        "effective_draws": draws,
        "control_fit_max_difference_rad": fit_delta,
        "trajectory_audited": "original IK plan" if key in CLASSIC else "reconstructed from spline coefficients",
        "planned_waypoints_feasible": int(feasible.sum()),
        "planned_waypoints_denominator": int(feasible.size),
        "max_planned_pos_m": float(gap.max()),
        "max_planned_rot_rad": float(angle.max()),
        "joint_limit_violating_entries": int(outside.sum()),
        "joint_limit_violating_trajectories": int(outside.any(axis=(-1, -2)).sum()),
        "joint_min_rad": q.min(axis=(0, 1, 2)).tolist(),
        "joint_max_rad": q.max(axis=(0, 1, 2)).tolist(),
        "joint_rmse_rad_mean_marginal": float(rms.mean()),
        "joint_rmse_rad_best_of_10": float(rms.min(axis=1).mean()),
        "energy_score": float(es.mean()),
        "fk_path_divergence_rms_mm": float(path.mean()),
        "panda_link4_anchor_diversity_mm": float(arm.mean()),
        "rmse_p99_rad": float(np.quantile(rms, .99)),
        "rmse_max_rad": float(rms.max()),
        "rmse_over_1rad_count": int((rms > 1).sum()),
    }
    expected = read_json(RESULTS / f"{key}_plan_summary.json")
    for field in ("joint_rmse_rad_mean_marginal", "joint_rmse_rad_best_of_10", "energy_score",
                  "fk_path_divergence_rms_mm", "panda_link4_anchor_diversity_mm"):
        assert abs(expected[field] - result[field]) < 1e-9, (key, field, expected[field], result[field])
    if key in CLASSIC:
        result["reconstructed_spline_rmse_rad_mean"] = float(
            np.sqrt(np.mean((fitted[:, :draws, NONANCHOR] - data["q_test"][:, None, NONANCHOR])**2, axis=(-1, -2))).mean()
        )
    return result


def audit_physics(key, data):
    ledger = read_csv(RESULTS / f"{key}_physics_per_clip.csv")
    ids = np.asarray([int(row["clip"]) for row in ledger])
    assert len(ledger) == 100 and np.array_equal(ids, data["physics_test_indices"][:100]), key
    episodes = np.asarray([int(row["episode_id"]) for row in ledger])
    assert len(np.unique(episodes)) == 100 and np.array_equal(episodes, data["episode_test"][ids]), key
    expected = read_json(RESULTS / f"{key}_physics_summary.json")
    success = np.asarray([row["exec_ok"] == "True" for row in ledger])
    err_pos = np.asarray([float(row["exec_pos_err_mm_max"]) for row in ledger])
    err_rot = np.asarray([float(row["exec_rot_err_deg_max"]) for row in ledger])
    satur = np.asarray([float(row["torque_sat_pct"]) for row in ledger])
    accel = np.asarray([float(row["acc_peak_rad_s2"]) for row in ledger])
    finite = np.asarray([row["finite"] == "True" for row in ledger])
    limits = np.asarray([int(row["joint_limit_violations"]) for row in ledger])
    clean = np.asarray([not any(json.loads(row["warnings"]).values()) for row in ledger])
    np.testing.assert_array_equal(success, finite & clean & (limits == 0) & (err_pos <= 10) & (err_rot <= 5))
    data_out = {
        "n_indices": len(ledger), "unique_episodes": len(np.unique(episodes)), "exec_ok": int(success.sum()),
        "exec_pos_err_mm_max_mean": float(err_pos.mean()), "exec_rot_err_deg_max_mean": float(err_rot.mean()),
        "torque_sat_pct_mean": float(satur.mean()), "torque_sat_pct_median": float(np.median(satur)),
        "acc_peak_rad_s2_mean": float(accel.mean()), "acc_peak_rad_s2_median": float(np.median(accel)),
        "query_modes": {q: sum(row["query_mode"] == q for row in ledger) for q in sorted({row["query_mode"] for row in ledger})},
        "max_input_spline_grid_difference_rad": max(float(row["trajectory_grid_mismatch_max"]) for row in ledger),
    }
    for field in ("exec_ok", "exec_pos_err_mm_max_mean", "exec_rot_err_deg_max_mean", "torque_sat_pct_mean", "acc_peak_rad_s2_mean"):
        assert abs(expected[field] - data_out[field]) < 1e-8, (key, field, expected[field], data_out[field])
    return data_out


def main():
    data = load_pose_dataset(DATA)
    scene = load_scene()
    out = {
        "benchmark": "DROID_65x7_FK4_6D",
        "protocol": str(ROOT / "PLAN.md"),
        "finished_utc": None,
        "dataset": str(DATA),
        "scene_sha256": model_hash(),
        "n_test_clips": len(data["q_test"]),
        "n_test_episodes": len(np.unique(data["episode_test"])),
        "n_physics_episodes": 100,
        "selected_lambda": read_json(RESULTS / "lambda_selection.json")["selected_lambda"],
        "samples_checked_per_h2_seed": 3310,
        "bootstrap_n": 10000,
        "separate_rollout_replay": {},
        "paired_ci": "results/paired_episode_ci.json",
        "methods": {},
        "pending": list(KEYS),
        "status": "running",
    }
    rows = out["methods"]
    deadline = time.monotonic() + 1800
    while len(rows) < len(KEYS):
        for key in KEYS:
            if key in rows or not all((RESULTS / f"{key}_{suffix}").exists()
                                      for suffix in ("plan_summary.json", "physics_summary.json", "physics_per_clip.csv")):
                continue
            print(f"Audit {key}", flush=True)
            rows[key] = {
                "plan": audit_plan(key, PRED / f"{key}.npz", data, scene),
                "physics": audit_physics(key, data),
            }
        out["pending"] = [key for key in KEYS if key not in rows]
        if len(rows) == len(KEYS):
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(out["pending"])
        time.sleep(15)
    paired_path = RESULTS / "paired_episode_ci.json"
    while not paired_path.exists() or not read_json(paired_path).get("comparisons"):
        if time.monotonic() >= deadline:
            raise TimeoutError(paired_path)
        time.sleep(10)
    while not all((RESULTS / f"{key}_audit.json").exists() for key in KEYS):
        if time.monotonic() >= deadline:
            raise TimeoutError("awaiting independent rollout replays")
        time.sleep(10)
    paired = read_json(paired_path)
    assert paired["status"] == "complete" and paired["bootstrap"]["n_resamples"] == 10000
    assert all(item["plan"]["n_common_aligned_keys"] == 331
               and item["physics_100"]["n_common_aligned_keys"] == 100
               for item in paired["comparisons"])
    out["paired_comparisons"] = paired["comparisons"]
    out["seed_stability"] = paired["seed_stability"]
    for key in KEYS:
        replay = read_json(RESULTS / f"{key}_audit.json")
        summary = replay["reproduced_phys_summary"]
        assert replay["episode_id_match"] and replay["start_frame_match"], key
        assert summary["n_indices"] == 100 and summary["exec_ok"] == rows[key]["physics"]["exec_ok"], key
        for field in ("exec_pos_err_mm_max_mean", "exec_rot_err_deg_max_mean",
                      "torque_sat_pct_mean", "acc_peak_rad_s2_mean"):
            assert np.isclose(summary[field], rows[key]["physics"][field], rtol=0, atol=1e-9), (key, field)
        out["separate_rollout_replay"][key] = replay
    out["independent_physics_replay_verified_arms"] = len(KEYS)
    out["independent_physics_replay_verified_episodes"] = len(KEYS) * 100
    out["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out["status"] = "complete"
    target = RESULTS / "audited_summary.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    tmp.replace(target)
    print(f"Verified {len(rows)} arms, {len(data['q_test'])} test clips × 100 fixed physical episodes per arm.", flush=True)


if __name__ == "__main__":
    main()

