"""Experiment A2-1: Franka H1 vs H2 weight sweep (Pareto frontier) and spectral audit.

Reuses frozen raw FM proposals (raw_fm_seed{211,212,213}.npz) with zero FM retraining.
Runs identical BoundedSmoothSolver (derivative order 2 for H2, 1 for H1)
and exact MuJoCo 2.3.7 500 Hz physics rollouts across all 100 episodes x 10 draws.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
DEC12 = HERE.parent.parent / "dec12"
CONFIRM = DEC12 / "confirm"
PHASE4 = DEC12 / "phase4"
from franka_paths import FULL as SOURCE
sys.path[:0] = [str(CONFIRM), str(PHASE4)]

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import mujoco as mj  # noqa: E402
import project_smooth as h2_mod  # noqa: E402
import replay as r  # noqa: E402
from stats4 import paired  # noqa: E402

assert mj.__version__ == "2.3.7"

PYTHON = sys.executable
NPZ_DIR = HERE / "pareto_npz"
NPZ_DIR.mkdir(parents=True, exist_ok=True)
CSV_DIR = HERE / "pareto_csv"
CSV_DIR.mkdir(parents=True, exist_ok=True)

DATASET_PATH = str(SOURCE / "data/pose_dataset_eval.npz")

# Weight sweep on seed 211
H2_LAMS = (0.005, 0.01, 0.03, 0.10, 0.30, 1.00)
H1_LAMS = (0.10, 0.30, 0.60, 1.00, 2.00, 4.00, 8.00, 15.202306579, 30.0)


def spectral_audit() -> dict:
    """Compute exact eigenvalue spectra of D1^T Q D1 and D2^T Q D2 on the 23 free spline controls."""
    _, _, _, d1, w1 = h2_mod.build_bspline_mats(1)
    _, _, _, d2, w2 = h2_mod.build_bspline_mats()
    H1 = d1.T @ (d1 * w1[:, None])
    H2 = d2.T @ (d2 * w2[:, None])
    e1 = np.linalg.eigvalsh(H1)
    e2 = np.linalg.eigvalsh(H2)
    tr1 = float(np.trace(H1))
    tr2 = float(np.trace(H2))
    lam1_trace = 0.10 * tr2 / tr1
    # Ratio of eigenvalues under trace-matched weights: (lam1_trace * e1_k) / (0.10 * e2_k)
    # Also compute Rayleigh quotients of H1 on H2's eigenvectors (ordered low -> high frequency)
    vals2, vecs2 = np.linalg.eigh(H2)
    rq_h1_on_h2modes = np.einsum("ij,jk,ik->i", vecs2.T, H1, vecs2.T)
    ratio_on_h2modes = (lam1_trace * rq_h1_on_h2modes) / (0.10 * vals2)
    return {
        "trace_H1": tr1,
        "trace_H2": tr2,
        "trace_matched_lam1_for_lam2_0p10": lam1_trace,
        "eig_H1_asc": e1.tolist(),
        "eig_H2_asc": e2.tolist(),
        "h1_over_h2_penalty_ratio_on_h2_modes_low_to_high": ratio_on_h2modes.tolist(),
        "lowest_5_modes_ratio": ratio_on_h2modes[:5].tolist(),
        "highest_5_modes_ratio": ratio_on_h2modes[-5:].tolist(),
    }


def project_arm(kind: str, lam: float, seed: int, arm_id: str) -> Path:
    """Project raw_fm_seed{seed}.npz or reuse identical archived projection."""
    # Exact reuse where already computed with identical script & parameters
    if seed == 211:
        if kind == "euclid":
            return SOURCE / "predictions/euclidean_seed211.npz"
        if kind == "h2" and abs(lam - 0.10) < 1e-12:
            return SOURCE / "predictions/smooth_seed211.npz"
        if kind == "h1" and abs(lam - 0.10) < 1e-12:
            return CONFIRM / "velocity.npz"
        if kind == "h1" and abs(lam - 15.202306579) < 1e-6:
            return CONFIRM / "matched.npz"
    elif kind == "h2" and abs(lam - 0.10) < 1e-12:
        return SOURCE / f"predictions/smooth_seed{seed}.npz"

    out = NPZ_DIR / f"{arm_id}.npz"
    if out.exists():
        return out

    script = h2_mod.__file__
    raw_path = str(SOURCE / f"predictions/raw_fm_seed{seed}.npz")
    log_path = str(NPZ_DIR / f"{arm_id}.log")
    env = os.environ.copy()
    env.update(
        {
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
    )
    cmd = [
        PYTHON,
        script,
        "project",
        "--derivative-order",
        "2" if kind == "h2" else "1",
        "--raw",
        raw_path,
        "--split",
        "test",
        "--lam",
        f"{lam:.12g}",
        "--prior-mode",
        "raw",
        "--method",
        arm_id,
        "--seed",
        str(seed),
        "--workers",
        "10",
        "--out",
        str(out),
        "--log",
        log_path,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError(
            f"Projection failed for {arm_id} (rc={proc.returncode}): {proc.stderr[-2000:]}"
        )
    print(f"projected {arm_id} in {time.perf_counter()-t0:.1f}s", flush=True)
    return out


def compute_all_draw_spread(traj_path: Path, clips: np.ndarray, model, site, link4) -> dict:
    """Compute all-draw pairwise RMS EE & elbow path spread (mm) across the 100 clips."""
    traj = r.load_npz(traj_path)
    q = np.asarray(traj["q"], dtype=np.float64)  # (331, 10, 65, 7)
    eval_mask = r.src_eval.EVAL_MASK
    ee_per_clip = np.zeros(len(clips), dtype=np.float64)
    el_per_clip = np.zeros(len(clips), dtype=np.float64)
    tri = np.triu_indices(q.shape[1], k=1)
    for idx, c in enumerate(clips):
        D = q.shape[1]
        ee_paths = np.empty((D, int(eval_mask.sum()), 3), dtype=np.float64)
        el_paths = np.empty((D, int(eval_mask.sum()), 3), dtype=np.float64)
        for d_i in range(D):
            pos, _, el = r.src_common.fk_full(q[c, d_i], model, site, link4)
            ee_paths[d_i] = pos[eval_mask]
            el_paths[d_i] = el[eval_mask]
        ee_d = np.sqrt(np.square(ee_paths[:, None] - ee_paths[None, :]).sum(-1).mean(-1))
        el_d = np.sqrt(np.square(el_paths[:, None] - el_paths[None, :]).sum(-1).mean(-1))
        ee_per_clip[idx] = float(ee_d[tri].mean() * 1000.0)
        el_per_clip[idx] = float(el_d[tri].mean() * 1000.0)
    return {
        "ee_all_mm": float(ee_per_clip.mean()),
        "elbow_all_mm": float(el_per_clip.mean()),
        "ee_all_per_clip": ee_per_clip,
        "elbow_all_per_clip": el_per_clip,
    }


def evaluate_arm(
    arm_id: str,
    kind: str,
    lam: float,
    seed: int,
    clips: np.ndarray,
    data: dict,
    model,
    site,
    link4,
    pool: ProcessPoolExecutor,
) -> tuple[dict, list[dict], Path]:
    npz_path = project_arm(kind, lam, seed, arm_id)
    csv_path = CSV_DIR / f"{arm_id}.csv"
    if csv_path.exists():
        with csv_path.open() as fh:
            rows = list(csv.DictReader(fh))
        for row in rows:
            row["exec_ok"] = row["exec_ok"] in ("True", "1", True)
            row["available"] = row["available"] in ("True", "1", True)
            row["clip"] = int(row["clip"])
            row["draw"] = int(row["draw"])
    else:
        tasks = [(arm_id, seed, str(npz_path), int(c), d_i) for c in clips for d_i in range(10)]
        t0 = time.perf_counter()
        rows = list(pool.map(r._eval_one, tasks, chunksize=5))
        with csv_path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(
            f"replayed {arm_id}: {sum(bool(x['exec_ok']) for x in rows)}/1000 in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    # Planning summary & fallback audit
    traj = r.load_npz(npz_path)
    plan_sum = r.compute_planning_metrics(traj, data, model, site, link4)
    report_path = npz_path.with_suffix(".report.json")
    n_fallbacks = None
    n_ok_plans = None
    if report_path.exists():
        rep = json.loads(report_path.read_text())
        n_fallbacks = rep.get("fallbacks", rep.get("fallback_count"))
        n_ok_plans = rep.get("ok_count", rep.get("ok"))

    # Execution summary
    exec_sum = r.summarize_arm(rows, arm_id)
    sat_vals = [
        float(x["torque_sat_pct"])
        for x in rows
        if x.get("torque_sat_pct") not in ("", None) and np.isfinite(float(x["torque_sat_pct"]))
    ]
    med_sat = float(np.median(sat_vals)) if sat_vals else float("nan")

    # Passing-draw diversity (conditional on own exec_ok)
    div_pass = r.compute_diversity(rows, npz_path, data, model, site, link4)
    pass_ee = [x["ee_path_rms_mm"] for x in div_pass["per_clip"] if x["n_success_draws"] >= 2]
    pass_el = [x["elbow_path_rms_mm"] for x in div_pass["per_clip"] if x["n_success_draws"] >= 2]

    # All-draw diversity (unconditional on execution success — zero selection bias!)
    all_div = compute_all_draw_spread(npz_path, clips, model, site, link4)

    # Per-clip execution rate (100,) for paired episode bootstrap
    by_clip = {}
    for row in rows:
        by_clip.setdefault(int(row["clip"]), []).append(bool(row["exec_ok"]))
    clip_exec = np.array([np.mean(by_clip[int(c)]) for c in clips], dtype=np.float64)

    rec = {
        "arm_id": arm_id,
        "kind": kind,
        "lam": float(lam),
        "seed": int(seed),
        "npz_path": str(npz_path),
        "plan_ok": int(plan_sum["plan_ok_samples_all_draws"]),
        "plan_total": int(plan_sum["denominator_samples_all_draws"]),
        "plan_fallbacks": n_fallbacks,
        "plan_rmse_rad": float(plan_sum["joint_rmse_rad_mean_marginal"]),
        "plan_es": float(plan_sum["energy_score"]),
        "plan_ee_div_all331_mm": float(plan_sum.get("fk_path_divergence_rms_mm", float("nan"))),
        "plan_elbow_div_all331_mm": float(plan_sum.get("panda_link4_anchor_diversity_mm", float("nan"))),
        "plan_pos_err_mm_max_mean": float(plan_sum["plan_pos_err_mm_max_mean"]),
        "plan_rot_err_deg_max_mean": float(plan_sum["plan_rot_err_deg_max_mean"]),
        "exec_ok_1000": int(exec_sum["marginal_all10"]["exec_ok"]),
        "exec_rate_pct": float(exec_sum["marginal_all10"]["exec_success_rate"] * 100.0),
        "exec_draw0_100": int(exec_sum["draw0"]["exec_ok"]),
        "exec_any_100": int(exec_sum["by_draw_any_success"]["n_clips_with_any_success"]),
        "exec_ge2_100": int(exec_sum["at_least_2_successes"]["n_clips_with_at_least_2_successes"]),
        "torque_sat_median_pct": med_sat,
        "all100_ee_spread_mm": all_div["ee_all_mm"],
        "all100_elbow_spread_mm": all_div["elbow_all_mm"],
        "pass_ee_spread_mm": float(np.mean(pass_ee)) if pass_ee else float("nan"),
        "pass_elbow_spread_mm": float(np.mean(pass_el)) if pass_el else float("nan"),
        "pass_ge2_episodes": len(pass_ee),
        "_clip_exec": clip_exec,
        "_all_ee_per_clip": all_div["ee_all_per_clip"],
    }
    print(
        f"  {arm_id:18s}: exec={rec['exec_ok_1000']:4d}/1000 (d0={rec['exec_draw0_100']:2d}) "
        f"RMSE={rec['plan_rmse_rad']:.4f} sat={med_sat:5.1f}% "
        f"allEE={rec['all100_ee_spread_mm']:5.2f}mm passEE={rec['pass_ee_spread_mm']:5.2f}mm ({rec['pass_ge2_episodes']} ep)",
        flush=True,
    )
    return rec, rows, npz_path


def joint_comparison(rows_a, path_a, rows_b, path_b, data, model, site, link4) -> dict:
    """Compare two arms on identical, jointly successful draw IDs + paired execution rate."""
    ok_a = {(int(x["clip"]), int(x["draw"])) for x in rows_a if bool(x["exec_ok"])}
    ok_b = {(int(x["clip"]), int(x["draw"])) for x in rows_b if bool(x["exec_ok"])}
    shared = ok_a & ok_b
    shared_rows = [dict(x, exec_ok=((int(x["clip"]), int(x["draw"])) in shared)) for x in rows_a]
    div_a = r.compute_diversity(shared_rows, path_a, data, model, site, link4)
    div_b = r.compute_diversity(shared_rows, path_b, data, model, site, link4)
    arr_a = np.array(
        [[x["ee_path_rms_mm"], x["elbow_path_rms_mm"]] for x in div_a["per_clip"] if x["n_success_draws"] >= 2]
    )
    arr_b = np.array(
        [[x["ee_path_rms_mm"], x["elbow_path_rms_mm"]] for x in div_b["per_clip"] if x["n_success_draws"] >= 2]
    )
    assert len(arr_a) == len(arr_b)
    # Paired execution diff per episode
    clips = sorted({int(x["clip"]) for x in rows_a})
    ex_a = np.array([np.mean([(c, d) in ok_a for d in range(10)]) for c in clips])
    ex_b = np.array([np.mean([(c, d) in ok_b for d in range(10)]) for c in clips])
    out = {
        "shared_draws": len(shared),
        "eligible_episodes": int(len(arr_a)),
        "exec_diff_b_minus_a_pct": {
            k: (v * 100.0 if isinstance(v, float) else [x * 100.0 for x in v] if isinstance(v, list) else v)
            for k, v in paired(ex_b - ex_a).items()
        },
    }
    if len(arr_a) > 0:
        out["a_ee_mm"] = float(arr_a[:, 0].mean())
        out["b_ee_mm"] = float(arr_b[:, 0].mean())
        out["a_elbow_mm"] = float(arr_a[:, 1].mean())
        out["b_elbow_mm"] = float(arr_b[:, 1].mean())
        out["ee_ratio_b_over_a"] = float(arr_b[:, 0].mean() / max(arr_a[:, 0].mean(), 1e-12))
        out["ee_diff_b_minus_a_mm"] = paired(arr_b[:, 0] - arr_a[:, 0])
        out["elbow_diff_b_minus_a_mm"] = paired(arr_b[:, 1] - arr_a[:, 1])
    return out


def main():
    t0 = time.perf_counter()
    spec = spectral_audit()
    print(
        f"Spectral audit: trace-matched lam1={spec['trace_matched_lam1_for_lam2_0p10']:.4f} | "
        f"H1/H2 ratio on lowest 5 modes={[round(x, 1) for x in spec['lowest_5_modes_ratio']]} | "
        f"highest 5 modes={[round(x, 2) for x in spec['highest_5_modes_ratio']]}",
        flush=True,
    )

    data = r.src_common.load_pose_dataset(DATASET_PATH)
    clips = np.asarray(data["physics_test_indices"][:100], dtype=int)
    model, site, link4 = r.src_common.load_scene()

    sweep_spec = [("euclid_s211", "euclid", 0.0, 211)]
    for lam in H2_LAMS:
        sweep_spec.append((f"h2_{lam:g}_s211", "h2", lam, 211))
    for lam in H1_LAMS:
        tag = "15p2" if abs(lam - 15.202306579) < 1e-4 else f"{lam:g}"
        sweep_spec.append((f"h1_{tag}_s211", "h1", lam, 211))

    records = {}
    rows_map = {}
    path_map = {}

    with ProcessPoolExecutor(
        max_workers=12, initializer=r._worker_init, initargs=(DATASET_PATH,)
    ) as pool:
        for arm_id, kind, lam, seed in sweep_spec:
            rec, rows, npz_p = evaluate_arm(
                arm_id, kind, lam, seed, clips, data, model, site, link4, pool
            )
            records[arm_id] = rec
            rows_map[arm_id] = rows
            path_map[arm_id] = npz_p

        # Verify exact reproduction of archived anchor points!
        assert records["euclid_s211"]["exec_ok_1000"] == 153, records["euclid_s211"]["exec_ok_1000"]
        assert records["h2_0.1_s211"]["exec_ok_1000"] == 882, records["h2_0.1_s211"]["exec_ok_1000"]
        assert records["h1_0.1_s211"]["exec_ok_1000"] == 435, records["h1_0.1_s211"]["exec_ok_1000"]
        assert records["h1_15p2_s211"]["exec_ok_1000"] == 891, records["h1_15p2_s211"]["exec_ok_1000"]
        print("VERIFIED exact match on all 4 archived seed-211 anchor points (153, 882, 435, 891)!", flush=True)

        # Pair every H1 point against H2(0.10) on jointly successful draws
        ref_id = "h2_0.1_s211"
        joint_vs_h2_01 = {}
        for arm_id, kind, lam, _ in sweep_spec:
            if kind == "h1":
                jc = joint_comparison(
                    rows_map[arm_id],
                    path_map[arm_id],
                    rows_map[ref_id],
                    path_map[ref_id],
                    data,
                    model,
                    site,
                    link4,
                )
                joint_vs_h2_01[arm_id] = jc
                print(
                    f"  Joint {arm_id:14s} vs H2(0.1): exec_diff={jc['exec_diff_b_minus_a_pct']['mean']:+5.2f}pt "
                    f"shared={jc['shared_draws']:3d} ({jc['eligible_episodes']:2d}ep) "
                    f"H1={jc.get('a_ee_mm', float('nan')):5.2f}mm vs H2={jc.get('b_ee_mm', float('nan')):5.2f}mm "
                    f"(ratio={jc.get('ee_ratio_b_over_a', float('nan')):.2f}x)",
                    flush=True,
                )

        # Choose execution-matched smallest H1 weight (within 2pp of H2(0.10)=88.2%, else max exec H1)
        h1_candidates = [
            (records[aid]["lam"], aid, records[aid]["exec_ok_1000"])
            for aid, kind, _, _ in sweep_spec
            if kind == "h1"
        ]
        qualifying = [c for c in h1_candidates if c[2] >= records[ref_id]["exec_ok_1000"] - 20]
        if qualifying:
            best_h1_lam, best_h1_id, _ = min(qualifying, key=lambda c: c[0])
        else:
            best_h1_lam, best_h1_id, _ = max(h1_candidates, key=lambda c: (c[2], -c[0]))
        print(f"Selected execution-matched H1 weight for multi-seed check: {best_h1_id} (lam={best_h1_lam})", flush=True)

        # Multi-seed confirmation on seeds 212 and 213 for H1(best_h1_lam) vs H2(0.10)
        multiseed = {
            "selected_h1_lam": float(best_h1_lam),
            "selected_h1_id_s211": best_h1_id,
            "seeds": {
                "211": {
                    "h1_exec_1000": records[best_h1_id]["exec_ok_1000"],
                    "h2_exec_1000": records[ref_id]["exec_ok_1000"],
                    "h1_all_ee_mm": records[best_h1_id]["all100_ee_spread_mm"],
                    "h2_all_ee_mm": records[ref_id]["all100_ee_spread_mm"],
                    "joint": joint_vs_h2_01[best_h1_id],
                }
            },
        }
        for s in (212, 213):
            h2_s_id = f"h2_0.1_s{s}"
            h1_s_id = f"h1_match_{best_h1_lam:g}_s{s}"
            rec_h2, rows_h2, p_h2 = evaluate_arm(
                h2_s_id, "h2", 0.10, s, clips, data, model, site, link4, pool
            )
            rec_h1, rows_h1, p_h1 = evaluate_arm(
                h1_s_id, "h1", best_h1_lam, s, clips, data, model, site, link4, pool
            )
            records[h2_s_id] = rec_h2
            records[h1_s_id] = rec_h1
            jc_s = joint_comparison(rows_h1, p_h1, rows_h2, p_h2, data, model, site, link4)
            multiseed["seeds"][str(s)] = {
                "h1_exec_1000": rec_h1["exec_ok_1000"],
                "h2_exec_1000": rec_h2["exec_ok_1000"],
                "h1_all_ee_mm": rec_h1["all100_ee_spread_mm"],
                "h2_all_ee_mm": rec_h2["all100_ee_spread_mm"],
                "joint": jc_s,
            }

    # Strip internal numpy arrays before JSON dump
    clean_records = {
        k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
        for k, v in records.items()
    }
    np.savez(
        HERE / "franka_pareto.npz",
        clips=clips,
        **{f"exec_{k}": v["_clip_exec"] for k, v in records.items()},
        **{f"allee_{k}": v["_all_ee_per_clip"] for k, v in records.items()},
    )
    out = {
        "spectral_audit": spec,
        "seed211_sweep_order": [x[0] for x in sweep_spec],
        "arms": clean_records,
        "joint_h1_vs_h2_0p10_s211": joint_vs_h2_01,
        "multiseed_exec_matched": multiseed,
        "elapsed_sec": time.perf_counter() - t0,
    }
    (HERE / "franka_pareto.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    print(f"Done franka_pareto in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
