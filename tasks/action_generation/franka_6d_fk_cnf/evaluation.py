"""Independent evaluation for full EE FK protocol.

Computes planning metrics from saved predictions using independent MuJoCo FK,
energy score, joint RMSEs, FK path divergence, panda_link4 anchor diversity,
physics rollout metrics, and episode-cluster bootstrap. All failures stay in
the denominator.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'motion_field_fk_cnf_20261203'
import sys
if str(OLD) not in sys.path:
    sys.path.insert(0, str(OLD))

from eval_common import (  # noqa: E402
    DT, DURATION, POS, ROOT as OLD_ROOT, TORQUE_LIMITS,
    fk_full, load_pose_dataset, load_scene, model_hash, physical_joint_limits,
    query_trajectory, rotation_error, spline_value,
)
from mujoco_eval import rollout as raw_rollout  # noqa: E402

PLAN_POS_TOL_M = 1e-6
PLAN_ROT_TOL_RAD = 1e-6
EXEC_POS_TOL_M = 0.010
EXEC_ROT_TOL_RAD = math.radians(5.0)
BOOT_N = 10000
BOOT_SEED = 20261203

# Final evaluation excludes these raw/intermediate inputs.
EXCLUDED_METHOD_PREFIXES = ('raw_val', 'raw_pcfm', 'raw_pre', 'raw_ift')
# Trajectory error/diversity exclude frame 0 and anchor frames.
EVAL_MASK = np.ones(65, dtype=bool)
EVAL_MASK[0] = False
EVAL_MASK[POS] = False
EVAL_FRAMES = np.where(EVAL_MASK)[0]


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def is_excluded_method(method: str) -> bool:
    return any(method == p or method.startswith(p + '_') or method.startswith(p) for p in EXCLUDED_METHOD_PREFIXES)


def discover(pred_dir, include_excluded=False):
    out = []
    for p in sorted(Path(pred_dir).glob('*.npz')):
        m = re.match(r'(.+)_seed(\d+)\.npz$', p.name)
        if not m:
            continue
        method, seed = m.group(1), int(m.group(2))
        if not include_excluded and is_excluded_method(method):
            continue
        out.append((p, method, seed))
    return out


def effective_draw_count(traj: dict, q: np.ndarray) -> int:
    """Return number of semantically distinct draws; do not replicate deterministic draws."""
    if 'distinct_draws' in traj:
        v = traj['distinct_draws']
        n = int(np.asarray(v).reshape(-1)[0])
        return max(1, min(n, q.shape[1]))
    return int(q.shape[1])


def rms(x, axis=None):
    return float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=np.float64)), axis=axis)))


def energy_score_draws(q_draws, truth_q, mask=None):
    """Empirical Energy Score over effective draws.

    Uses 1/K^2 pair correction including self-zeros:
      ES = (1/K) sum_i ||x_i-y|| - 1/(2*K^2) sum_i sum_j ||x_i-x_j||
    This is consistent for K==1 (returns ||x-y||, diversity term 0).
    """
    mask = EVAL_MASK if mask is None else mask
    x = np.asarray(q_draws[:, mask], dtype=np.float64).reshape(len(q_draws), -1)
    y = np.asarray(truth_q[mask], dtype=np.float64).reshape(-1)
    K = x.shape[0]
    if K == 0:
        return float('nan')
    d_xy = float(np.mean([np.linalg.norm(x[i] - y) for i in range(K)]))
    pair_sum = 0.0
    for i in range(K):
        for j in range(K):
            if i == j:
                continue
            pair_sum += float(np.linalg.norm(x[i] - x[j]))
    es = d_xy - pair_sum / (2.0 * K * K)
    return float(es)


def joint_limit_violations(q, limits):
    q = np.asarray(q, dtype=np.float64)
    return int(np.sum((q < limits[:, 0] - 1e-9) | (q > limits[:, 1] + 1e-9)))


def max_abs_finite(x):
    a = np.asarray(x, dtype=np.float64)
    m = np.isfinite(a)
    if not m.any():
        return float('nan')
    return float(np.max(np.abs(a[m])))


def compute_fk(q, model, site, link4):
    pos, rot, elbow = fk_full(q.reshape(-1, 7), model, site, link4)
    shape = q.shape[:-1]
    return pos.reshape(*shape, 3), rot.reshape(*shape, 3, 3), elbow.reshape(*shape, 3)


def plan_clip_metrics(q, qdot, truth_q, p_tgt, R_tgt, model, site, link4, n_eff=None):
    limits = physical_joint_limits(model)
    q = np.asarray(q, dtype=np.float64)
    n_draw, T, J = q.shape
    assert (T, J) == (65, 7)
    n_eff = int(n_draw if n_eff is None else max(1, min(int(n_eff), n_draw)))
    q_eff = q[:n_eff]

    finite_all = bool(np.isfinite(q).all() and (qdot is None or np.isfinite(qdot).all()))
    ee_all, ee_rot_all, elbow_all = compute_fk(q, model, site, link4)
    ee_eff, ee_rot_eff, elbow_eff = ee_all[:n_eff], ee_rot_all[:n_eff], elbow_all[:n_eff]

    pos_err = np.linalg.norm(ee_all[:, POS] - p_tgt[POS][None], axis=-1)  # (D,4)
    rot_err = np.zeros((n_draw, 4), dtype=np.float64)
    for d in range(n_draw):
        for k, f in enumerate(POS):
            rot_err[d, k] = rotation_error(ee_rot_all[d, f], R_tgt[f])
    viol = joint_limit_violations(q, limits)

    mask = EVAL_MASK  # excludes frame 0 and anchors
    per_draw_joint_rmse = np.array([rms(q[d, mask] - truth_q[mask]) for d in range(n_draw)])
    per_draw_joint_rmse_eff = per_draw_joint_rmse[:n_eff]

    mean_traj = q_eff.mean(axis=0)
    mean_vs_gt_rmse = rms(mean_traj[mask] - truth_q[mask])
    mean_marginal_rmse = float(per_draw_joint_rmse_eff.mean())
    best_of_10 = float(per_draw_joint_rmse_eff.min())

    # FK path divergence RMS (mm): pairwise over effective draws, RMS over 3-vectors
    # on non-anchor, non-frame0 frames.
    pairwise_path = []
    for i in range(n_eff):
        for j in range(i):
            diff = ee_eff[i][mask] - ee_eff[j][mask]  # (F,3)
            pairwise_path.append(float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))) * 1000.0))
    fk_path_divergence_rms_mm = float(np.mean(pairwise_path)) if pairwise_path else 0.0

    # panda_link4 anchor diversity RMS (mm): pairwise over effective draws at anchor frames.
    anchor_pair = []
    for i in range(n_eff):
        for j in range(i):
            dists = [float(np.linalg.norm(elbow_eff[i, f] - elbow_eff[j, f])) for f in POS]
            anchor_pair.append(float(np.sqrt(np.mean(np.square(dists))) * 1000.0))
    link4_anchor_diversity_mm = float(np.mean(anchor_pair)) if anchor_pair else 0.0

    plan_ok_per_draw = (np.max(pos_err, axis=1) <= PLAN_POS_TOL_M) & (np.max(rot_err, axis=1) <= PLAN_ROT_TOL_RAD)
    draw_viol = np.array([joint_limit_violations(q[d], limits) for d in range(n_draw)])
    plan_ok_per_draw = plan_ok_per_draw & (draw_viol == 0) & np.isfinite(per_draw_joint_rmse)

    plan_ok_per_draw_eff = plan_ok_per_draw[:n_eff]
    eligible_mask = plan_ok_per_draw & np.isfinite(per_draw_joint_rmse)
    eligible_mask_eff = eligible_mask[:n_eff]

    es = energy_score_draws(q_eff, truth_q, mask=mask)

    return {
        'n_draws': int(n_draw),
        'n_samples': int(n_draw),
        'n_effective_draws': int(n_eff),
        'n_effective_samples': int(n_eff),
        'finite': finite_all,
        'plan_ok_any': bool(plan_ok_per_draw.any()),
        'plan_ok_all': bool(plan_ok_per_draw.all()),
        'plan_ok_draw0': bool(plan_ok_per_draw[0]),
        'plan_ok_count': int(plan_ok_per_draw.sum()),
        'plan_ok_count_effective': int(plan_ok_per_draw_eff.sum()),
        'eligible_pose_limit_count': int(eligible_mask.sum()),
        'eligible_pose_limit_count_effective': int(eligible_mask_eff.sum()),
        'plan_pos_err_mm_max': float(pos_err.max() * 1000),
        'plan_pos_err_mm_mean': float(pos_err.mean() * 1000),
        'plan_pos_err_mm_p95': float(np.percentile(pos_err, 95) * 1000),
        'plan_rot_err_deg_max': float(np.rad2deg(rot_err.max())),
        'plan_rot_err_deg_mean': float(np.rad2deg(rot_err.mean())),
        'plan_rot_err_deg_p95': float(np.rad2deg(np.percentile(rot_err, 95))),
        'joint_limit_violations': int(viol),
        'joint_rmse_rad_mean_marginal': mean_marginal_rmse,
        'joint_rmse_rad_best_of_10': best_of_10,
        'joint_rmse_rad_mean_vs_gt': mean_vs_gt_rmse,
        'energy_score': float(es),
        'fk_path_divergence_rms_mm': fk_path_divergence_rms_mm,
        'panda_link4_anchor_diversity_mm': link4_anchor_diversity_mm,
        'per_draw_joint_rmse_rad': per_draw_joint_rmse.tolist(),
        'per_draw_plan_ok': plan_ok_per_draw.astype(bool).tolist(),
        'per_draw_eligible_pose_limit': eligible_mask.astype(bool).tolist(),
        'distinct_draws': int(n_eff),
    }


def physics_clip(traj, clip, data, model, site, link4):
    c = int(clip)
    q0 = np.asarray(data['q_test'][c, 0], dtype=np.float64)
    p_tgt = np.asarray(data['p_test'][c, POS], dtype=np.float64)
    R_tgt = np.asarray(data['R_test'][c, POS], dtype=np.float64)
    native_dt = 0.002
    native_ticks = np.arange(int(np.ceil(DURATION / native_dt))) * native_dt
    native_ticks = native_ticks[native_ticks <= DURATION + 1e-12]
    commands, mode, anomaly = query_trajectory(traj, c, 0, native_ticks)
    commands = np.asarray(commands, dtype=np.float64)

    # Compare actual returned trajectory used in physics against stored q at grid points.
    stored_q = np.asarray(traj['q'][c, 0], dtype=np.float64)
    grid_t = np.arange(65) * DT
    grid_cmd, grid_mode, grid_anom = query_trajectory(traj, c, 0, grid_t)
    grid_cmd = np.asarray(grid_cmd, dtype=np.float64)
    grid_mismatch_max = float(np.max(np.abs(grid_cmd - stored_q))) if np.isfinite(grid_cmd).all() else float('inf')
    has_controls = 'controls' in traj
    mismatch = bool((has_controls and mode != 'exact_spline') or (grid_mismatch_max > 1e-6) or (anomaly is not None))

    if commands.shape != (len(native_ticks), 7) or not np.isfinite(commands).all():
        return {
            'clip': c, 'episode_id': int(data['episode_test'][c]), 'available': False,
            'query_mode': str(mode), 'anomaly': str(anomaly),
            'trajectory_query_mode': str(mode),
            'trajectory_anomaly': None if anomaly is None else str(anomaly),
            'trajectory_mismatch': mismatch,
            'trajectory_grid_mismatch_max': grid_mismatch_max,
            'trajectory_has_controls': bool(has_controls),
            'error': 'non-finite or bad command shape',
            'exec_ok': False,
        }
    ref = lambda t: commands[min(int(round(float(t) / native_dt)), len(commands) - 1)]
    sample_t = np.unique(np.r_[native_ticks, POS * DT, DURATION])
    run = raw_rollout(ref, q0, np.zeros(7), sample_t, model)
    q = np.asarray(run['q'], dtype=np.float64)
    ee_pos = np.asarray(run['ee'], dtype=np.float64)
    _, ee_rot, _ = fk_full(q.reshape(-1, 7), model, site, link4)
    ee_rot = ee_rot.reshape(len(sample_t), 3, 3)
    idx = np.array([int(np.argmin(np.abs(sample_t - k * DT))) for k in POS])
    pos_err = np.array([np.linalg.norm(ee_pos[i] - p_tgt[j]) for j, i in enumerate(idx)])
    rot_err = np.array([rotation_error(ee_rot[i], R_tgt[j]) for j, i in enumerate(idx)])

    native_q = np.asarray(run['native_q'], dtype=np.float64)
    native_v = np.asarray(run['native_qdot'], dtype=np.float64)
    native_tau_full = np.asarray(run['native_torque'], dtype=np.float64)
    nt = np.asarray(run['native_t'], dtype=np.float64)
    acc = np.gradient(native_v, nt, axis=0, edge_order=2)
    jerk = np.gradient(acc, nt, axis=0, edge_order=2)
    native_tau = native_tau_full[:-1] if native_tau_full.shape[0] == native_v.shape[0] + 1 else native_tau_full[:native_v.shape[0]-1]
    if native_tau.shape[0] == 0:
        native_tau = native_tau_full
    limits = physical_joint_limits(model)
    viol = joint_limit_violations(native_q, limits)
    finite = bool(np.isfinite(q).all() and np.isfinite(native_q).all() and np.isfinite(native_tau).all())
    warnings = {k: int(v) for k, v in run.get('warning_counts', {}).items()}
    ok = bool(finite and not any(warnings.values()) and viol == 0 and
              pos_err.max() <= EXEC_POS_TOL_M and rot_err.max() <= EXEC_ROT_TOL_RAD)
    sat = float(np.mean(np.any(np.abs(native_tau) >= np.abs(TORQUE_LIMITS).max(axis=1) * (1 - 1e-6), axis=-1)) * 100) if native_tau.size else float('nan')
    return {
        'clip': c,
        'episode_id': int(data['episode_test'][c]),
        'available': True,
        'query_mode': str(mode),
        'anomaly': None if anomaly is None else str(anomaly),
        'trajectory_query_mode': str(mode),
        'trajectory_anomaly': None if anomaly is None else str(anomaly),
        'trajectory_mismatch': mismatch,
        'trajectory_grid_mismatch_max': grid_mismatch_max,
        'trajectory_has_controls': bool(has_controls),
        'finite': finite,
        'joint_limit_violations': int(viol),
        'warnings': warnings,
        'exec_ok': ok,
        'exec_pos_err_mm_max': float(pos_err.max() * 1000),
        'exec_rot_err_deg_max': float(np.rad2deg(rot_err.max())),
        'acc_rms_rad_s2': rms(acc),
        'jerk_rms_rad_s3': rms(jerk),
        'acc_peak_rad_s2': float(np.max(np.abs(acc))),
        'jerk_peak_rad_s3': float(np.max(np.abs(jerk))),
        'torque_rms_nm': rms(native_tau),
        'torque_peak_nm': float(np.max(np.abs(native_tau))) if native_tau.size else float('nan'),
        'torque_sat_pct': sat,
    }


def aggregate_clip_rows(rows):
    if not rows:
        return {}
    def arr(key):
        vals = [r.get(key, np.nan) for r in rows]
        return np.asarray(vals, dtype=np.float64)
    def mean(key):
        a = arr(key)
        m = np.isfinite(a)
        return float(a[m].mean()) if m.any() else float('nan')
    def rate(key):
        vals = [bool(r.get(key, False)) for r in rows]
        return float(np.mean(vals)) if vals else float('nan')
    n = len(rows)
    total_samples = int(np.sum([r.get('n_samples', 0) for r in rows]))
    ok_samples = int(np.sum([r.get('plan_ok_count', 0) for r in rows]))
    total_eff = int(np.sum([r.get('n_effective_samples', r.get('n_samples', 0)) for r in rows]))
    ok_eff = int(np.sum([r.get('plan_ok_count_effective', r.get('plan_ok_count', 0)) for r in rows]))
    eligible = int(np.sum([r.get('eligible_pose_limit_count', 0) for r in rows]))
    eligible_eff = int(np.sum([r.get('eligible_pose_limit_count_effective', 0) for r in rows]))

    out = {
        'n_clips': n,
        'denominator_clips': n,
        'denominator_samples_all_draws': total_samples,
        'denominator_samples_effective_draws': total_eff,
        'plan_ok_samples_all_draws': ok_samples,
        'plan_ok_samples_effective_draws': ok_eff,
        'plan_ok_sample_rate_all_draws': float(ok_samples / total_samples) if total_samples else float('nan'),
        'plan_ok_sample_rate_effective_draws': float(ok_eff / total_eff) if total_eff else float('nan'),
        'eligible_pose_limit_samples_all_draws': eligible,
        'eligible_pose_limit_samples_effective_draws': eligible_eff,
        'eligible_pose_limit_sample_rate_all_draws': float(eligible / total_samples) if total_samples else float('nan'),
        'eligible_pose_limit_sample_rate_effective_draws': float(eligible_eff / total_eff) if total_eff else float('nan'),
        'finite_rate': rate('finite'),
        'plan_ok_draw0_rate': rate('plan_ok_draw0'),
        'plan_ok_any_rate': rate('plan_ok_any'),
        'plan_ok_all_rate': rate('plan_ok_all'),
        'plan_pos_err_mm_max_mean': mean('plan_pos_err_mm_max'),
        'plan_pos_err_mm_p95_mean': mean('plan_pos_err_mm_p95'),
        'plan_rot_err_deg_max_mean': mean('plan_rot_err_deg_max'),
        'plan_rot_err_deg_p95_mean': mean('plan_rot_err_deg_p95'),
        'joint_rmse_rad_mean_marginal': mean('joint_rmse_rad_mean_marginal'),
        'joint_rmse_rad_best_of_10': mean('joint_rmse_rad_best_of_10'),
        'joint_rmse_rad_mean_vs_gt': mean('joint_rmse_rad_mean_vs_gt'),
        'energy_score': mean('energy_score'),
        'fk_path_divergence_rms_mm': mean('fk_path_divergence_rms_mm'),
        'panda_link4_anchor_diversity_mm': mean('panda_link4_anchor_diversity_mm'),
        'joint_limit_violations_total': int(np.nansum(arr('joint_limit_violations'))),
    }

    # Eligible pose+limit subset: clips where any effective draw is eligible? Or per-draw?
    # Report clip-level feasible subset based on draw0 and also eligible-draw summary.
    feasible = [r for r in rows if r.get('plan_ok_draw0', False) and r.get('finite', False)]
    out['feasible_subset'] = {
        'definition': 'draw0_plan_ok_and_finite',
        'n_clips': len(feasible),
        'denominator_clips': n,
        'rate': float(len(feasible) / n) if n else float('nan'),
        'metrics': aggregate_clip_rows_simple(feasible) if feasible else {},
    }
    eligible_clips = [r for r in rows if int(r.get('eligible_pose_limit_count_effective', 0)) > 0]
    out['eligible_pose_limit_subset'] = {
        'definition': 'at_least_one_effective_draw_pose_and_limit_ok',
        'n_clips': len(eligible_clips),
        'denominator_clips': n,
        'rate': float(len(eligible_clips) / n) if n else float('nan'),
        'metrics': aggregate_clip_rows_simple(eligible_clips) if eligible_clips else {},
    }
    return out


def aggregate_clip_rows_simple(rows):
    def mean(key):
        a = np.asarray([r.get(key, np.nan) for r in rows], dtype=np.float64)
        m = np.isfinite(a)
        return float(a[m].mean()) if m.any() else float('nan')
    return {
        'n_clips': len(rows),
        'plan_pos_err_mm_max_mean': mean('plan_pos_err_mm_max'),
        'plan_pos_err_mm_p95_mean': mean('plan_pos_err_mm_p95'),
        'plan_rot_err_deg_max_mean': mean('plan_rot_err_deg_max'),
        'joint_rmse_rad_mean_marginal': mean('joint_rmse_rad_mean_marginal'),
        'joint_rmse_rad_best_of_10': mean('joint_rmse_rad_best_of_10'),
        'joint_rmse_rad_mean_vs_gt': mean('joint_rmse_rad_mean_vs_gt'),
        'energy_score': mean('energy_score'),
        'fk_path_divergence_rms_mm': mean('fk_path_divergence_rms_mm'),
        'panda_link4_anchor_diversity_mm': mean('panda_link4_anchor_diversity_mm'),
    }


def aggregate_physics(rows):
    if not rows:
        return {}
    n = len(rows)
    avail = [r for r in rows if r.get('available', False)]
    ok = [r for r in avail if r.get('exec_ok', False)]
    def mean(rs, key):
        a = np.asarray([r.get(key, np.nan) for r in rs], dtype=np.float64)
        m = np.isfinite(a)
        return float(a[m].mean()) if m.any() else float('nan')
    return {
        'n_episodes': n,
        'denominator_episodes': n,
        'available': len(avail),
        'available_rate': float(len(avail) / n) if n else float('nan'),
        'exec_ok': len(ok),
        'exec_success_rate': float(len(ok) / n) if n else float('nan'),
        'exec_success_rate_available': float(len(ok) / len(avail)) if avail else float('nan'),
        'exec_pos_err_mm_max_mean': mean(avail, 'exec_pos_err_mm_max'),
        'exec_rot_err_deg_max_mean': mean(avail, 'exec_rot_err_deg_max'),
        'acc_rms_rad_s2_mean': mean(avail, 'acc_rms_rad_s2'),
        'acc_peak_rad_s2_mean': mean(avail, 'acc_peak_rad_s2'),
        'jerk_rms_rad_s3_mean': mean(avail, 'jerk_rms_rad_s3'),
        'jerk_peak_rad_s3_mean': mean(avail, 'jerk_peak_rad_s3'),
        'torque_rms_nm_mean': mean(avail, 'torque_rms_nm'),
        'torque_peak_nm_mean': mean(avail, 'torque_peak_nm'),
        'torque_sat_pct_mean': mean(avail, 'torque_sat_pct'),
        'feasible_subset': {
            'definition': 'exec_ok',
            'n_episodes': len(ok),
            'denominator_episodes': n,
            'rate': float(len(ok) / n) if n else float('nan'),
            'metrics': {
                'exec_pos_err_mm_max_mean': mean(ok, 'exec_pos_err_mm_max'),
                'exec_rot_err_deg_max_mean': mean(ok, 'exec_rot_err_deg_max'),
                'acc_rms_rad_s2_mean': mean(ok, 'acc_rms_rad_s2'),
                'jerk_rms_rad_s3_mean': mean(ok, 'jerk_rms_rad_s3'),
                'torque_peak_nm_mean': mean(ok, 'torque_peak_nm'),
            } if ok else {},
        },
    }


def episode_cluster_bootstrap(values, episodes, n=BOOT_N, seed=BOOT_SEED):
    values = np.asarray(values, dtype=np.float64)
    episodes = np.asarray(episodes)
    mask = np.isfinite(values)
    values = values[mask]
    episodes = episodes[mask]
    if len(values) == 0:
        return {'mean': float('nan'), 'ci95': [float('nan'), float('nan')], 'n': 0}
    uniq, inv = np.unique(episodes, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n, len(uniq)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {
        'mean': float(values.mean()),
        'ci95': [float(x) for x in np.quantile(means, [0.025, 0.975])],
        'n': int(len(values)),
        'n_episodes': int(len(uniq)),
        'resamples': int(n),
    }


def paired_episode_bootstrap_delta(a_vals, b_vals, episodes, n=BOOT_N, seed=BOOT_SEED):
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    ep = np.asarray(episodes)
    m = np.isfinite(a) & np.isfinite(b)
    d = a[m] - b[m]
    e = ep[m]
    if len(d) == 0:
        return {'mean_difference': float('nan'), 'ci95': [float('nan'), float('nan')], 'n': 0}
    uniq, inv = np.unique(e, return_inverse=True)
    sums = np.bincount(inv, weights=d)
    counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n, len(uniq)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {
        'mean_difference': float(d.mean()),
        'ci95': [float(x) for x in np.quantile(means, [0.025, 0.975])],
        'n': int(len(d)),
        'n_episodes': int(len(uniq)),
        'resamples': int(n),
    }


def evaluate_prediction(path, method, seed, data, model, site, link4, phys_indices, skip_physics=False):
    traj = load_npz(path)
    q = np.asarray(traj['q'], dtype=np.float64)
    qdot = traj.get('qdot')
    if qdot is not None:
        qdot = np.asarray(qdot, dtype=np.float64)
    n_test = len(data['q_test'])
    if q.shape[0] != n_test or q.shape[2:] != (65, 7):
        raise ValueError(f'{path}: unexpected q shape {q.shape}')
    # Allow 1 or 10 draws; distinct_draws controls semantics.
    n_eff = effective_draw_count(traj, q)
    # ID pairing check
    if 'episode_id' in traj and not np.array_equal(np.asarray(traj['episode_id']), data['episode_test']):
        raise ValueError(f'{path}: episode_id mismatch')
    if 'start_frame' in traj and not np.array_equal(np.asarray(traj['start_frame']), data['start_test']):
        raise ValueError(f'{path}: start_frame mismatch')

    clip_rows = []
    t0 = time.time()
    for c in range(n_test):
        row = plan_clip_metrics(q[c], None if qdot is None else qdot[c],
                                data['q_test'][c], data['p_test'][c], data['R_test'][c],
                                model, site, link4, n_eff=n_eff)
        row.update({
            'method': method, 'seed': int(seed), 'clip': int(c),
            'episode_id': int(data['episode_test'][c]),
            'start_frame': int(data['start_test'][c]),
        })
        clip_rows.append(row)
    plan_summary = aggregate_clip_rows(clip_rows)
    plan_summary['elapsed_s'] = time.time() - t0
    plan_summary['n_effective_draws'] = int(n_eff)
    plan_summary['n_file_draws'] = int(q.shape[1])
    plan_summary['distinct_draws'] = int(n_eff)

    phys_rows = []
    phys_summary = {}
    if not skip_physics:
        t1 = time.time()
        for c in phys_indices:
            try:
                rec = physics_clip(traj, int(c), data, model, site, link4)
            except Exception as e:
                rec = {
                    'clip': int(c), 'episode_id': int(data['episode_test'][c]),
                    'available': False, 'query_mode': 'error', 'anomaly': str(e),
                    'trajectory_query_mode': 'error',
                    'trajectory_mismatch': True,
                    'error': f'{type(e).__name__}: {e}', 'exec_ok': False,
                }
            rec.update({'method': method, 'seed': int(seed)})
            phys_rows.append(rec)
        phys_summary = aggregate_physics(phys_rows)
        phys_summary['elapsed_s'] = time.time() - t1
        phys_summary['n_indices'] = int(len(phys_indices))

    # per-sample rows (all draws in file)
    sample_rows = []
    for r in clip_rows:
        per_ok = r.get('per_draw_plan_ok', [])
        per_elig = r.get('per_draw_eligible_pose_limit', [])
        per_rmse = r.get('per_draw_joint_rmse_rad', [])
        for d in range(r.get('n_draws', 0)):
            sample_rows.append({
                'method': method, 'seed': int(seed), 'clip': r['clip'],
                'episode_id': r['episode_id'], 'start_frame': r['start_frame'],
                'draw': d,
                'is_effective_draw': bool(d < n_eff),
                'plan_ok': bool(per_ok[d]) if d < len(per_ok) else None,
                'eligible_pose_limit': bool(per_elig[d]) if d < len(per_elig) else None,
                'joint_rmse_rad': float(per_rmse[d]) if d < len(per_rmse) else float('nan'),
            })

    return {
        'clip_rows': clip_rows,
        'phys_rows': phys_rows,
        'sample_rows': sample_rows,
        'plan_summary': plan_summary,
        'phys_summary': phys_summary,
        'n_effective_draws': int(n_eff),
    }


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v, allow_nan=False) if isinstance(v, (dict, list)) else v for k, v in r.items()})


def json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def dump_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(obj), indent=2, allow_nan=False) + '\n')


def bootstrap_for_method(clip_rows, phys_rows, n=BOOT_N, seed=BOOT_SEED):
    ep_clip = np.asarray([r['episode_id'] for r in clip_rows])
    out = {}
    for key in ['joint_rmse_rad_mean_marginal', 'joint_rmse_rad_best_of_10', 'joint_rmse_rad_mean_vs_gt',
                'energy_score', 'fk_path_divergence_rms_mm', 'panda_link4_anchor_diversity_mm']:
        vals = np.asarray([r.get(key, np.nan) for r in clip_rows], dtype=np.float64)
        out[key] = episode_cluster_bootstrap(vals, ep_clip, n=n, seed=seed)
    if phys_rows:
        ep_phys = np.asarray([r['episode_id'] for r in phys_rows])
        for key in ['exec_ok', 'exec_pos_err_mm_max', 'exec_rot_err_deg_max', 'jerk_rms_rad_s3', 'acc_rms_rad_s2', 'torque_peak_nm']:
            vals = np.asarray([float(r.get(key, np.nan)) for r in phys_rows], dtype=np.float64)
            out[f'phys_{key}'] = episode_cluster_bootstrap(vals, ep_phys, n=n, seed=seed)
    return out


CLASSIC_SINGLE_METHODS = {'continuous_ik', 'anchor_ik'}


def is_classic_single(method: str, seed: int) -> bool:
    return method in CLASSIC_SINGLE_METHODS and int(seed) == 211


def classic_singles_ready(log_dir: Path) -> bool:
    """Wait for classic_restored signal before consuming single classic baselines."""
    latest = Path(log_dir) / 'classic_restored.latest'
    if latest.exists():
        txt = latest.read_text(errors='ignore')
        return ('continuous_ik' in txt) and ('anchor_ik' in txt)
    # Fallback: both restored logs exist and look complete (have exit/completion markers)
    logs = sorted(Path(log_dir).glob('classic_restored_*ik*.log'))
    names = ''.join(p.name for p in logs)
    if 'continuous_ik' in names and 'anchor_ik' in names:
        # check they are not empty and not actively growing too fast? best-effort
        ok = True
        for p in logs:
            try:
                if p.stat().st_size < 16:
                    ok = False
            except OSError:
                ok = False
        return ok
    return False


def _eval_worker(payload):
    (path, method, seed, dataset_path, out_dir, phys_n, bootstrap_n, skip_physics) = payload
    # Limit BLAS threads in worker
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')
    data = load_pose_dataset(dataset_path)
    model, site, link4 = load_scene()
    phys_indices = np.asarray(data['physics_test_indices'][:phys_n], dtype=int)
    res = evaluate_prediction(path, method, seed, data, model, site, link4, phys_indices, skip_physics=skip_physics)
    key = f'{method}_seed{seed}'
    out_dir = Path(out_dir)
    dump_json(out_dir / f'{key}_plan_summary.json', res['plan_summary'])
    dump_json(out_dir / f'{key}_physics_summary.json', res['phys_summary'])
    write_csv(out_dir / f'{key}_plan_per_clip.csv', res['clip_rows'])
    write_csv(out_dir / f'{key}_physics_per_clip.csv', res['phys_rows'])
    write_csv(out_dir / f'{key}_samples_3310.csv', res['sample_rows'])
    boot = bootstrap_for_method(res['clip_rows'], res['phys_rows'], n=bootstrap_n)
    dump_json(out_dir / f'{key}_bootstrap.json', boot)
    return {
        'key': key,
        'path': str(path),
        'plan_draw0': res['plan_summary'].get('plan_ok_draw0_rate'),
        'energy': res['plan_summary'].get('energy_score'),
        'n_effective_draws': res.get('n_effective_draws'),
    }


def compute_paired_bootstraps(result_map, n=BOOT_N, seed=BOOT_SEED):
    """Paired episode-grouped bootstrap of differences between methods."""
    keys = sorted(result_map.keys())
    out = {}
    for i, ka in enumerate(keys):
        for kb in keys[i + 1:]:
            a = result_map[ka]
            b = result_map[kb]
            # align by clip
            a_rows = {r['clip']: r for r in a['clip_rows']}
            b_rows = {r['clip']: r for r in b['clip_rows']}
            common = sorted(set(a_rows) & set(b_rows))
            if not common:
                continue
            ep = np.asarray([a_rows[c]['episode_id'] for c in common])
            pair = {'a': ka, 'b': kb, 'n_clips': len(common)}
            for metric in ['joint_rmse_rad_mean_marginal', 'joint_rmse_rad_best_of_10', 'joint_rmse_rad_mean_vs_gt',
                           'energy_score', 'fk_path_divergence_rms_mm', 'panda_link4_anchor_diversity_mm']:
                av = np.asarray([a_rows[c].get(metric, np.nan) for c in common], dtype=np.float64)
                bv = np.asarray([b_rows[c].get(metric, np.nan) for c in common], dtype=np.float64)
                pair[metric] = paired_episode_bootstrap_delta(av, bv, ep, n=n, seed=seed)
            out[f'{ka}__vs__{kb}'] = pair
    return out


def should_evaluate_now(method: str, seed: int, log_dir: Path) -> bool:
    if is_classic_single(method, seed):
        return classic_singles_ready(log_dir)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', type=Path, default=OLD / 'data' / 'pose_dataset_eval.npz')
    ap.add_argument('--predictions', type=Path, default=HERE / 'predictions')
    ap.add_argument('--out', type=Path, default=HERE / 'results')
    ap.add_argument('--figures', type=Path, default=HERE / 'figures')
    ap.add_argument('--phys', type=int, default=100)
    ap.add_argument('--bootstrap', type=int, default=BOOT_N)
    ap.add_argument('--skip-physics', action='store_true')
    ap.add_argument('--watch-seconds', type=int, default=0, help='Poll predictions dir; 0=run once')
    ap.add_argument('--workers', type=int, default=4, help='Parallel workers for evaluation (<=4 during active solve)')
    ap.add_argument('--only', nargs='*', default=None, help='Only evaluate these method_seed keys')
    ap.add_argument('--allow-classic-singles', action='store_true', help='Consume classic singles without waiting for classic_restored')
    args = ap.parse_args()

    # Limit BLAS threads in main process too.
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

    args.out.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    log_dir = HERE / 'logs'
    data = load_pose_dataset(args.dataset)
    phys_indices = np.asarray(data['physics_test_indices'][:args.phys], dtype=int)

    seen = {}
    deadline = time.time() + args.watch_seconds if args.watch_seconds > 0 else None
    workers = max(1, min(int(args.workers), 4))

    while True:
        files = discover(args.predictions)
        pending = []
        for path, method, seed in files:
            key = f'{method}_seed{seed}'
            if str(path) in seen:
                continue
            if args.only and key not in set(args.only):
                continue
            if (not args.allow_classic_singles) and is_classic_single(method, seed) and not classic_singles_ready(log_dir):
                print(f'waiting for classic_restored before consuming {key}', flush=True)
                continue
            pending.append((path, method, seed))

        if pending:
            print(f'evaluating {len(pending)} predictions with {min(workers, len(pending))} workers', flush=True)
            payloads = [(str(p), m, s, str(args.dataset), str(args.out), int(args.phys), int(args.bootstrap), bool(args.skip_physics))
                        for p, m, s in pending]
            if workers <= 1 or len(payloads) == 1:
                model, site, link4 = load_scene()
                for path, method, seed in pending:
                    key = f'{method}_seed{seed}'
                    print(f'evaluating {path.name}', flush=True)
                    try:
                        res = evaluate_prediction(path, method, seed, data, model, site, link4, phys_indices, skip_physics=args.skip_physics)
                    except Exception as e:
                        print(f'ERROR {path.name}: {type(e).__name__}: {e}', flush=True)
                        seen[str(path)] = {'error': str(e)}
                        continue
                    seen[str(path)] = {'key': key}
                    dump_json(args.out / f'{key}_plan_summary.json', res['plan_summary'])
                    dump_json(args.out / f'{key}_physics_summary.json', res['phys_summary'])
                    write_csv(args.out / f'{key}_plan_per_clip.csv', res['clip_rows'])
                    write_csv(args.out / f'{key}_physics_per_clip.csv', res['phys_rows'])
                    write_csv(args.out / f'{key}_samples_3310.csv', res['sample_rows'])
                    boot = bootstrap_for_method(res['clip_rows'], res['phys_rows'], n=args.bootstrap)
                    dump_json(args.out / f'{key}_bootstrap.json', boot)
                    print(f'done {key}: plan_draw0={res["plan_summary"].get("plan_ok_draw0_rate"):.3f} energy={res["plan_summary"].get("energy_score"):.4f}', flush=True)
            else:
                with ProcessPoolExecutor(max_workers=min(workers, len(payloads))) as ex:
                    futs = {ex.submit(_eval_worker, pl): pl for pl in payloads}
                    for fut in as_completed(futs):
                        pl = futs[fut]
                        path, method, seed = pl[0], pl[1], pl[2]
                        key = f'{method}_seed{seed}'
                        try:
                            info = fut.result()
                            seen[str(path)] = {'key': key}
                            print(f'done {key}: plan_draw0={info.get("plan_draw0"):.3f} energy={info.get("energy"):.4f}', flush=True)
                        except Exception as e:
                            print(f'ERROR {Path(path).name}: {type(e).__name__}: {e}', flush=True)
                            seen[str(path)] = {'error': str(e)}

        # aggregate all seen/final
        all_summaries = {}
        for p, m, s in discover(args.predictions):
            key = f'{m}_seed{s}'
            sp = args.out / f'{key}_plan_summary.json'
            pp = args.out / f'{key}_physics_summary.json'
            if sp.exists():
                all_summaries[key] = {
                    'plan': json.loads(sp.read_text()),
                    'physics': json.loads(pp.read_text()) if pp.exists() else {},
                }
        dump_json(args.out / 'metrics_summary.json', {
            'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'dataset': str(args.dataset),
            'scene_sha256': model_hash(),
            'n_test_clips': int(len(data['q_test'])),
            'n_physics_episodes': int(len(phys_indices)),
            'bootstrap_n': int(args.bootstrap),
            'methods': all_summaries,
        })

        if deadline is None:
            # If classic singles are pending and not ready, wait if watch requested? no, deadline None means once.
            missing_singles = [f'{m}_seed{s}' for _, m, s in discover(args.predictions)
                               if is_classic_single(m, s) and str(_) not in seen]
            if missing_singles and not args.allow_classic_singles and not classic_singles_ready(log_dir):
                print(f'classic singles not ready yet: {missing_singles}; run again or use --watch-seconds', flush=True)
            break
        if time.time() >= deadline:
            break
        time.sleep(15)
    print('evaluation complete', flush=True)


if __name__ == '__main__':
    main()
