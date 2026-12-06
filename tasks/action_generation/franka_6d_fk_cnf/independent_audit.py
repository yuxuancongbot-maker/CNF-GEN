"""Independent audit for motion_field_fk_full_20261203.

Re-reads prediction files, recomputes q from controls when present, checks
FK/bounds at all 65 frames, reproduces key metrics, and emits audited_summary.json.
No pending/fabricated entries are written.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'motion_field_fk_cnf_20261203'
import sys
if str(OLD) not in sys.path:
    sys.path.insert(0, str(OLD))

from eval_common import (  # noqa: E402
    DT, POS, fk_full, load_pose_dataset, load_scene, model_hash,
    physical_joint_limits, rotation_error, spline_value,
)
from evaluation import (  # noqa: E402
    BOOT_N, BOOT_SEED, CLASSIC_SINGLE_METHODS, EVAL_MASK, PLAN_POS_TOL_M,
    PLAN_ROT_TOL_RAD, aggregate_clip_rows, classic_singles_ready,
    compute_paired_bootstraps, discover, dump_json, effective_draw_count,
    evaluate_prediction, is_excluded_method, json_safe, load_npz,
)


def recompute_q_from_controls(ctrl, n_frames=65):
    ctrl = np.asarray(ctrl, dtype=np.float64)
    t = np.arange(n_frames, dtype=np.float64) * DT
    # ctrl shape (...,24,7)
    flat = ctrl.reshape(-1, ctrl.shape[-2], ctrl.shape[-1])
    out = np.empty((flat.shape[0], n_frames, 7), dtype=np.float64)
    for i in range(flat.shape[0]):
        out[i] = np.asarray(spline_value(flat[i], t), dtype=np.float64)
    return out.reshape(*ctrl.shape[:-2], n_frames, 7)


def audit_bounds(q, limits, tol=1e-9):
    q = np.asarray(q, dtype=np.float64)
    below = limits[:, 0][None, None, None, :] - q
    above = q - limits[:, 1][None, None, None, :]
    viol = (q < limits[:, 0][None, None, None, :] - tol) | (q > limits[:, 1][None, None, None, :] + tol)
    return {
        'ok': bool(np.isfinite(q).all() and not viol.any()),
        'finite': bool(np.isfinite(q).all()),
        'violation_count': int(np.count_nonzero(viol)),
        'max_below': float(np.max(below)) if below.size else 0.0,
        'max_above': float(np.max(above)) if above.size else 0.0,
        'q_min': float(np.nanmin(q)),
        'q_max': float(np.nanmax(q)),
        'joint_limit_lo': limits[:, 0].tolist(),
        'joint_limit_hi': limits[:, 1].tolist(),
    }


def audit_prediction(path, data, model, site, link4, phys_indices, bootstrap_n=BOOT_N):
    traj = load_npz(path)
    q = np.asarray(traj['q'], dtype=np.float64)
    n_eff = effective_draw_count(traj, q)
    method = str(np.asarray(traj.get('method', Path(path).stem)).reshape(-1)[0])
    seed = int(np.asarray(traj.get('seed', -1)).reshape(-1)[0])
    limits = physical_joint_limits(model)

    report = {
        'path': str(path),
        'method': method,
        'seed': seed,
        'shape_q': list(q.shape),
        'n_effective_draws': int(n_eff),
        'has_controls': bool('controls' in traj),
    }

    # ID pairing
    report['episode_id_match'] = bool(('episode_id' in traj) and np.array_equal(np.asarray(traj['episode_id']), data['episode_test']))
    report['start_frame_match'] = bool(('start_frame' in traj) and np.array_equal(np.asarray(traj['start_frame']), data['start_test']))

    # Independent recomputation from controls
    if 'controls' in traj:
        ctrl = np.asarray(traj['controls'], dtype=np.float64)
        q_re = recompute_q_from_controls(ctrl, n_frames=65)
        diff = np.abs(q_re - q)
        report['controls_recompute'] = {
            'max_abs_diff': float(np.max(diff)),
            'mean_abs_diff': float(np.mean(diff)),
            'allclose_1e6': bool(np.allclose(q_re, q, atol=1e-6, rtol=0.0)),
            'allclose_1e8': bool(np.allclose(q_re, q, atol=1e-8, rtol=0.0)),
        }
        q_audit = q_re
    else:
        report['controls_recompute'] = None
        q_audit = q

    # Bounds/FK audit at all 65 frames for effective draws
    q_eff = q_audit[:, :n_eff]
    report['bounds_all65_effective'] = audit_bounds(q_eff, limits, tol=1e-9)
    report['bounds_all65_all_draws'] = audit_bounds(q_audit, limits, tol=1e-9)

    # FK audit at anchors and all 65 frames (effective draws)
    ee, ee_rot, elbow = fk_full(q_eff.reshape(-1, 7), model, site, link4)
    ee = ee.reshape(q_eff.shape[0], q_eff.shape[1], 65, 3)
    ee_rot = ee_rot.reshape(q_eff.shape[0], q_eff.shape[1], 65, 3, 3)
    elbow = elbow.reshape(q_eff.shape[0], q_eff.shape[1], 65, 3)

    pos_err = np.linalg.norm(ee[:, :, POS, :] - data['p_test'][:, None, POS, :], axis=-1)
    rot_err = np.zeros(pos_err.shape, dtype=np.float64)
    for c in range(q_eff.shape[0]):
        for d in range(q_eff.shape[1]):
            for k, f in enumerate(POS):
                rot_err[c, d, k] = rotation_error(ee_rot[c, d, f], data['R_test'][c, f])
    report['fk_anchor_audit'] = {
        'pos_err_mm_max': float(pos_err.max() * 1000),
        'pos_err_mm_mean': float(pos_err.mean() * 1000),
        'rot_err_deg_max': float(np.rad2deg(rot_err.max())),
        'rot_err_deg_mean': float(np.rad2deg(rot_err.mean())),
        'plan_ok_count': int(np.sum((pos_err.max(axis=-1) <= PLAN_POS_TOL_M) & (rot_err.max(axis=-1) <= PLAN_ROT_TOL_RAD))),
        'denominator': int(q_eff.shape[0] * q_eff.shape[1]),
    }

    # Metric reproducibility via evaluation.evaluate_prediction
    res = evaluate_prediction(path, method, seed, data, model, site, link4, phys_indices, skip_physics=False)
    report['reproduced_plan_summary'] = res['plan_summary']
    report['reproduced_phys_summary'] = res['phys_summary']

    # Sanity: distinct_draws=1 => diversity 0
    if n_eff == 1:
        report['distinct_draw_diversity_ok'] = bool(
            abs(float(res['plan_summary'].get('fk_path_divergence_rms_mm', 0.0))) <= 1e-12 and
            abs(float(res['plan_summary'].get('panda_link4_anchor_diversity_mm', 0.0))) <= 1e-12
        )
    else:
        report['distinct_draw_diversity_ok'] = True

    report['bootstrap_n'] = int(bootstrap_n)
    return report, res


def collect_ready_predictions(pred_dir: Path, log_dir: Path, allow_classic_singles=False):
    files = discover(pred_dir, include_excluded=False)
    ready = []
    deferred = []
    for p, m, s in files:
        if is_excluded_method(m):
            continue
        key = f'{m}_seed{s}'
        if (not allow_classic_singles) and m in CLASSIC_SINGLE_METHODS and int(s) == 211 and not classic_singles_ready(log_dir):
            deferred.append(key)
            continue
        ready.append((p, m, s))
    return ready, deferred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', type=Path, default=OLD / 'data' / 'pose_dataset_eval.npz')
    ap.add_argument('--predictions', type=Path, default=HERE / 'predictions')
    ap.add_argument('--out', type=Path, default=HERE / 'results')
    ap.add_argument('--phys', type=int, default=100)
    ap.add_argument('--bootstrap', type=int, default=BOOT_N)
    ap.add_argument('--watch-seconds', type=int, default=0)
    ap.add_argument('--poll-seconds', type=int, default=15)
    ap.add_argument('--allow-classic-singles', action='store_true')
    ap.add_argument('--only', nargs='*', default=None)
    args = ap.parse_args()

    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

    args.out.mkdir(parents=True, exist_ok=True)
    log_dir = HERE / 'logs'
    data = load_pose_dataset(args.dataset)
    model, site, link4 = load_scene()
    phys_indices = np.asarray(data['physics_test_indices'][:args.phys], dtype=int)

    deadline = time.time() + args.watch_seconds if args.watch_seconds > 0 else None
    audited = {}
    result_map = {}

    while True:
        ready, deferred = collect_ready_predictions(args.predictions, log_dir, allow_classic_singles=args.allow_classic_singles)
        if args.only:
            only = set(args.only)
            ready = [(p, m, s) for p, m, s in ready if f'{m}_seed{s}' in only]
            deferred = [k for k in deferred if k in only]

        for p, m, s in ready:
            key = f'{m}_seed{s}'
            if key in audited:
                continue
            print(f'auditing {key}', flush=True)
            try:
                rep, res = audit_prediction(p, data, model, site, link4, phys_indices, bootstrap_n=args.bootstrap)
                audited[key] = rep
                result_map[key] = res
                dump_json(args.out / f'{key}_audit.json', rep)
                print(f'audited {key}', flush=True)
            except Exception as e:
                # Do not fabricate; record error explicitly.
                audited[key] = {
                    'path': str(p), 'method': m, 'seed': int(s),
                    'error': f'{type(e).__name__}: {e}',
                    'status': 'error',
                }
                dump_json(args.out / f'{key}_audit.json', audited[key])
                print(f'ERROR auditing {key}: {type(e).__name__}: {e}', flush=True)

        # Paired bootstraps across audited, error-free methods.
        ok_map = {k: v for k, v in result_map.items() if k in audited and 'error' not in audited[k]}
        paired = compute_paired_bootstraps(ok_map, n=args.bootstrap, seed=BOOT_SEED)

        summary = {
            'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'dataset': str(args.dataset),
            'scene_sha256': model_hash(),
            'n_test_clips': int(len(data['q_test'])),
            'n_physics_episodes': int(len(phys_indices)),
            'bootstrap_n': int(args.bootstrap),
            'bootstrap_seed': int(BOOT_SEED),
            'selection_policy': {
                'excluded_method_prefixes': list(['raw_val', 'raw_pcfm', 'raw_pre', 'raw_ift']),
                'exclude_frame0_and_anchors_for_trajectory_metrics': True,
                'eval_mask_frames': [int(x) for x in np.where(EVAL_MASK)[0]],
                'deterministic_distinct_draws_1_diversity': 0.0,
                'energy_score': '1/K^2 pair correction including self-zeros',
                'classic_singles_wait_for_classic_restored': not args.allow_classic_singles,
            },
            'deferred_waiting': sorted(deferred),
            'methods': audited,
            'paired_episode_bootstrap_differences': paired,
            'status': 'ok' if not deferred else 'waiting_for_classic_restored',
        }
        dump_json(args.out / 'audited_summary.json', summary)

        if not deferred:
            break
        if deadline is None:
            print(f'waiting for classic_restored; deferred={deferred}', flush=True)
            break
        if time.time() >= deadline:
            print(f'watch deadline reached; deferred={deferred}', flush=True)
            break
        time.sleep(max(1, int(args.poll_seconds)))

    print(json.dumps({'status': summary['status'], 'deferred': summary['deferred_waiting'], 'audited': sorted(audited.keys())}, indent=2), flush=True)


if __name__ == '__main__':
    main()
