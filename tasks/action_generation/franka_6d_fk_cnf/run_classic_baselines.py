"""Generate PLAN-named classical baselines with 10 independent candidates.

Reuses old baselines.py without modifying it. Outputs:
  predictions/continuous_ik_seed211.npz
  predictions/anchor_ik_seed211.npz
  predictions/anchor_ik_multi_seed211.npz
"""
from __future__ import annotations

import argparse
import json
import os
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

from franka_paths import FK_CNF, POSE_DATASET
from eval_common import (
    DT, POS, fit_spline_controls, fk_full, load_pose_dataset,
    load_scene, model_hash, position_reference, rotation_error,
    slerp_reference, spline_derivative,
)

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("franka_baselines", FK_CNF / "baselines.py")
old_bl = module_from_spec(spec)
spec.loader.exec_module(old_bl)
TIMES = np.arange(65) * DT


# PLAN names -> (old method family, multi behavior)
PLAN_METHODS = {
    'continuous_ik': {'family': 'ee_ik', 'multi': False},
    'anchor_ik': {'family': 'anchor_ik', 'multi': False},
    'anchor_ik_multi': {'family': 'anchor_ik', 'multi': True},
}


def _solve_branch(method, family, q0, nodes_p, nodes_R, model, site, seed, branch_id, n_iter, damp):
    if family == 'ee_ik':
        p_ref = position_reference(nodes_p, TIMES)
        R_ref = slerp_reference(nodes_R, TIMES)
        grid, info = old_bl.continuous_ik(p_ref, R_ref, q0, model, site,
                                          seed, 1, n_iter, damp, branch_id)
    else:
        grid, info = old_bl.anchor_ik(nodes_p, nodes_R, q0, model, site,
                                      seed, 1, n_iter, damp, branch_id)
    grid = np.where(np.isfinite(grid), grid, q0[None, :])
    grid[0] = q0
    return grid, info


def generate_plan(method, seed, data, out_dir, n_iter=14, damp=2e-3, n_candidates=10):
    spec = PLAN_METHODS[method]
    family = spec['family']
    is_multi = spec['multi']
    model, site, link4 = load_scene()
    q_test = data['q_test']
    p_test, R_test = data['p_test'], data['R_test']
    n_clip = len(q_test)
    n_draws = n_candidates
    q_out = np.empty((n_clip, n_draws, 65, 7), dtype=np.float64)
    qd_out = np.empty_like(q_out)
    ctrl_out = np.empty((n_clip, n_draws, 24, 7), dtype=np.float64)
    diagnostics = []
    t0 = time.time()
    for i in range(n_clip):
        q0 = q_test[i, 0]
        nodes_p = np.concatenate([p_test[i, [0]], p_test[i, POS]], axis=0)
        nodes_R = np.concatenate([R_test[i, [0]], R_test[i, POS]], axis=0)
        branch_coeff = []
        branch_info = []
        for b in range(n_draws):
            # Every candidate is independently initialized. For "single" methods,
            # keep each as its own draw (no fake repeats). For multi, same independent
            # candidates but we rank by feasibility/smoothness for draw 0 selection metadata;
            # all 10 distinct candidates are still stored as draws 0..9 in ranked order.
            branch_seed = seed * 100000 + i * 100 + b
            grid, info = _solve_branch(method, family, q0, nodes_p, nodes_R,
                                       model, site, branch_seed, b, n_iter, damp)
            ee_p, ee_R, _ = fk_full(grid[POS], model, site, link4)
            pos_e = float(np.max(np.linalg.norm(ee_p - nodes_p[1:], axis=-1)))
            rot_e = float(np.max([rotation_error(ee_R[j], nodes_R[j + 1]) for j in range(4)]))
            info.update({
                'candidate_id': b,
                'branch_seed': branch_seed,
                'anchor_pos_err_mm': pos_e * 1000,
                'anchor_rot_err_deg': float(np.rad2deg(rot_e)),
                'feasible': bool(pos_e <= 1e-3 and rot_e <= 1e-2),
            })
            coeff = fit_spline_controls(grid, q0=q0)
            branch_coeff.append((grid, coeff))
            branch_info.append(info)

        # Rank for stable draw 0; retain all distinct candidates.
        order = sorted(range(n_draws), key=lambda j: (
            not branch_info[j]['feasible'],
            branch_info[j]['anchor_pos_err_mm'],
            branch_info[j]['anchor_rot_err_deg'],
            branch_info[j]['score']))
        branch_coeff = [branch_coeff[j] for j in order]
        branch_info = [branch_info[j] for j in order]
        for rank, orig in enumerate(order):
            branch_info[rank]['draw'] = rank
            branch_info[rank]['original_candidate'] = int(orig)
        # For non-multi single baselines, draw 0 is best; others remain independent candidates.
        # For multi, same storage - all 10 independent candidates preserved.
        for d in range(n_draws):
            grid, coeff = branch_coeff[d]
            q_out[i, d] = grid
            ctrl_out[i, d] = coeff
            for k in range(65):
                qd_out[i, d, k] = spline_derivative(coeff, TIMES[k])
            rec = dict(branch_info[d])
            rec.update({'clip': i, 'episode_id': int(data['episode_test'][i]),
                        'start_frame': int(data['start_test'][i])})
            diagnostics.append(rec)
        if (i + 1) % 50 == 0:
            print(f'{method} seed{seed}: {i+1}/{n_clip}', flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f'{method}_seed{seed}'
    np.savez_compressed(
        out_dir / f'{stem}.npz',
        q=q_out, qdot=qd_out, controls=ctrl_out,
        episode_id=data['episode_test'], start_frame=data['start_test'],
        draw_id=np.arange(n_draws),
        method=np.array(method), seed=np.array(seed),
        basis_kind=np.array('spline'),
        n_ik_iter=np.array(n_iter), damp=np.array(damp),
        n_candidates=np.array(n_candidates),
        distinct_draws=np.array(n_draws),
    )
    manifest = {
        'method': method, 'seed': seed, 'clips': n_clip, 'draws': n_draws,
        'distinct_draws': n_draws,
        'n_candidates': n_candidates,
        'n_iter': n_iter, 'damp': damp,
        'scene_sha256': model_hash(),
        'dataset': str(data.get('_path', '')),
        'elapsed_s': time.time() - t0,
        'plan_name': stem,
        'old_family': family,
        'multi': is_multi,
        'independent_initialization': True,
        'no_fake_repeated_draws': True,
        'draw_order': 'ranked_by_feasibility_then_smoothness_all_distinct',
        'diagnostics': diagnostics,
    }
    (out_dir / f'{stem}.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(f'{stem}: {n_clip} clips x {n_draws} draws in {manifest["elapsed_s"]:.1f}s', flush=True)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', type=Path, default=POSE_DATASET)
    ap.add_argument('--out', type=Path, default=HERE / 'predictions')
    ap.add_argument('--methods', nargs='+', default=list(PLAN_METHODS.keys()))
    ap.add_argument('--seeds', nargs='+', type=int, default=[211])
    ap.add_argument('--n-iter', type=int, default=14)
    ap.add_argument('--damp', type=float, default=2e-3)
    ap.add_argument('--n-candidates', type=int, default=10)
    args = ap.parse_args()
    data = load_pose_dataset(args.dataset)
    for method in args.methods:
        for seed in args.seeds:
            generate_plan(method, seed, data, args.out, args.n_iter, args.damp, args.n_candidates)


if __name__ == '__main__':
    main()
