#!/usr/bin/env python3
"""Aggregate completed evaluation per-clip CSVs into paired episode-cluster bootstrap CIs.

Owns only this file and results/paired_episode_ci.json (and logs/paired_review.md when run).
Does not launch evaluation, does not write prediction NPZs, no GPU.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

# Single-thread BLAS before numpy import.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
import sys
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from evaluation import (  # noqa: E402
    BOOT_N,
    BOOT_SEED,
    dump_json,
    json_safe,
    paired_episode_bootstrap_delta,
)

PLANNED = [
    'continuous_ik_seed211',
    'anchor_ik_seed211',
    'anchor_ik_multi_seed211',
    'zero_prior_seed211',
    'raw_fm_seed211',
    'raw_fm_seed212',
    'raw_fm_seed213',
    'euclidean_seed211',
    'pcfm_seed211',
    'smooth_seed211',
    'smooth_seed212',
    'smooth_seed213',
    'ift_seed211',
    'pre_seed211',
]

# Comparisons requested by user. Each entry: (A, B, label, group)
# Delta is A - B.
COMPARISONS = [
    # H2 vs Zero, Euclidean, continuous IK, multi-anchor, raw, PCFM
    ('smooth_seed211', 'zero_prior_seed211', 'h2_vs_zero_seed211', 'h2_vs_baselines'),
    ('smooth_seed211', 'euclidean_seed211', 'h2_vs_euclidean_seed211', 'h2_vs_baselines'),
    ('smooth_seed211', 'continuous_ik_seed211', 'h2_vs_continuous_ik_seed211', 'h2_vs_baselines'),
    ('smooth_seed211', 'anchor_ik_seed211', 'h2_vs_single_anchor_seed211', 'h2_vs_baselines'),
    ('smooth_seed211', 'anchor_ik_multi_seed211', 'h2_vs_multi_anchor_seed211', 'h2_vs_baselines'),
    ('smooth_seed211', 'pcfm_seed211', 'h2_vs_pcfm_seed211', 'h2_vs_baselines'),
    ('smooth_seed211', 'raw_fm_seed211', 'h2_vs_raw_seed211', 'h2_vs_raw'),
    ('smooth_seed212', 'raw_fm_seed212', 'h2_vs_raw_seed212', 'h2_vs_raw'),
    ('smooth_seed213', 'raw_fm_seed213', 'h2_vs_raw_seed213', 'h2_vs_raw'),
    # IFT vs H2 and before
    ('ift_seed211', 'smooth_seed211', 'ift_vs_h2_seed211', 'ift_vs_h2_and_before'),
    ('ift_seed211', 'pre_seed211', 'ift_vs_before_seed211', 'ift_vs_h2_and_before'),
]

PLAN_METRICS = [
    'joint_rmse_rad_mean_marginal',
    'joint_rmse_rad_best_of_10',
    'joint_rmse_rad_mean_vs_gt',
    'energy_score',
    'fk_path_divergence_rms_mm',
    'panda_link4_anchor_diversity_mm',
]

PHYS_METRICS = {
    'exec_success': 'exec_ok',
    'anchor_pos_err_mm_max': 'exec_pos_err_mm_max',
    'anchor_rot_err_deg_max': 'exec_rot_err_deg_max',
    'torque_saturation_pct': 'torque_sat_pct',
    'peak_accel_rad_s2': 'acc_peak_rad_s2',
}


def log(msg: str) -> None:
    ts = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    print(f'[{ts}] {msg}', flush=True)


def read_csv_rows(path: Path) -> list[dict]:
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def to_float(v):
    if v is None or v == '':
        return float('nan')
    try:
        return float(v)
    except Exception:
        return float('nan')


def to_bool(v):
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    s = str(v).strip().lower()
    if s in ('true', '1', 'yes'):
        return True
    if s in ('false', '0', 'no', ''):
        return False
    return bool(v)


def stable_file(path: Path, checks: int = 2, interval: float = 1.0) -> bool:
    if not path.exists() or path.stat().st_size <= 0:
        return False
    prev = -1
    for _ in range(checks):
        try:
            sz = path.stat().st_size
        except OSError:
            return False
        if sz <= 0 or sz != prev and prev != -1:
            prev = sz
            time.sleep(interval)
            continue
        prev = sz
        time.sleep(interval)
    try:
        return path.exists() and path.stat().st_size == prev and prev > 0
    except OSError:
        return False


def has_check_marker(results: Path, logs: Path, key: str) -> bool:
    """Honor existing check markers if present; CSV stability is the primary check."""
    candidates = [
        results / f'{key}.done',
        results / f'check_{key}.done',
        results / f'{key}_eval.done',
        logs / f'{key}.done',
        logs / f'check_{key}.done',
        logs / f'eval_{key}.done',
    ]
    return any(p.exists() for p in candidates)


def method_ready(results: Path, logs: Path, key: str) -> tuple[bool, dict]:
    plan = results / f'{key}_plan_per_clip.csv'
    phys = results / f'{key}_physics_per_clip.csv'
    info = {
        'key': key,
        'plan_csv': str(plan),
        'physics_csv': str(phys),
        'plan_exists': plan.exists(),
        'physics_exists': phys.exists(),
        'plan_stable': False,
        'physics_stable': False,
        'check_marker': has_check_marker(results, logs, key),
    }
    info['plan_stable'] = stable_file(plan)
    info['physics_stable'] = stable_file(phys)
    ready = info['plan_stable'] and info['physics_stable']
    return ready, info


def align_rows(rows: list[dict], key_fields=('episode_id', 'start_frame')) -> dict[tuple, dict]:
    out = {}
    for r in rows:
        try:
            k = tuple(int(float(r[f])) for f in key_fields)
        except Exception:
            # fallback to clip
            if 'clip' in r:
                k = ('clip', int(float(r['clip'])))
            else:
                continue
        if k in out:
            # Keep first; duplicates should not happen. Mark contamination defensively.
            out[k]['__duplicate__'] = out[k].get('__duplicate__', 0) + 1
            continue
        out[k] = r
    return out


def summarize_plan(rows: list[dict]) -> dict:
    out = {'n_rows': len(rows)}
    for m in PLAN_METRICS:
        vals = np.asarray([to_float(r.get(m)) for r in rows], dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        out[m] = {
            'mean': float(finite.mean()) if finite.size else float('nan'),
            'n_finite': int(finite.size),
        }
    return out


def summarize_phys(rows: list[dict]) -> dict:
    out = {'n_rows': len(rows)}
    for name, col in PHYS_METRICS.items():
        if name == 'exec_success':
            vals = np.asarray([1.0 if to_bool(r.get(col)) else 0.0 for r in rows], dtype=np.float64)
        else:
            vals = np.asarray([to_float(r.get(col)) for r in rows], dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        out[name] = {
            'mean': float(finite.mean()) if finite.size else float('nan'),
            'n_finite': int(finite.size),
        }
    return out


def paired_metric_bootstrap(a_map, b_map, metric_name, getter, n_boot=BOOT_N, seed=BOOT_SEED) -> dict:
    common = sorted(set(a_map) & set(b_map))
    a_vals, b_vals, eps = [], [], []
    included_keys = []
    for k in common:
        av = getter(a_map[k])
        bv = getter(b_map[k])
        if not (math.isfinite(av) and math.isfinite(bv)):
            continue
        a_vals.append(av)
        b_vals.append(bv)
        try:
            eps.append(int(float(a_map[k].get('episode_id', b_map[k].get('episode_id')))))
        except Exception:
            eps.append(-1)
        included_keys.append(k)
    res = paired_episode_bootstrap_delta(a_vals, b_vals, eps, n=n_boot, seed=seed)
    res['metric'] = metric_name
    res['n_common_keys'] = len(common)
    res['n_valid_pairs'] = int(res.get('n', 0))
    res['n_excluded_nonfinite'] = int(len(common) - len(included_keys))
    # No raw arrays included.
    return res


def compute_comparison(a_key, b_key, label, group, plan_a, plan_b, phys_a, phys_b, n_boot=BOOT_N, seed=BOOT_SEED) -> dict:
    a_plan = align_rows(plan_a)
    b_plan = align_rows(plan_b)
    a_phys = align_rows(phys_a)
    b_phys = align_rows(phys_b)

    plan_common = sorted(set(a_plan) & set(b_plan))
    phys_common = sorted(set(a_phys) & set(b_phys))

    comp = {
        'label': label,
        'group': group,
        'a': a_key,
        'b': b_key,
        'delta_definition': 'A_minus_B',
        'alignment': 'episode_id,start_frame',
        'plan': {
            'n_a_rows': len(plan_a),
            'n_b_rows': len(plan_b),
            'n_common_aligned_keys': len(plan_common),
            'n_duplicate_a': sum(int(r.get('__duplicate__', 0)) for r in a_plan.values()),
            'n_duplicate_b': sum(int(r.get('__duplicate__', 0)) for r in b_plan.values()),
            'metrics': {},
        },
        'physics_100': {
            'n_a_rows': len(phys_a),
            'n_b_rows': len(phys_b),
            'n_common_aligned_keys': len(phys_common),
            'n_duplicate_a': sum(int(r.get('__duplicate__', 0)) for r in a_phys.values()),
            'n_duplicate_b': sum(int(r.get('__duplicate__', 0)) for r in b_phys.values()),
            'metrics': {},
        },
    }

    for m in PLAN_METRICS:
        comp['plan']['metrics'][m] = paired_metric_bootstrap(
            a_plan, b_plan, m, lambda r, mm=m: to_float(r.get(mm)), n_boot=n_boot, seed=seed)

    for name, col in PHYS_METRICS.items():
        if name == 'exec_success':
            getter = lambda r, cc=col: (1.0 if to_bool(r.get(cc)) else 0.0)
        else:
            getter = lambda r, cc=col: to_float(r.get(cc))
        comp['physics_100']['metrics'][name] = paired_metric_bootstrap(
            a_phys, b_phys, name, getter, n_boot=n_boot, seed=seed)

    return comp


def seed_stability(records: dict, method_family: str, keys: list[str]) -> dict:
    out = {'family': method_family, 'keys': keys, 'available': [], 'missing': []}
    for k in keys:
        (out['available'] if k in records else out['missing']).append(k)
    metrics = {}
    for m in PLAN_METRICS:
        vals = []
        for k in out['available']:
            v = records[k]['plan_summary'].get(m, {}).get('mean', float('nan'))
            vals.append(to_float(v))
        arr = np.asarray(vals, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        metrics[m] = {
            'per_seed_mean': {k: to_float(records[k]['plan_summary'].get(m, {}).get('mean', float('nan'))) for k in out['available']},
            'mean': float(finite.mean()) if finite.size else float('nan'),
            'std': float(finite.std(ddof=0)) if finite.size else float('nan'),
            'n': int(finite.size),
        }
    out['plan_metrics'] = metrics
    return out


def build_payload(results: Path, logs: Path, n_boot: int, ready_info: dict) -> dict:
    records = {}
    for k in PLANNED:
        plan_p = results / f'{k}_plan_per_clip.csv'
        phys_p = results / f'{k}_physics_per_clip.csv'
        plan_rows = read_csv_rows(plan_p)
        phys_rows = read_csv_rows(phys_p)
        clip_info = {row['clip']: row for row in plan_rows}
        for row in phys_rows:
            plan_row = clip_info[row['clip']]
            if row['episode_id'] != plan_row['episode_id']:
                raise ValueError(f'{k}: inconsistent episode for clip {row["clip"]}')
            row['start_frame'] = plan_row['start_frame']
        records[k] = {
            'plan_rows': plan_rows,
            'phys_rows': phys_rows,
            'plan_summary': summarize_plan(plan_rows),
            'physics_summary': summarize_phys(phys_rows),
        }

    comparisons = []
    for a, b, label, group in COMPARISONS:
        comparisons.append(compute_comparison(
            a, b, label, group,
            records[a]['plan_rows'], records[b]['plan_rows'],
            records[a]['phys_rows'], records[b]['phys_rows'],
            n_boot=n_boot, seed=BOOT_SEED,
        ))

    # Seed stability for multi-seed families
    stability = {
        'smooth_h2': seed_stability(records, 'smooth_h2', ['smooth_seed211', 'smooth_seed212', 'smooth_seed213']),
        'raw_fm': seed_stability(records, 'raw_fm', ['raw_fm_seed211', 'raw_fm_seed212', 'raw_fm_seed213']),
    }

    payload = {
        'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'status': 'complete',
        'bootstrap': {
            'n_resamples': int(n_boot),
            'seed': int(BOOT_SEED),
            'kind': 'episode_cluster_paired_bootstrap',
            'ci': 'percentile_95',
            'delta_definition': 'A_minus_B',
        },
        'alignment': {
            'key': ['episode_id', 'start_frame'],
            'fallback': 'clip_if_missing',
            'note': 'Rows are aligned by episode_id+start_frame; only common finite pairs are included per metric.',
        },
        'planned_methods': PLANNED,
        'ready': ready_info,
        'missing_methods': [],
        'method_summaries': {
            k: {
                'plan': records[k]['plan_summary'],
                'physics_100': records[k]['physics_summary'],
            } for k in PLANNED
        },
        'seed_stability': stability,
        'comparisons': comparisons,
        'notes': [
            'No per-clip or per-sample raw arrays are included; only summaries and bootstrap CIs.',
            'Paired bootstrap uses common aligned keys and finite pairs for each metric.',
            'Physical metrics are computed over 100 episode physics rows per method CSV.',
        ],
    }
    return payload


def write_progress(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(json_safe(payload), indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path, default=HERE / 'results')
    ap.add_argument('--logs', type=Path, default=HERE / 'logs')
    ap.add_argument('--out', type=Path, default=HERE / 'results' / 'paired_episode_ci.json')
    ap.add_argument('--poll-seconds', type=float, default=30.0)
    ap.add_argument('--bootstrap', type=int, default=BOOT_N)
    ap.add_argument('--once', action='store_true', help='Do not wait; write partial/final based on current state.')
    args = ap.parse_args()

    args.results.mkdir(parents=True, exist_ok=True)
    args.logs.mkdir(parents=True, exist_ok=True)

    log(f'assemble_paired start: planned={len(PLANNED)} bootstrap={args.bootstrap} out={args.out}')
    while True:
        ready_info = {}
        missing = []
        for k in PLANNED:
            ok, info = method_ready(args.results, args.logs, k)
            ready_info[k] = info
            if not ok:
                missing.append(k)

        if missing:
            payload = {
                'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                'status': 'waiting_for_full_csvs',
                'planned_methods': PLANNED,
                'missing_methods': missing,
                'ready': ready_info,
                'bootstrap': {'n_resamples': int(args.bootstrap), 'seed': int(BOOT_SEED)},
            }
            write_progress(args.out, payload)
            log(f'waiting: missing {len(missing)}/{len(PLANNED)}: {missing}')
            if args.once:
                log('once mode: exiting with partial status')
                return 2
            time.sleep(max(5.0, args.poll_seconds))
            continue

        log('all planned CSVs ready; computing paired bootstraps')
        payload = build_payload(args.results, args.logs, args.bootstrap, ready_info)
        write_progress(args.out, payload)
        log(f'wrote {args.out}')
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
