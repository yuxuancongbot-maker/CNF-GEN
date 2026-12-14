#!/usr/bin/env python3
"""Reviewer controls for Franka motion-field FK experiment (CPU-only).

Runs with the archived Franka inputs and writes to the current study directory.
"""
from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
from franka_paths import FULL as SOURCE, HERE as FRANKA_CODE
PYTHON = sys.executable
OUT_DIR = HERE / 'outputs'
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = HERE / 'summary.json'
LEDGER_PATH = HERE / 'replay_ledger.csv'
STATUS_PATH = HERE / 'STATUS.txt'
LOG_PATH = HERE / 'run.log'

# Env limits (also set by launcher; enforce in-process too)
for k, v in [('OPENBLAS_NUM_THREADS', '1'), ('OMP_NUM_THREADS', '1'), ('MKL_NUM_THREADS', '1'),
             ('NUMEXPR_NUM_THREADS', '1')]:
    os.environ.setdefault(k, v)

# import source modules
import evaluation as src_eval  # noqa: E402
import eval_common as src_common  # noqa: E402

SEED = 20261209
BOOT_N = 10000
N_EPISODES = 100
N_DRAWS = 10
MAX_WORKERS = 9
PROJECT_WORKERS = 7

ARMS = [
    # name, label, npz_path (abs), seed, kind
    ('fm_h2_seed211', 'FM+H2 seed211', SOURCE / 'predictions/smooth_seed211.npz', 211, 'existing'),
    ('fm_h2_seed212', 'FM+H2 seed212', SOURCE / 'predictions/smooth_seed212.npz', 212, 'existing'),
    ('fm_h2_seed213', 'FM+H2 seed213', SOURCE / 'predictions/smooth_seed213.npz', 213, 'existing'),
    ('fm_euclid_seed211', 'FM+Euclid seed211', SOURCE / 'predictions/euclidean_seed211.npz', 211, 'existing'),
    ('pcfm_euclid_seed211', 'PCFM+Euclid seed211', SOURCE / 'predictions/pcfm_seed211.npz', 211, 'existing'),
    ('pcfm_h2_seed211', 'PCFM+H2 seed211', OUT_DIR / 'pcfm_h2_seed211.npz', 211, 'projected'),
]

EXPECTED_DRAW0 = {
    'fm_h2_seed211': 89,
    'fm_h2_seed212': 89,
    'fm_h2_seed213': 86,
    'fm_euclid_seed211': 11,
    'pcfm_euclid_seed211': 3,
}


def log(msg: str) -> None:
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    line = f'[{ts}] {msg}'
    print(line, flush=True)
    with LOG_PATH.open('a', encoding='utf-8') as f:
        f.write(line + '\n')


def write_status(state: str, **extra):
    payload = {'state': state, 'ts': time.strftime('%Y-%m-%d %H:%M:%S'), **extra}
    STATUS_PATH.write_text(json.dumps(payload, indent=2) + '\n')


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def ensure_pcfm_h2_projection() -> Path:
    out = OUT_DIR / 'pcfm_h2_seed211.npz'
    log_path = OUT_DIR / 'pcfm_h2_project.log'
    if out.exists():
        log(f'projection output exists, reusing: {out}')
        return out
    cmd = [
        PYTHON, str(FRANKA_CODE / 'project_smooth.py'), 'project',
        '--raw', str(SOURCE / 'predictions/raw_pcfm_seed211.npz'),
        '--split', 'test',
        '--lam', '0.1',
        '--prior-mode', 'raw',
        '--method', 'pcfm_h2',
        '--seed', '211',
        '--workers', str(PROJECT_WORKERS),
        '--out', str(out),
        '--log', str(log_path),
    ]
    env = os.environ.copy()
    env.update({'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
    log('starting PCFM+H2 projection: ' + ' '.join(cmd))
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(HERE), env=env, capture_output=True, text=True)
    (OUT_DIR / 'pcfm_h2_project.stdout.txt').write_text(proc.stdout[-20000:] if proc.stdout else '')
    (OUT_DIR / 'pcfm_h2_project.stderr.txt').write_text(proc.stderr[-20000:] if proc.stderr else '')
    log(f'projection exit={proc.returncode} elapsed={time.time()-t0:.1f}s')
    if proc.returncode != 0:
        raise RuntimeError(f'projection failed rc={proc.returncode}; see {OUT_DIR}/pcfm_h2_project.stderr.txt')
    if not out.exists():
        raise RuntimeError(f'projection reported success but output missing: {out}')
    return out


# ---------- worker-global cache ----------
_W = {}


def _worker_init(dataset_path: str):
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')
    data = src_common.load_pose_dataset(dataset_path)
    model, site, link4 = src_common.load_scene()
    # warm kinematics/scene
    _W['data'] = data
    _W['model'] = model
    _W['site'] = site
    _W['link4'] = link4
    _W['phys_indices'] = np.asarray(data['physics_test_indices'][:N_EPISODES], dtype=int)


def _eval_one(task):
    # task: (arm_name, arm_seed, npz_path, clip, draw)
    arm_name, arm_seed, npz_path, clip, draw = task
    data = _W['data']
    model = _W['model']
    site = _W['site']
    link4 = _W['link4']
    # Load traj per call? no, expensive. Cache per worker by path.
    cache = _W.setdefault('traj_cache', {})
    traj = cache.get(npz_path)
    if traj is None:
        traj = load_npz(Path(npz_path))
        cache[npz_path] = traj
    # slice to single draw as draw 0
    sliced = {}
    for k, v in traj.items():
        if isinstance(v, np.ndarray) and v.ndim >= 2 and k in ('q', 'qdot', 'controls'):
            # (n_clips, n_draws, ...)
            if v.shape[0] == data['q_test'].shape[0] and v.shape[1] >= draw + 1:
                sliced[k] = v[:, draw:draw + 1]
            else:
                sliced[k] = v
        else:
            sliced[k] = v
    # preserve metadata
    for k in ['episode_id', 'start_frame', 'distinct_draws']:
        if k in traj:
            sliced[k] = traj[k]
    try:
        rec = src_eval.physics_clip(sliced, int(clip), data, model, site, link4)
    except Exception as e:
        rec = {
            'clip': int(clip),
            'episode_id': int(data['episode_test'][clip]),
            'available': False,
            'exec_ok': False,
            'error': f'{type(e).__name__}: {e}',
            'trajectory_mismatch': True,
        }
    rec['arm'] = arm_name
    rec['arm_seed'] = int(arm_seed)
    rec['draw'] = int(draw)
    rec['clip'] = int(clip)
    rec['episode_id'] = int(data['episode_test'][clip])
    # compact fields for ledger
    row = {
        'arm': arm_name,
        'arm_seed': int(arm_seed),
        'episode_id': int(rec['episode_id']),
        'clip': int(clip),
        'draw': int(draw),
        'available': bool(rec.get('available', False)),
        'exec_ok': bool(rec.get('exec_ok', False)),
        'finite': bool(rec.get('finite', False)) if 'finite' in rec else '',
        'exec_pos_err_mm_max': rec.get('exec_pos_err_mm_max', ''),
        'exec_rot_err_deg_max': rec.get('exec_rot_err_deg_max', ''),
        'acc_rms_rad_s2': rec.get('acc_rms_rad_s2', ''),
        'jerk_rms_rad_s3': rec.get('jerk_rms_rad_s3', ''),
        'torque_rms_nm': rec.get('torque_rms_nm', ''),
        'torque_peak_nm': rec.get('torque_peak_nm', ''),
        'torque_sat_pct': rec.get('torque_sat_pct', ''),
        'trajectory_mismatch': bool(rec.get('trajectory_mismatch', False)),
        'trajectory_grid_mismatch_max': rec.get('trajectory_grid_mismatch_max', ''),
        'anomaly': rec.get('anomaly', ''),
        'error': rec.get('error', ''),
    }
    return row


def compute_planning_metrics(traj: dict, data: dict, model, site, link4) -> dict:
    q = np.asarray(traj['q'], dtype=np.float64)
    n_test = len(data['q_test'])
    assert q.shape[0] == n_test and q.shape[2:] == (65, 7)
    n_eff = src_eval.effective_draw_count(traj, q)
    clip_rows = []
    for c in range(n_test):
        row = src_eval.plan_clip_metrics(q[c], None, data['q_test'][c], data['p_test'][c], data['R_test'][c],
                                         model, site, link4, n_eff=n_eff)
        row.update({'clip': int(c), 'episode_id': int(data['episode_test'][c]), 'start_frame': int(data['start_test'][c])})
        clip_rows.append(row)
    summary = src_eval.aggregate_clip_rows(clip_rows)
    summary['n_effective_draws'] = int(n_eff)
    summary['n_file_draws'] = int(q.shape[1])
    return summary


def episode_cluster_bootstrap(values, episodes, n=BOOT_N, seed=SEED):
    values = np.asarray(values, dtype=np.float64)
    episodes = np.asarray(episodes)
    mask = np.isfinite(values)
    values = values[mask]
    episodes = episodes[mask]
    if len(values) == 0:
        return {'mean': float('nan'), 'ci95': [float('nan'), float('nan')], 'n': 0, 'n_episodes': 0}
    uniq, inv = np.unique(episodes, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n, len(uniq)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {
        'mean': float(np.mean(values)),
        'ci95': [float(x) for x in np.quantile(means, [0.025, 0.975])],
        'n': int(len(values)),
        'n_episodes': int(len(uniq)),
        'resamples': int(n),
    }


def paired_episode_bootstrap_delta(a_vals, b_vals, episodes, n=BOOT_N, seed=SEED):
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    ep = np.asarray(episodes)
    m = np.isfinite(a) & np.isfinite(b)
    d = a[m] - b[m]
    e = ep[m]
    if len(d) == 0:
        return {'mean_delta_a_minus_b': float('nan'), 'ci95': [float('nan'), float('nan')], 'n': 0, 'n_episodes': 0}
    uniq, inv = np.unique(e, return_inverse=True)
    sums = np.bincount(inv, weights=d)
    counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n, len(uniq)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {
        'mean_delta_a_minus_b': float(np.mean(d)),
        'ci95': [float(x) for x in np.quantile(means, [0.025, 0.975])],
        'n': int(len(d)),
        'n_episodes': int(len(uniq)),
        'resamples': int(n),
        'p_gt_0': float(np.mean(means > 0)),
        'p_lt_0': float(np.mean(means < 0)),
    }


def summarize_arm(rows, arm_name):
    # rows for one arm, all draws
    by_draw = {}
    for r in rows:
        by_draw.setdefault(int(r['draw']), []).append(r)
    draw_summaries = {}
    for d, drs in sorted(by_draw.items()):
        n = len(drs)
        ok = [r for r in drs if r.get('exec_ok')]
        avail = [r for r in drs if r.get('available')]
        def mean(key, src):
            vals = [float(r[key]) for r in src if r.get(key) not in ('', None) and np.isfinite(float(r[key]))]
            return float(np.mean(vals)) if vals else float('nan')
        draw_summaries[str(d)] = {
            'n_episodes': n,
            'available': len(avail),
            'exec_ok': len(ok),
            'exec_success_rate': len(ok) / n if n else float('nan'),
            'exec_pos_err_mm_max_mean': mean('exec_pos_err_mm_max', avail),
            'exec_rot_err_deg_max_mean': mean('exec_rot_err_deg_max', avail),
            'acc_rms_rad_s2_mean': mean('acc_rms_rad_s2', avail),
            'jerk_rms_rad_s3_mean': mean('jerk_rms_rad_s3', avail),
            'torque_peak_nm_mean': mean('torque_peak_nm', avail),
            'torque_rms_nm_mean': mean('torque_rms_nm', avail),
        }

    # draw0 / marginal all10 / by-draw / at-least-2-successes
    draw0 = draw_summaries.get('0', {})
    all_rows = rows
    n_all = len(all_rows)
    ok_all = [r for r in all_rows if r.get('exec_ok')]
    # group by clip for by-draw (any draw success) and at-least-2
    by_clip = {}
    for r in rows:
        by_clip.setdefault(int(r['clip']), []).append(r)
    clips = sorted(by_clip.keys())
    any_success = 0
    atleast2 = 0
    per_clip_success_counts = []
    for c in clips:
        s = sum(1 for r in by_clip[c] if r.get('exec_ok'))
        per_clip_success_counts.append(s)
        if s >= 1:
            any_success += 1
        if s >= 2:
            atleast2 += 1

    def mean_over(rows_list, key):
        vals = [float(r[key]) for r in rows_list if r.get(key) not in ('', None) and np.isfinite(float(r[key]))]
        return float(np.mean(vals)) if vals else float('nan')

    avail_all = [r for r in all_rows if r.get('available')]
    return {
        'arm': arm_name,
        'n_rows': n_all,
        'n_episodes': len(clips),
        'n_draws': len(by_draw),
        'draw0': {
            'exec_ok': int(draw0.get('exec_ok', 0)),
            'exec_success_rate': draw0.get('exec_success_rate', float('nan')),
            'exec_pos_err_mm_max_mean': draw0.get('exec_pos_err_mm_max_mean', float('nan')),
            'exec_rot_err_deg_max_mean': draw0.get('exec_rot_err_deg_max_mean', float('nan')),
            'jerk_rms_rad_s3_mean': draw0.get('jerk_rms_rad_s3_mean', float('nan')),
            'acc_rms_rad_s2_mean': draw0.get('acc_rms_rad_s2_mean', float('nan')),
            'torque_peak_nm_mean': draw0.get('torque_peak_nm_mean', float('nan')),
        },
        'marginal_all10': {
            'n_rollouts': n_all,
            'exec_ok': len(ok_all),
            'exec_success_rate': len(ok_all) / n_all if n_all else float('nan'),
            'exec_pos_err_mm_max_mean': mean_over(avail_all, 'exec_pos_err_mm_max'),
            'exec_rot_err_deg_max_mean': mean_over(avail_all, 'exec_rot_err_deg_max'),
            'jerk_rms_rad_s3_mean': mean_over(avail_all, 'jerk_rms_rad_s3'),
            'acc_rms_rad_s2_mean': mean_over(avail_all, 'acc_rms_rad_s2'),
            'torque_peak_nm_mean': mean_over(avail_all, 'torque_peak_nm'),
        },
        'by_draw_any_success': {
            'n_clips': len(clips),
            'n_clips_with_any_success': any_success,
            'rate': any_success / len(clips) if clips else float('nan'),
        },
        'at_least_2_successes': {
            'n_clips': len(clips),
            'n_clips_with_at_least_2_successes': atleast2,
            'rate': atleast2 / len(clips) if clips else float('nan'),
        },
        'per_clip_success_count': {str(k): int(v) for k, v in zip(clips, per_clip_success_counts)},
        'per_draw': draw_summaries,
    }


def load_source_results_for_existing(arm_name, seed):
    # load existing source summary/ledger for replay comparison
    # source evaluation used draw 0 as default (first sample in q[:,0])
    name_map = {
        'fm_h2_seed211': 'smooth_seed211',
        'fm_h2_seed212': 'smooth_seed212',
        'fm_h2_seed213': 'smooth_seed213',
        'fm_euclid_seed211': 'euclidean_seed211',
        'pcfm_euclid_seed211': 'pcfm_seed211',
    }
    base = name_map.get(arm_name)
    if not base:
        return None
    summ_p = SOURCE / 'results' / f'{base}_physics_summary.json'
    csv_p = SOURCE / 'results' / f'{base}_physics_per_clip.csv'
    out = {}
    if summ_p.exists():
        out['summary'] = json.loads(summ_p.read_text())
    if csv_p.exists():
        with csv_p.open() as f:
            out['rows'] = list(csv.DictReader(f))
    return out


def replay_compare(rows, arm_name):
    src = load_source_results_for_existing(arm_name, None)
    if not src or 'rows' not in src:
        return {'status': 'no_source_rows', 'arm': arm_name}
    draw0 = [r for r in rows if int(r['draw']) == 0]
    draw0_by_clip = {int(r['clip']): r for r in draw0}
    src_rows = src['rows']
    mismatches = []
    matches = 0
    for sr in src_rows:
        clip = int(sr['clip'])
        my = draw0_by_clip.get(clip)
        if my is None:
            mismatches.append({'clip': clip, 'reason': 'missing_my_row'})
            continue
        src_ok = str(sr.get('exec_ok', '')).strip().lower() in ('true', '1')
        my_ok = bool(my.get('exec_ok'))
        # also compare key numeric fields when available
        pos_close = None
        rot_close = None
        try:
            sp = float(sr.get('exec_pos_err_mm_max', 'nan'))
            mp = float(my.get('exec_pos_err_mm_max', 'nan'))
            if np.isfinite(sp) and np.isfinite(mp):
                pos_close = abs(sp - mp) <= 1e-3
        except Exception:
            pass
        try:
            sp = float(sr.get('exec_rot_err_deg_max', 'nan'))
            mp = float(my.get('exec_rot_err_deg_max', 'nan'))
            if np.isfinite(sp) and np.isfinite(mp):
                rot_close = abs(sp - mp) <= 1e-6
        except Exception:
            pass
        ok_match = (src_ok == my_ok)
        if ok_match and (pos_close is None or pos_close) and (rot_close is None or rot_close):
            matches += 1
        else:
            mismatches.append({
                'clip': clip,
                'episode_id': int(sr.get('episode_id', my.get('episode_id', -1))),
                'source_exec_ok': src_ok,
                'replay_exec_ok': my_ok,
                'source_pos_mm': sr.get('exec_pos_err_mm_max'),
                'replay_pos_mm': my.get('exec_pos_err_mm_max'),
                'source_rot_deg': sr.get('exec_rot_err_deg_max'),
                'replay_rot_deg': my.get('exec_rot_err_deg_max'),
                'pos_close': pos_close,
                'rot_close': rot_close,
            })
    return {
        'status': 'match' if not mismatches else 'mismatch',
        'arm': arm_name,
        'n_compared': len(src_rows),
        'n_matches': matches,
        'n_mismatches': len(mismatches),
        'mismatches': mismatches[:20],
        'source_summary_exec_ok': (src.get('summary') or {}).get('exec_ok'),
    }


def compute_diversity(rows, traj_path: Path, data: dict, model, site, link4):
    """Conditional diversity among successful rollouts only.

    Uses planned trajectories (q) from the prediction file for rollouts marked exec_ok.
    Diversity is computed per-clip over successful draws only. Reported as conditional
    on success (selection bias possible); also report coverage.
    """
    traj = load_npz(traj_path)
    q = np.asarray(traj['q'], dtype=np.float64)  # (N, D, 65, 7)
    # map (clip,draw) -> success
    ok_set = {(int(r['clip']), int(r['draw'])) for r in rows if r.get('exec_ok')}
    per_clip = []
    for c in range(q.shape[0]):
        succ_draws = [d for d in range(q.shape[1]) if (c, d) in ok_set]
        if len(succ_draws) < 2:
            per_clip.append({
                'clip': int(c), 'episode_id': int(data['episode_test'][c]),
                'n_success_draws': len(succ_draws),
                'ee_path_rms_mm': float('nan'),
                'elbow_path_rms_mm': float('nan'),
            })
            continue
        # compute FK for successful draws
        ee_list = []
        elbow_list = []
        for d in succ_draws:
            pos, rot, elbow = src_common.fk_full(q[c, d], model, site, link4)
            ee_list.append(np.asarray(pos, dtype=np.float64))
            elbow_list.append(np.asarray(elbow, dtype=np.float64))
        ee = np.stack(ee_list, axis=0)      # (K,65,3)
        el = np.stack(elbow_list, axis=0)
        # pairwise RMS path distance over all frames
        pair_ee = []
        pair_el = []
        for i in range(len(succ_draws)):
            for j in range(i):
                de = ee[i] - ee[j]
                dl = el[i] - el[j]
                pair_ee.append(float(np.sqrt(np.mean(np.sum(de * de, axis=-1))) * 1000.0))
                pair_el.append(float(np.sqrt(np.mean(np.sum(dl * dl, axis=-1))) * 1000.0))
        per_clip.append({
            'clip': int(c), 'episode_id': int(data['episode_test'][c]),
            'n_success_draws': len(succ_draws),
            'ee_path_rms_mm': float(np.mean(pair_ee)),
            'elbow_path_rms_mm': float(np.mean(pair_el)),
        })
    # aggregate only clips with >=2 successful draws
    valid = [r for r in per_clip if np.isfinite(r['ee_path_rms_mm'])]
    def mean(key):
        vals = [r[key] for r in valid if np.isfinite(r[key])]
        return float(np.mean(vals)) if vals else float('nan')
    return {
        'definition': 'Pairwise RMS path distance over successful draws only, using MuJoCo FK of planned trajectories for rollouts marked exec_ok. Conditional on success; not comparable across methods without coverage context.',
        'coverage': {
            'n_clips_total': len(per_clip),
            'n_clips_with_ge2_success': len(valid),
            'coverage_rate_ge2_success': len(valid) / len(per_clip) if per_clip else float('nan'),
        },
        'ee_path_rms_mm_mean_cond_success': mean('ee_path_rms_mm'),
        'elbow_path_rms_mm_mean_cond_success': mean('elbow_path_rms_mm'),
        'per_clip': per_clip,
    }


def paired_metric_rows(rows_by_arm, arm_a, arm_b, metric_fn, label):
    # metric_fn takes list of rows for a clip/draw? We'll do episode-level paired on draw0 and marginal.
    a = {int(r['clip']): r for r in rows_by_arm[arm_a] if int(r['draw']) == 0}
    b = {int(r['clip']): r for r in rows_by_arm[arm_b] if int(r['draw']) == 0}
    common = sorted(set(a) & set(b))
    vals_a, vals_b, eps = [], [], []
    for c in common:
        va = metric_fn(a[c])
        vb = metric_fn(b[c])
        vals_a.append(va); vals_b.append(vb); eps.append(int(a[c]['episode_id']))
    return paired_episode_bootstrap_delta(vals_a, vals_b, eps, n=BOOT_N, seed=SEED)


def marginal_pair_rows(rows_by_arm, arm_a, arm_b, metric_fn):
    # paired by (episode/clip, draw)
    a = {(int(r['clip']), int(r['draw'])): r for r in rows_by_arm[arm_a]}
    b = {(int(r['clip']), int(r['draw'])): r for r in rows_by_arm[arm_b]}
    common = sorted(set(a) & set(b))
    vals_a, vals_b, eps = [], [], []
    for k in common:
        va = metric_fn(a[k]); vb = metric_fn(b[k])
        vals_a.append(va); vals_b.append(vb); eps.append(int(a[k]['episode_id']))
    return paired_episode_bootstrap_delta(vals_a, vals_b, eps, n=BOOT_N, seed=SEED)


def safe_float(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else float('nan')
    except Exception:
        return float('nan')


def metric_success(r):
    return 1.0 if r.get('exec_ok') else 0.0

def metric_pos(r):
    return safe_float(r.get('exec_pos_err_mm_max'))

def metric_rot(r):
    return safe_float(r.get('exec_rot_err_deg_max'))

def metric_jerk(r):
    return safe_float(r.get('jerk_rms_rad_s3'))

def metric_acc(r):
    return safe_float(r.get('acc_rms_rad_s2'))

def metric_torque(r):
    return safe_float(r.get('torque_peak_nm'))


def main():
    t0 = time.time()
    write_status('running', phase='init')
    log('=== Franka reviewer controls start ===')
    log(f'cwd={os.getcwd()} python={sys.executable}')
    log(f'source={SOURCE}')

    # load data/model once in main for planning/diversity/replay checks
    dataset_path = str(SOURCE / 'data/pose_dataset_eval.npz')
    data = src_common.load_pose_dataset(dataset_path)
    model, site, link4 = src_common.load_scene()
    phys_indices = np.asarray(data['physics_test_indices'][:N_EPISODES], dtype=int)
    expected_episodes = [int(data['episode_test'][int(c)]) for c in phys_indices]
    log(f'loaded dataset: n_test={len(data["q_test"])} n_physics={len(phys_indices)}')

    summary = {
        'status': 'running',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'source': str(SOURCE),
        'out_dir': str(OUT_DIR),
        'config': {
            'n_episodes': N_EPISODES,
            'n_draws': N_DRAWS,
            'n_rollouts_per_arm': N_EPISODES * N_DRAWS,
            'max_cpu_workers': MAX_WORKERS,
            'project_workers': PROJECT_WORKERS,
            'bootstrap_n': BOOT_N,
            'bootstrap_seed': SEED,
            'threads': {k: os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']},
            'exec_pos_tol_m': src_eval.EXEC_POS_TOL_M,
            'exec_rot_tol_rad': src_eval.EXEC_ROT_TOL_RAD,
            'exec_rot_tol_deg': math.degrees(src_eval.EXEC_ROT_TOL_RAD),
            'planner': 'MuJoCo rollout via evaluation.physics_clip / mujoco_eval.rollout (source)',
            'data_path': dataset_path,
        },
        'arms': {},
        'errors': [],
    }

    # Step 1: projection
    try:
        write_status('running', phase='projection')
        proj_path = ensure_pcfm_h2_projection()
        summary['projection'] = {
            'status': 'ok',
            'output': str(proj_path),
            'command_log': str(OUT_DIR / 'pcfm_h2_project.log'),
        }
    except Exception as e:
        tb = traceback.format_exc()
        log('PROJECTION ERROR:\n' + tb)
        summary['projection'] = {'status': 'error', 'error': str(e), 'traceback': tb}
        summary['errors'].append(f'projection: {e}')
        # continue? cannot evaluate missing arm; but others can run
        proj_path = OUT_DIR / 'pcfm_h2_seed211.npz'

    # Step 2: evaluate all 6 arms (all 10 draws, fixed 100 episodes)
    all_rows_by_arm = {}
    for arm_name, label, npz_path, arm_seed, kind in ARMS:
        arm_t0 = time.time()
        write_status('running', phase=f'eval:{arm_name}')
        log(f'--- evaluating arm {arm_name} ({label}) path={npz_path}')
        arm_res = {'label': label, 'path': str(npz_path), 'seed': arm_seed, 'kind': kind}
        try:
            if not Path(npz_path).exists():
                raise FileNotFoundError(f'missing prediction file: {npz_path}')
            traj = load_npz(Path(npz_path))
            q = np.asarray(traj['q'])
            arm_res['q_shape'] = list(q.shape)
            arm_res['n_draws_in_file'] = int(q.shape[1])
            arm_res['n_clips'] = int(q.shape[0])
            if q.shape[0] != len(data['q_test']) or q.shape[1] < N_DRAWS:
                raise ValueError(f'unexpected shape {q.shape}')
            # planning metrics on 331*10
            arm_res['planning'] = compute_planning_metrics(traj, data, model, site, link4)

            # rollout eval: all 10 draws on fixed 100 episodes
            tasks = []
            for c in phys_indices:
                for d in range(N_DRAWS):
                    tasks.append((arm_name, arm_seed, str(npz_path), int(c), int(d)))
            log(f'{arm_name}: submitting {len(tasks)} rollouts ({len(phys_indices)} episodes x {N_DRAWS} draws) workers={MAX_WORKERS}')

            rows = []
            # Use ProcessPoolExecutor with per-worker cached data/model
            with ProcessPoolExecutor(max_workers=MAX_WORKERS, initializer=_worker_init, initargs=(dataset_path,)) as ex:
                futs = [ex.submit(_eval_one, t) for t in tasks]
                done = 0
                for fut in as_completed(futs):
                    row = fut.result()
                    rows.append(row)
                    done += 1
                    if done % 500 == 0 or done == len(tasks):
                        ok = sum(1 for r in rows if r.get('exec_ok'))
                        log(f'{arm_name}: progress {done}/{len(tasks)} ok_so_far={ok}')

            # sort for determinism
            rows.sort(key=lambda r: (int(r['draw']), int(r['clip'])))
            all_rows_by_arm[arm_name] = rows
            arm_res['rollout_rows'] = len(rows)
            arm_res['rollout_summary'] = summarize_arm(rows, arm_name)
            arm_res['elapsed_s'] = time.time() - arm_t0

            # replay compare against source for existing arms
            if arm_name in EXPECTED_DRAW0:
                arm_res['replay_vs_source'] = replay_compare(rows, arm_name)
                arm_res['expected_draw0_exec_ok'] = EXPECTED_DRAW0[arm_name]
                arm_res['actual_draw0_exec_ok'] = arm_res['rollout_summary']['draw0']['exec_ok']
                arm_res['draw0_matches_expected'] = (arm_res['actual_draw0_exec_ok'] == arm_res['expected_draw0_exec_ok'])

            # save per-arm rows
            arm_csv = OUT_DIR / f'{arm_name}_rollouts.csv'
            with arm_csv.open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            arm_res['rollout_csv'] = str(arm_csv)

            log(f'{arm_name}: done elapsed={arm_res["elapsed_s"]:.1f}s draw0={arm_res["rollout_summary"]["draw0"]["exec_ok"]}/100 marginal={arm_res["rollout_summary"]["marginal_all10"]["exec_ok"]}/{N_EPISODES*N_DRAWS}')
        except Exception as e:
            tb = traceback.format_exc()
            log(f'ARM ERROR {arm_name}:\n{tb}')
            arm_res['status'] = 'error'
            arm_res['error'] = str(e)
            arm_res['traceback'] = tb
            summary['errors'].append(f'{arm_name}: {e}')
        else:
            arm_res['status'] = 'ok'
        summary['arms'][arm_name] = arm_res

    # Step 3: write combined ledger
    write_status('running', phase='ledger')
    all_rows = []
    for arm_name in [a[0] for a in ARMS]:
        all_rows.extend(all_rows_by_arm.get(arm_name, []))
    if all_rows:
        with LEDGER_PATH.open('w', newline='') as f:
            # stable column order
            cols = ['arm','arm_seed','episode_id','clip','draw','available','exec_ok','finite',
                    'exec_pos_err_mm_max','exec_rot_err_deg_max','acc_rms_rad_s2','jerk_rms_rad_s3',
                    'torque_rms_nm','torque_peak_nm','torque_sat_pct','trajectory_mismatch',
                    'trajectory_grid_mismatch_max','anomaly','error']
            w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
            w.writeheader()
            for r in all_rows:
                w.writerow(r)
        log(f'wrote ledger: {LEDGER_PATH} rows={len(all_rows)}')

    # Step 4: diversity (conditional on success)
    write_status('running', phase='diversity')
    diversity = {}
    for arm_name, label, npz_path, arm_seed, kind in ARMS:
        rows = all_rows_by_arm.get(arm_name)
        if not rows or not Path(npz_path).exists():
            diversity[arm_name] = {'status': 'missing'}
            continue
        try:
            diversity[arm_name] = compute_diversity(rows, Path(npz_path), data, model, site, link4)
            # save per-clip
            div_csv = OUT_DIR / f'{arm_name}_diversity_per_clip.csv'
            per_clip = diversity[arm_name].pop('per_clip')
            with div_csv.open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(per_clip[0].keys()))
                w.writeheader(); w.writerows(per_clip)
            diversity[arm_name]['per_clip_csv'] = str(div_csv)
        except Exception as e:
            diversity[arm_name] = {'status': 'error', 'error': str(e), 'traceback': traceback.format_exc()}
    summary['diversity_conditional_on_success'] = diversity

    # Step 5: paired bootstrap comparisons
    write_status('running', phase='bootstrap')
    comparisons = {}
    def add_comparison(name, arm_a, arm_b):
        if arm_a not in all_rows_by_arm or arm_b not in all_rows_by_arm:
            comparisons[name] = {'status': 'missing_arm'}
            return
        comp = {'arm_a': arm_a, 'arm_b': arm_b, 'definition': 'delta = A - B. Episodes clustered; marginal pairs clustered by episode. Success is 1/0.'}
        metrics = {
            'success': metric_success,
            'exec_pos_err_mm_max': metric_pos,
            'exec_rot_err_deg_max': metric_rot,
            'jerk_rms_rad_s3': metric_jerk,
            'acc_rms_rad_s2': metric_acc,
            'torque_peak_nm': metric_torque,
        }
        comp['draw0'] = {}
        comp['marginal_all10'] = {}
        for mname, mfn in metrics.items():
            comp['draw0'][mname] = paired_metric_rows(all_rows_by_arm, arm_a, arm_b, mfn, mname)
            comp['marginal_all10'][mname] = marginal_pair_rows(all_rows_by_arm, arm_a, arm_b, mfn)
        # per-draw success deltas
        comp['per_draw_success_delta'] = {}
        for d in range(N_DRAWS):
            a = {int(r['clip']): r for r in all_rows_by_arm[arm_a] if int(r['draw']) == d}
            b = {int(r['clip']): r for r in all_rows_by_arm[arm_b] if int(r['draw']) == d}
            common = sorted(set(a) & set(b))
            vals_a = [metric_success(a[c]) for c in common]
            vals_b = [metric_success(b[c]) for c in common]
            eps = [int(a[c]['episode_id']) for c in common]
            comp['per_draw_success_delta'][str(d)] = paired_episode_bootstrap_delta(vals_a, vals_b, eps, n=BOOT_N, seed=SEED)
        comparisons[name] = comp

    add_comparison('pcfm_h2_minus_fm_h2_seed211', 'pcfm_h2_seed211', 'fm_h2_seed211')
    add_comparison('pcfm_h2_minus_pcfm_euclid_seed211', 'pcfm_h2_seed211', 'pcfm_euclid_seed211')
    # also useful circuit reference
    add_comparison('fm_h2_minus_fm_euclid_seed211', 'fm_h2_seed211', 'fm_euclid_seed211')
    summary['paired_comparisons'] = comparisons

    # Step 6: 2x2 circuit (seed211)
    circuit = {}
    def get_rate(arm, key_path):
        # key_path like ('draw0','exec_success_rate')
        d = summary['arms'].get(arm, {}).get('rollout_summary', {})
        x = d
        for k in key_path:
            if not isinstance(x, dict):
                return float('nan')
            x = x.get(k)
        return safe_float(x)
    for metric_name, path in [('draw0_success', ('draw0','exec_success_rate')),
                              ('marginal_all10_success', ('marginal_all10','exec_success_rate')),
                              ('by_draw_any_success', ('by_draw_any_success','rate')),
                              ('at_least_2_successes', ('at_least_2_successes','rate'))]:
        fm_h2 = get_rate('fm_h2_seed211', path)
        fm_e = get_rate('fm_euclid_seed211', path)
        pcfm_h2 = get_rate('pcfm_h2_seed211', path)
        pcfm_e = get_rate('pcfm_euclid_seed211', path)
        circuit[metric_name] = {
            'fm_h2': fm_h2,
            'fm_euclid': fm_e,
            'pcfm_h2': pcfm_h2,
            'pcfm_euclid': pcfm_e,
            'delta_pcfm_minus_fm_under_h2': pcfm_h2 - fm_h2 if np.isfinite(pcfm_h2) and np.isfinite(fm_h2) else float('nan'),
            'delta_h2_minus_euclid_under_pcfm': pcfm_h2 - pcfm_e if np.isfinite(pcfm_h2) and np.isfinite(pcfm_e) else float('nan'),
            'delta_h2_minus_euclid_under_fm': fm_h2 - fm_e if np.isfinite(fm_h2) and np.isfinite(fm_e) else float('nan'),
        }
    summary['circuit_2x2_seed211'] = circuit

    # Step 7: replay/consistency checks summary
    replay = {}
    for arm_name in EXPECTED_DRAW0:
        arm = summary['arms'].get(arm_name, {})
        replay[arm_name] = {
            'expected_draw0_exec_ok': EXPECTED_DRAW0[arm_name],
            'actual_draw0_exec_ok': arm.get('actual_draw0_exec_ok'),
            'draw0_matches_expected': arm.get('draw0_matches_expected'),
            'replay_vs_source': arm.get('replay_vs_source'),
        }
    summary['replay_checks'] = replay

    # Final status
    ok = len(summary['errors']) == 0 and all(summary['arms'].get(a[0], {}).get('status') == 'ok' for a in ARMS)
    summary['status'] = 'ok' if ok else 'completed_with_errors'
    summary['elapsed_s'] = time.time() - t0
    summary['ledger_csv'] = str(LEDGER_PATH)
    summary['notes'] = [
        'Rollouts use evaluation.physics_clip from source, with one-draw slicing so draw0 inside routine matches.',
        'All 10 draws evaluated on the same fixed 100 MuJoCo episodes (physics_test_indices[:100]) for every arm.',
        'No training or PCFM regeneration performed; PCFM+H2 is a projection of existing raw_pcfm_seed211.npz.',
        'Diversity is conditional on successful rollouts only and uses planned trajectories from prediction files; coverage reported.',
        'Bootstrap clusters by episode (100 episodes). Marginal paired bootstrap clusters by episode for (episode,draw) pairs.',
        'Existing deterministic-arm draw0 counts from prior source results are used as replay targets; no new single-draw reruns of other arms were required.',
    ]

    with SUMMARY_PATH.open('w') as f:
        json.dump(summary, f, indent=2)
    log(f'WROTE summary: {SUMMARY_PATH}')
    log(f'STATUS={summary["status"]} elapsed={summary["elapsed_s"]:.1f}s errors={len(summary["errors"])}')
    write_status(summary['status'], elapsed_s=summary['elapsed_s'], errors=len(summary['errors']))
    return 0 if ok else 2


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as e:
        tb = traceback.format_exc()
        try:
            log('FATAL:\n' + tb)
            write_status('fatal', error=str(e))
            if SUMMARY_PATH.exists():
                s = json.loads(SUMMARY_PATH.read_text())
            else:
                s = {}
            s['status'] = 'fatal'
            s['fatal_error'] = str(e)
            s['fatal_traceback'] = tb
            SUMMARY_PATH.write_text(json.dumps(s, indent=2))
        except Exception:
            pass
        raise
