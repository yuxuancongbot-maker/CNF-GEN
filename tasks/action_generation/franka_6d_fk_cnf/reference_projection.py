"""Independent CPU numerical reference for the EE-motion FK-CNF projection layer.

This is a *numerical reference of the solver only*.  It projects several
input-only priors (constant q0, a feasible single-IK spline, and a fixed-seed
perturbed version of the latter) onto the four 6D anchor targets with SciPy
SLSQP in the equivalent 28-dimensional anchor joint space.  It performs no
fitting, never looks at hidden future joint labels, uses no GPU, and is NOT
evidence of trained flow-matching quality.

Math
----
Let c[k] (k=0..23) be the seven joint coefficients of the clamped cubic
B-spline; c[0] is clamped to q0 and beta = c[1:] is the 23x7 free block.  At
the four anchor frames u = [16,32,48,64]/64 the joint angles are

    a_j = A[:,0] * q0[j] + E_j @ beta_j,   E_j = A[:,1:],  A = design matrix.

Stacking joints gives a = const + E @ beta with E (28 x 161) full row rank.
Minimizing the unstandardized control norm 1/2 ||beta-beta_prior||^2 subject
to reaching anchor joint values a is equivalent to

    min_a 1/2 (a-a_prior)^T G^{-1} (a-a_prior),  G = E E^T,

and the minimum-norm coefficients are recovered by
beta* = beta_prior + E^T G^{-1} (a* - a_prior).  The 24 equality residuals are
[p(q)-p_target, Log(R_target^T R(q))^vee] at the four anchors, evaluated with
the independent MuJoCo FK from eval_common.  Jacobians use central differences
of that same FK (a MuJoCo-site-Jacobian variant would be mathematically
equivalent at a converged solution).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import scipy
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from franka_paths import POSE_DATASET, input_file
from eval_common import (
    DT, DURATION, N_COEFF, POS, ROOT,
    fk_full, load_pose_dataset, load_scene, model_hash, rotation_error,
)

TOL = 1e-6                # required anchor tolerance (m and rad)
FD_EPS = 1e-6             # central finite-difference step (rad, dimensionless)
MAX_ITER = 100
N_RETRIES = 2
REFINE_STEPS = 40
PERTURB_SEED = 211        # fixed seed; diagnostic condition only
PERTURB_SIGMA = 0.01      # rad, small coefficient perturbation
IK_POS_TOL = 1e-3         # m, feasibility screen for saved IK controls
IK_ROT_TOL = 1e-2         # rad, feasibility screen for saved IK controls
BAD = 1e30                # finite JSON sentinel for non-finite diagnostics
IK_PRED = input_file("predictions/ee_ik_single_seed211.npz")

CONDITIONS = ('constant_q0', 'ik_single_seed211',
              'ik_single_seed211_perturbed_diagnostic')


# --------------------------------------------------------------------------- #
# Basis / metric construction
# --------------------------------------------------------------------------- #
def build_basis():
    """B-spline node vector, per-anchor design matrix and 28-d metric."""
    from eval_common import KNOTS

    u = np.asarray(POS, dtype=float) * DT / DURATION
    A = BSpline.design_matrix(u, KNOTS, 3).toarray()          # (4,24)
    if not np.allclose(A.sum(axis=1), 1.0):
        raise ValueError('B-spline basis does not partition unity at anchors')
    Ej = A[:, 1:]                                             # (4,23)
    if np.linalg.matrix_rank(Ej) != 4:
        raise ValueError('free anchor design matrix is rank deficient')
    Gj = Ej @ Ej.T
    Ginvj = np.linalg.inv(Gj)
    E = np.kron(np.eye(7), Ej)                                # (28,161)
    G = np.kron(np.eye(7), Gj)                                # (28,28)
    Ginv = np.kron(np.eye(7), Ginvj)
    return {'u': u, 'A': A, 'E': E, 'G': G, 'Ginv': Ginv,
            'rank': int(np.linalg.matrix_rank(E)),
            'cond_G': float(np.linalg.cond(G))}


# --------------------------------------------------------------------------- #
# Projection of one clip / one prior
# --------------------------------------------------------------------------- #
def max_abs(x):
    """Largest |entry| as a finite float (BAD sentinel if non-finite)."""
    x = np.asarray(x, dtype=float)
    v = float(np.max(np.abs(x))) if x.size and np.isfinite(x).all() else BAD
    return v if np.isfinite(v) else BAD


class ClipProblem:
    """Equality residuals and their central-FD Jacobian for one test clip."""

    def __init__(self, clip, data, scene, basis):
        self.clip = int(clip)
        self.q0 = np.asarray(data['q_test'][clip, 0], dtype=float)
        self.p_target = np.asarray(data['p_test'][clip, POS], dtype=float)
        self.R_target = np.asarray(data['R_test'][clip, POS], dtype=float)
        self.model, self.site, self.link4 = scene
        self.A, self.E, self.G, self.Ginv = (
            basis['A'], basis['E'], basis['G'], basis['Ginv'])
        self.const = np.concatenate([self.A[:, 0] * self.q0[j] for j in range(7)])

    def residuals_batch(self, a_batch):
        """g(a) for a_batch of shape (K,28); a is joint-major (7 blocks of 4)."""
        X = np.asarray(a_batch, dtype=float)
        K = len(X)
        nodes = X.reshape(K, 7, 4).transpose(0, 2, 1).reshape(K * 4, 7)
        pos, rot, _ = fk_full(nodes, self.model, self.site, self.link4)
        pos = pos.reshape(K, 4, 3)
        rot = rot.reshape(K, 4, 3, 3)
        # SO(3) log of R_target^T R(q), per anchor.
        M = self.R_target[None].transpose(0, 1, 3, 2) @ rot
        e_rot = Rotation.from_matrix(M.reshape(-1, 3, 3)).as_rotvec().reshape(K, 4, 3)
        return np.stack([pos - self.p_target[None], e_rot], axis=2).reshape(K, 24)

    def cons(self, a):
        return self.residuals_batch(a[None])[0]

    def ik_draw_info(self, c):
        """Independently verify a saved IK spline at the four anchor frames."""
        a = np.concatenate([self.A @ c[:, j] for j in range(7)])
        pos, rot, _ = fk_full(a.reshape(7, 4).T, self.model, self.site, self.link4)
        pe = np.max(np.linalg.norm(pos - self.p_target, axis=1))
        re = max(rotation_error(rot[k], self.R_target[k]) for k in range(4))
        return {'pos_err_m': float(pe), 'rot_err_rad': float(re),
                'feasible': bool(pe <= IK_POS_TOL and re <= IK_ROT_TOL)}

    def jac(self, a):
        X = np.repeat(a[None], 2 * 28, axis=0)
        for k in range(28):
            X[2 * k, k] += FD_EPS
            X[2 * k + 1, k] -= FD_EPS
        C = self.residuals_batch(X)
        return ((C[0::2] - C[1::2]) / (2.0 * FD_EPS)).T   # (24,28)

    def solve(self, c_prior, restart=None):
        """Project free spline coefficients c_prior[1:] onto the anchor targets.

        ``restart`` is an optional finite anchor vector used as the start of
        the first retry (e.g. the constant-q0 solution for a hard IK prior).
        """
        beta_prior = np.concatenate([c_prior[1:, j] for j in range(7)])
        a_prior = self.const + self.E @ beta_prior
        obj = lambda a: 0.5 * float((a - a_prior) @ self.Ginv @ (a - a_prior))
        obj_grad = lambda a: self.Ginv @ (a - a_prior)
        constraint = {'type': 'eq', 'fun': self.cons, 'jac': self.jac}

        attempts, x = [], a_prior.copy()
        for k in range(N_RETRIES + 1):
            if not np.isfinite(x).all():
                x = a_prior.copy()
            if k == 1 and restart is not None:
                x = np.asarray(restart, dtype=float).copy()
            opts = {'maxiter': MAX_ITER * (k + 1), 'ftol': 1e-12 / (10.0 ** k)}
            res = minimize(obj, x, jac=obj_grad, method='SLSQP',
                           constraints=[constraint], options=opts)
            cand = np.asarray(res.x, dtype=float)
            if np.isfinite(cand).all():
                x = cand
            eq = max_abs(self.cons(x))
            attempts.append({'attempt': k, 'success': bool(res.success),
                             'nit': int(res.nit), 'eq': eq})
            if eq <= TOL:
                break

        refined = False
        if eq > TOL:
            # Damped SQP refinement: min 1/2 d^T G^{-1} d s.t. J d = -g.
            for _ in range(REFINE_STEPS):
                g = self.cons(x)
                cur = max_abs(g)
                if cur > 1e12 or cur <= TOL:
                    break
                J = self.jac(x)
                if not np.isfinite(J).all():
                    break
                try:
                    step = -self.G @ J.T @ np.linalg.solve(
                        J @ self.G @ J.T + 1e-12 * np.eye(24), g)
                except np.linalg.LinAlgError:
                    break
                alpha, improved = 1.0, False
                for _ in range(12):
                    trial = x + alpha * step
                    if max_abs(self.cons(trial)) < cur:
                        x, improved = trial, True
                        break
                    alpha *= 0.5
                if not improved:
                    break
            refined = True

        a_star = x.copy()
        g = self.cons(a_star)
        J = self.jac(a_star)
        grad = self.Ginv @ (a_star - a_prior)
        eq_res = max_abs(g)
        # SciPy SLSQP via minimize() does not expose multipliers here: estimate
        # them by least squares from stationarity grad + J^T lambda = 0.
        try:
            if np.isfinite(J).all() and np.isfinite(grad).all():
                lam = -np.linalg.lstsq(J.T, grad, rcond=None)[0]
                stat_res = max_abs(grad + J.T @ lam)
            else:
                stat_res = BAD
        except np.linalg.LinAlgError:
            stat_res = BAD

        # Recover the 24x7 coefficients from the anchor solution.
        beta = beta_prior + self.E.T @ self.Ginv @ (a_star - a_prior)
        c = np.vstack([self.q0, beta.reshape(7, 23).T])
        a_check = np.concatenate([self.A @ c[:, j] for j in range(7)])
        recov = max_abs(a_check - a_star)
        pe, re = BAD, BAD
        if np.isfinite(a_check).all():
            try:
                nodes = a_check.reshape(7, 4).T
                pos, rot, _ = fk_full(nodes, self.model, self.site, self.link4)
                pe = max_abs(np.linalg.norm(pos - self.p_target, axis=1))
                re = max(Rotation.from_matrix(
                    self.R_target[k].T @ rot[k]).magnitude() for k in range(4))
            except (ValueError, FloatingPointError):
                pass
        change = c[1:] - c_prior[1:]

        return {
            'clip': self.clip,
            'anchor_ok': bool(pe <= TOL and re <= TOL),
            'anchor_pos_err_m': pe,
            'anchor_rot_err_rad': re,
            'prior_anchor_eq_res': max_abs(self.cons(a_prior)),
            'eq_res': eq_res,
            'stationarity_res': stat_res,
            'kkt_res': max(eq_res, stat_res),
            'recovery_dev_rad': recov,
            'objective': float(obj(a_star)) if np.isfinite(a_star).all() else BAD,
            'coef_change_rms_rad': float(np.sqrt(np.mean(change ** 2)))
            if np.isfinite(change).all() else BAD,
            'slsqp_attempts': len(attempts),
            'retries': len(attempts) - 1,
            'nit': attempts[-1]['nit'],
            'slsqp_success_last': attempts[-1]['success'],
            'refined': bool(refined),
            'attempts': attempts,
            '_a_star': a_star.copy(),
        }


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def aggregate(rows):
    ok = [r['anchor_ok'] for r in rows]
    solved = [r for r in rows if 'skip_reason' not in r]
    num = solved or rows   # numeric stats exclude skipped (BAD sentinel) rows
    return {
        'clips': len(rows),
        'anchor_tolerance_m_rad': TOL,
        'reached': int(sum(ok)),
        'failed': int(len(ok) - sum(ok)),
        'failed_clips': [r['clip'] for r in rows if not r['anchor_ok']],
        'solved': len(solved),
        'skipped': len(rows) - len(solved),
        'slsqp_failures_last': sum(not r['slsqp_success_last'] for r in rows),
        'refines': sum(r['refined'] for r in rows),
        'retries_total': sum(r['retries'] for r in rows),
        'max_retries_single': max(r['retries'] for r in rows),
        'max_iterations': max(r['nit'] for r in num),
        'max_eq_res': max(r['eq_res'] for r in num),
        'max_stationarity_res': max(r['stationarity_res'] for r in num),
        'max_kkt_res': max(r['kkt_res'] for r in num),
        'max_anchor_pos_err_m': max(r['anchor_pos_err_m'] for r in num),
        'max_anchor_rot_err_rad': max(r['anchor_rot_err_rad'] for r in num),
        'max_recovery_dev_rad': max(r['recovery_dev_rad'] for r in num),
        'mean_obj': float(np.mean([r['objective'] for r in num])),
        'mean_coef_change_rms_rad': float(np.mean([r['coef_change_rms_rad'] for r in num])),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=POSE_DATASET)
    p.add_argument('--predictions', type=Path, default=IK_PRED)
    p.add_argument('--out', type=Path, default=ROOT / 'results' / 'reference_projection.json')
    p.add_argument('--limit', type=int, default=0, help='debug: only first N clips')
    args = p.parse_args()

    t0 = time.time()
    data = load_pose_dataset(args.dataset)
    scene = load_scene()
    basis = build_basis()
    n_clip = len(data['q_test'])
    if args.limit:
        n_clip = min(n_clip, args.limit)

    ik = None
    if args.predictions.exists():
        with np.load(args.predictions, allow_pickle=False) as z:
            ik = np.asarray(z['controls'], dtype=float)
    else:
        print(f'NOTE: {args.predictions} not found; IK conditions skipped', flush=True)

    active = list(CONDITIONS)
    if ik is None:
        active = [c for c in active if not c.startswith('ik_')]

    rng = np.random.default_rng(PERTURB_SEED)

    def skipped(clip, reason):
        return {'clip': clip, 'anchor_ok': False, 'skip_reason': reason,
                'anchor_pos_err_m': BAD, 'anchor_rot_err_rad': BAD,
                'prior_anchor_eq_res': BAD, 'eq_res': BAD,
                'stationarity_res': BAD, 'kkt_res': BAD,
                'recovery_dev_rad': BAD, 'objective': BAD,
                'coef_change_rms_rad': BAD, 'slsqp_attempts': 0,
                'retries': 0, 'nit': 0, 'slsqp_success_last': False,
                'refined': False, 'attempts': []}

    rows = {name: [] for name in active}
    no_feasible = []
    for clip in range(n_clip):
        prob = ClipProblem(clip, data, scene, basis)
        noise = rng.normal(0.0, PERTURB_SIGMA, (N_COEFF - 1, 7))
        restart = None
        rec = prob.solve(np.tile(prob.q0, (N_COEFF, 1)))
        restart = rec.pop('_a_star')
        rows['constant_q0'].append(rec)

        if ik is not None:
            draw, info = None, None
            for d in range(ik.shape[1]):
                cand = prob.ik_draw_info(ik[clip, d])
                if cand['feasible']:
                    draw, info = d, cand
                    break
            if draw is None:
                no_feasible.append(clip)
                for name in ('ik_single_seed211', 'ik_single_seed211_perturbed_diagnostic'):
                    if name in rows:
                        rows[name].append(skipped(clip, 'no_feasible_ik_draw'))
            else:
                base = ik[clip, draw].copy()
                for name, c_prior in (
                        ('ik_single_seed211', base),
                        ('ik_single_seed211_perturbed_diagnostic',
                         np.vstack([base[0], base[1:] + noise]))):
                    if name not in rows:
                        continue
                    r = prob.solve(c_prior, restart=restart)
                    r.pop('_a_star')
                    r.update({'ik_draw': int(draw),
                              'ik_draw_pos_err_m': info['pos_err_m'],
                              'ik_draw_rot_err_rad': info['rot_err_rad']})
                    rows[name].append(r)
        if (clip + 1) % 50 == 0:
            print(f'{clip + 1}/{n_clip} clips', flush=True)

    summary = {name: aggregate(rows[name]) for name in active}
    result = {
        'title': 'Independent CPU numerical reference of the FK-CNF projection layer',
        'disclaimer': ('This reference only verifies the 28-d anchor-space '
                       'projection solver. It is NOT evidence of trained '
                       'flow-matching quality; no model was fitted or evaluated.'),
        'method': {
            'solver': 'scipy.optimize.minimize(method=SLSQP)',
            'variables': 28, 'equalities': 24,
            'objective': '1/2 (a-a_prior)^T inv(E E^T) (a-a_prior), E from free B-spline columns at frames 16/32/48/64',
            'coefficient_recovery': 'beta* = beta_prior + E^T inv(E E^T) (a* - a_prior)',
            'residuals': ['p(q)-p_target (m)', 'Log(R_target^T R(q))^vee (rad)'],
            'fk': 'independent eval_common.fk_full (site_xpos / site_xmat)',
            'jacobian': f'central difference, step {FD_EPS:g} rad',
            'anchor_tolerance_m_rad': TOL,
            'retries': f'up to {N_RETRIES} SLSQP re-solves + damped SQP refinement',
            'kkt': 'grad + J^T lambda = 0 with lambda from least squares (SLSQP multipliers unavailable via minimize)',
            'ik_prior': ('first independently FK-verified feasible draw (<=1 mm, <=1e-2 rad) '
                         'of ee_ik_single_seed211.npz; perturbed prior uses fixed-seed '
                         f'N(0,{PERTURB_SIGMA}) rad noise on the 23x7 free coefficients'),
            'inputs_used': 'q0 and the four anchor (p,R) labels only; hidden future q never read',
        },
        'environment': {
            'python': platform.python_version(),
            'executable': sys.executable,
            'numpy': np.__version__, 'scipy': scipy.__version__, 'mujoco': mujoco.__version__,
            'scene_sha256': model_hash(),
            'dataset': str(args.dataset),
            'ik_predictions': str(args.predictions) if ik is not None else None,
            'knots': 'eval_common.KNOTS',
            'anchor_frames': POS.tolist(),
            'DT_s': DT, 'DURATION_s': DURATION,
            'n_coeff_per_joint': N_COEFF, 'E_rank': basis['rank'], 'cond_EEt': basis['cond_G'],
            'perturb_seed': PERTURB_SEED, 'perturb_sigma_rad': PERTURB_SIGMA,
            'elapsed_s': time.time() - t0,
        },
        'conditions': summary,
        'clips_without_feasible_ik_draw': no_feasible,
        'per_clip': {name: rows[name] for name in active},
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    for name in active:
        s = summary[name]
        print(f'{name}: reached {s["reached"]}/{s["clips"]}, failed {s["failed"]}, '
              f'max_eq {s["max_eq_res"]:.2e}, max_kkt {s["max_kkt_res"]:.2e}, '
              f'retries {s["retries_total"]}', flush=True)
    print('wrote', args.out, flush=True)


if __name__ == '__main__':
    main()
