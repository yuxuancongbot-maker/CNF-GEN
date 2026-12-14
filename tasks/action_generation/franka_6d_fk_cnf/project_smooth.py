#!/usr/bin/env python3
"""Bounded H2-smooth anchor projection for EE pose-motion B-spline controls.

Implements PLAN.md: 28-d anchor-joint SLSQP with physical joint bounds,
warm retries, 65-frame bound audit, and exact convex repair QP.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import Bounds, LinearConstraint, minimize

from franka_paths import POSE_DATASET
from eval_common import (
    DT, DURATION, KNOTS, N_COEFF, POS, ROOT as FK_ROOT, TORQUE_LIMITS,
    fk_full, load_pose_dataset, load_scene, physical_joint_limits,
)
from reference_projection import (  # noqa: E402
    BAD, FD_EPS, MAX_ITER, N_RETRIES, REFINE_STEPS, TOL,
    ClipProblem, build_basis as build_ref_basis, max_abs,
)

THIS_DIR = Path(__file__).resolve().parent

ANCHOR_U = np.asarray(POS, dtype=float) * DT / DURATION
T_SEC = np.arange(65, dtype=float) * DT
U_GRID = T_SEC / DURATION
ANCHOR_SET = set(int(x) for x in POS)


def log(msg: str, log_path: str | Path | None = None) -> None:
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    line = f'[{ts}] {msg}'
    print(line, flush=True)
    if log_path:
        p = Path(log_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('a', encoding='utf-8') as f:
            f.write(line + '\n')


def build_bspline_mats(derivative_order: int = 2):
    """Return (B65, B_anchor, D0, Df, Qw) for the clamped cubic B-spline."""
    B65 = BSpline.design_matrix(U_GRID, KNOTS, 3).toarray()
    Banch = BSpline.design_matrix(ANCHOR_U, KNOTS, 3).toarray()
    n_basis = 24
    derivatives = np.empty((65, n_basis), dtype=float)
    for k in range(n_basis):
        c = np.zeros(n_basis)
        c[k] = 1.0
        spl = BSpline(KNOTS, c, 3)
        derivatives[:, k] = spl.derivative(derivative_order)(U_GRID) / DURATION**derivative_order
    D0 = derivatives[:, :1]
    Df = derivatives[:, 1:]
    w = np.full(65, DT, dtype=float)
    w[0] *= 0.5
    w[-1] *= 0.5
    return B65, Banch, D0, Df, w


def smooth_matrices(lam: float, D0: np.ndarray, Df: np.ndarray, Qw: np.ndarray):
    WDf = Df * Qw[:, None]
    H = Df.T @ WDf
    M = np.eye(23) + float(lam) * H
    Minv = np.linalg.inv(M)
    WD0 = D0 * Qw[:, None]
    DfT_Q_D0 = Df.T @ WD0
    Minv_DfT_Q_D0 = Minv @ DfT_Q_D0
    return {'M': M, 'Minv': Minv, 'H': H, 'Minv_DfT_Q_D0': Minv_DfT_Q_D0, 'lam': float(lam)}


def build_smooth_basis(Banch: np.ndarray, smat: dict):
    Ef = Banch[:, 1:]
    Minv = smat['Minv']
    Minv_Et = Minv @ Ef.T
    Gj = Ef @ Minv_Et
    Ginvj = np.linalg.inv(Gj)
    E = np.kron(np.eye(7), Ef)
    G = np.kron(np.eye(7), Gj)
    Ginv = np.kron(np.eye(7), Ginvj)
    return {
        'A': Banch, 'Ef': Ef, 'E': E, 'G': G, 'Ginv': Ginv,
        'Gj': Gj, 'Ginvj': Ginvj, 'Minv_Et': Minv_Et,
        'rank_E': int(np.linalg.matrix_rank(Ef)),
        'rank_G': int(np.linalg.matrix_rank(Gj)),
        'cond_G': float(np.linalg.cond(Gj)),
        'rank_M': int(np.linalg.matrix_rank(smat['M'])),
        'cond_M': float(np.linalg.cond(smat['M'])),
    }


def c_star_for_prior(c_prior: np.ndarray, q0: np.ndarray, smat: dict) -> np.ndarray:
    c_hat = np.asarray(c_prior[1:, :], dtype=float)
    q0 = np.asarray(q0, dtype=float)
    corr = smat['Minv_DfT_Q_D0'] * q0[None, :] * smat['lam']
    return smat['Minv'] @ c_hat - corr


def joint_major_bounds(jnt_range: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    jr = np.asarray(jnt_range, dtype=float)
    lb = np.repeat(jr[:, 0], 4).astype(float)
    ub = np.repeat(jr[:, 1], 4).astype(float)
    return lb, ub


def anchor_vec_from_controls(c: np.ndarray, A: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=float)
    return np.concatenate([A @ c[:, j] for j in range(7)])


def controls_from_anchor_vec(a: np.ndarray, c_star: np.ndarray, q0: np.ndarray, sbasis: dict) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    c_free = np.array(c_star, dtype=float, copy=True)
    a_star_prior = np.concatenate([
        sbasis['A'][:, 0] * q0[j] + sbasis['Ef'] @ c_star[:, j] for j in range(7)
    ])
    for j in range(7):
        aj = a[j * 4:(j + 1) * 4]
        aj_prior = a_star_prior[j * 4:(j + 1) * 4]
        c_free[:, j] = c_star[:, j] + sbasis['Minv_Et'] @ (sbasis['Ginvj'] @ (aj - aj_prior))
    return np.vstack([np.asarray(q0, dtype=float), c_free])


def check_controls_bounds(c: np.ndarray, jnt_range: np.ndarray, B65: np.ndarray, tol: float = 1e-9):
    c = np.asarray(c, dtype=float)
    q = B65 @ c  # (65,7)
    lo = jnt_range[:, 0][None, :]
    hi = jnt_range[:, 1][None, :]
    below = lo - q
    above = q - hi
    max_below = float(np.max(below)) if below.size else 0.0
    max_above = float(np.max(above)) if above.size else 0.0
    viol = (q < lo - tol) | (q > hi + tol)
    viol_count = int(np.count_nonzero(viol))
    ctrl_lo = jnt_range[:, 0][None, :]
    ctrl_hi = jnt_range[:, 1][None, :]
    ctrl_viol = (c < ctrl_lo - tol) | (c > ctrl_hi + tol)
    return {
        'q': q,
        'ok': viol_count == 0 and bool(np.isfinite(q).all()),
        'violation_count': viol_count,
        'max_below': max_below,
        'max_above': max_above,
        'max_abs_violation': float(max(max_below, max_above, 0.0)),
        'control_violation_count': int(np.count_nonzero(ctrl_viol)),
        'q_min': float(np.min(q)) if np.isfinite(q).any() else BAD,
        'q_max': float(np.max(q)) if np.isfinite(q).any() else BAD,
    }


def _anchor_active_columns(Banch: np.ndarray, tol: float = 1e-12):
    # For each anchor row, columns with nonzero basis.
    cols = []
    for i in range(Banch.shape[0]):
        nz = np.where(np.abs(Banch[i]) > tol)[0]
        cols.append(nz.tolist())
    return cols


def feasible_repair_init(q0: np.ndarray, anchor_angles: np.ndarray, Banch: np.ndarray, jnt_range: np.ndarray):
    """Feasible init for repair QP: active spline column for each anchor to anchor angle, others q0.

    anchor_angles: (4,7) joint angles at the 4 anchors (desired, fixed).
    Returns c (24,7).
    """
    q0 = np.asarray(q0, dtype=float)
    aa = np.asarray(anchor_angles, dtype=float)
    c = np.repeat(q0[None, :], 24, axis=0)
    active = _anchor_active_columns(Banch)
    # verify disjointness - plan states it; we assert softly
    seen = set()
    for k, cols in enumerate(active):
        for col in cols:
            if col in seen:
                # fallback: still set, but warn in caller
                pass
            seen.add(col)
            c[col, :] = aa[k, :]
    c[0, :] = q0
    # clip init to bounds just in case numerical; anchor angles should already be in bounds
    lo = jnt_range[:, 0]
    hi = jnt_range[:, 1]
    c = np.minimum(np.maximum(c, lo[None, :]), hi[None, :])
    c[0, :] = q0
    return c


def repair_qp_joint(j: int, c_star_j: np.ndarray, q0_j: float, anchor_angles_j: np.ndarray,
                    smat: dict, Banch: np.ndarray, jnt_range: np.ndarray) -> dict:
    """Convex QP per joint: fix anchors, bound all control points to physical range."""
    M = smat['M']
    Ef = Banch[:, 1:]  # (4,23)
    B0 = Banch[:, 0]   # (4,)
    lo = float(jnt_range[j, 0])
    hi = float(jnt_range[j, 1])
    target = np.asarray(anchor_angles_j, dtype=float) - B0 * float(q0_j)
    # objective: 0.5 x^T M x - g^T x, g = M @ c_star
    g = M @ np.asarray(c_star_j, dtype=float)

    def fun(x):
        dx = x - c_star_j
        return 0.5 * float(dx @ M @ dx)

    def jac(x):
        return M @ (x - c_star_j)

    # equality constraint Ef x = target
    eq_con = LinearConstraint(Ef, target, target)
    bounds = Bounds(np.full(23, lo), np.full(23, hi))

    # feasible init
    # build full 24 coeff init then take free
    q0_full = np.full(7, float(q0_j))  # dummy 7? no, easier build for this joint
    c_init_full = np.full(24, float(q0_j))
    active = _anchor_active_columns(Banch)
    for k, cols in enumerate(active):
        for col in cols:
            c_init_full[col] = float(anchor_angles_j[k])
    c_init_full[0] = float(q0_j)
    x0 = np.clip(c_init_full[1:], lo, hi)

    # Ensure x0 satisfies equality as much as possible; if not, project via least squares with bounds
    eq_res0 = Ef @ x0 - target
    if np.max(np.abs(eq_res0)) > 1e-8:
        # try least-norm adjustment in null? simple: minimize ||Ef x-target||^2 with bounds starting from x0
        res_eq = minimize(lambda x: 0.5 * float((Ef @ x - target) @ (Ef @ x - target)),
                          x0, jac=lambda x: Ef.T @ (Ef @ x - target),
                          method='SLSQP', bounds=bounds,
                          constraints=[eq_con],
                          options={'maxiter': 500, 'ftol': 1e-12})
        if res_eq.success or np.max(np.abs(Ef @ res_eq.x - target)) < 1e-8:
            x0 = np.clip(np.asarray(res_eq.x, dtype=float), lo, hi)

    res = minimize(fun, x0, jac=jac, method='trust-constr', bounds=bounds,
                   constraints=[eq_con],
                   options={'maxiter': 2000, 'gtol': 1e-10, 'xtol': 1e-12, 'barrier_tol': 1e-10})
    x = np.clip(np.asarray(res.x, dtype=float), lo, hi)
    eq_res = float(max_abs(Ef @ x - target))
    # KKT check for box+eq: grad + Ef^T lam - mu_lo + mu_hi = 0
    grad = jac(x)
    try:
        lam_eq = -np.linalg.lstsq(Ef.T, grad, rcond=None)[0]
        stat = grad + Ef.T @ lam_eq
        # bound multipliers
        mu_lo = np.maximum(stat, 0.0)
        mu_hi = np.maximum(-stat, 0.0)
        # zero out inactive
        mu_lo[x > lo + 1e-8] = 0.0
        mu_hi[x < hi - 1e-8] = 0.0
        kkt_stat = float(max_abs(grad + Ef.T @ lam_eq - mu_lo + mu_hi))
    except Exception:
        kkt_stat = BAD
        lam_eq = None
    ok = bool(res.success and eq_res <= 1e-6 and np.isfinite(x).all() and np.all(x >= lo - 1e-8) and np.all(x <= hi + 1e-8))
    return {
        'x': x, 'ok': ok, 'success': bool(res.success), 'eq_res': eq_res,
        'kkt_stat': kkt_stat, 'nit': int(getattr(res, 'nit', -1)),
        'message': str(res.message), 'fun': float(fun(x)),
    }


def repair_controls_qp(c_out: np.ndarray, c_star: np.ndarray, q0: np.ndarray, anchor_angles: np.ndarray,
                      smat: dict, sbasis: dict, jnt_range: np.ndarray, B65: np.ndarray) -> dict:
    """Block per-joint QP repair. anchor_angles (4,7) fixed."""
    c_rep = np.array(c_out, dtype=float, copy=True)
    c_rep[0, :] = np.asarray(q0, dtype=float)
    per_joint = []
    all_ok = True
    for j in range(7):
        r = repair_qp_joint(j, c_star[:, j], float(q0[j]), anchor_angles[:, j], smat, sbasis['A'], jnt_range)
        per_joint.append({k: v for k, v in r.items() if k != 'x'})
        c_rep[1:, j] = r['x']
        all_ok = all_ok and r['ok']
    chk = check_controls_bounds(c_rep, jnt_range, B65)
    return {
        'c_rep': c_rep, 'ok': bool(all_ok and chk['ok']),
        'per_joint': per_joint, 'post_check': chk,
    }


def target_only_ik_anchor(p_target: np.ndarray, R_target: np.ndarray, q_init: np.ndarray,
                          model, site, link4, jnt_range: np.ndarray) -> np.ndarray:
    """IK for a single anchor pose, 7-d bounded. Returns (7,)."""
    from scipy.spatial.transform import Rotation

    q_init = np.asarray(q_init, dtype=float).reshape(7)
    lo = jnt_range[:, 0]
    hi = jnt_range[:, 1]
    p_target = np.asarray(p_target, dtype=float).reshape(3)
    R_target = np.asarray(R_target, dtype=float).reshape(3, 3)

    def residual(q):
        pos, rot, _ = fk_full(q[None, :], model, site, link4)
        pos = pos[0]
        rot = rot[0]
        dp = pos - p_target
        dr = Rotation.from_matrix(R_target.T @ rot).as_rotvec()
        return np.concatenate([dp, dr])

    best_q = np.clip(q_init.copy(), lo, hi)
    best_cost = float(np.linalg.norm(residual(best_q)))
    starts = [np.clip(q_init, lo, hi), np.clip(np.zeros(7), lo, hi),
              np.clip((lo + hi) / 2, lo, hi)]
    rng = np.random.default_rng(0)
    for _ in range(5):
        starts.append(rng.uniform(lo, hi))
    for s in starts:
        try:
            r = minimize(lambda q: 0.5 * float(residual(q) @ residual(q)),
                         s, method='L-BFGS-B', bounds=list(zip(lo, hi)),
                         options={'maxiter': 200, 'ftol': 1e-12, 'gtol': 1e-10})
            q = np.clip(np.asarray(r.x, dtype=float), lo, hi)
            cst = float(np.linalg.norm(residual(q)))
            if cst < best_cost:
                best_cost = cst
                best_q = q
        except Exception:
            continue
    return best_q


def target_only_ik_warmstart(p_target: np.ndarray, R_target: np.ndarray, q0: np.ndarray,
                             model, site, link4, jnt_range: np.ndarray) -> np.ndarray:
    """Return joint-major 28-d anchor vector from per-anchor IK."""
    qs = []
    for k in range(4):
        qk = target_only_ik_anchor(p_target[k], R_target[k], q0, model, site, link4, jnt_range)
        qs.append(qk)
    qs = np.asarray(qs)  # (4,7)
    # joint-major: for joint j, 4 anchors
    return np.concatenate([qs[:, j] for j in range(7)])


@dataclass
class SolverConfig:
    tol: float = TOL
    max_iter: int = MAX_ITER
    n_retries: int = N_RETRIES
    repair_qp: bool = True
    return_jacobian: bool = False


class BoundedSmoothSolver:
    def __init__(self, model=None, site=None, link4=None, jnt_range=None, *, derivative_order=2):
        if model is None:
            model, site, link4 = load_scene()
        self.model = model
        self.site = site
        self.link4 = link4
        self.jnt_range = np.asarray(physical_joint_limits(model) if jnt_range is None else jnt_range, dtype=float)
        self.B65, self.Banch, self.D0, self.Df, self.Qw = build_bspline_mats(derivative_order)
        self._smat_cache: dict[float, dict] = {}
        self._sbasis_cache: dict[float, dict] = {}

    def get_smat(self, lam: float) -> dict:
        key = float(lam)
        if key not in self._smat_cache:
            self._smat_cache[key] = smooth_matrices(key, self.D0, self.Df, self.Qw)
        return self._smat_cache[key]

    def get_sbasis(self, lam: float) -> dict:
        key = float(lam)
        if key not in self._sbasis_cache:
            self._sbasis_cache[key] = build_smooth_basis(self.Banch, self.get_smat(key))
        return self._sbasis_cache[key]

    def _solve_anchor_slsqp(self, prob: ClipProblem, a_prior: np.ndarray, sbasis: dict,
                            config: SolverConfig) -> dict:
        lb, ub = joint_major_bounds(self.jnt_range)
        bounds = Bounds(lb, ub)
        Ginv = sbasis['Ginv']

        def obj(a):
            d = a - a_prior
            return 0.5 * float(d @ Ginv @ d)

        def obj_grad(a):
            return Ginv @ (a - a_prior)

        constraint = {'type': 'eq', 'fun': prob.cons, 'jac': prob.jac}
        attempts = []
        x = np.clip(np.asarray(a_prior, dtype=float), lb, ub)
        best_x = x.copy()
        best_eq = max_abs(prob.cons(best_x))

        def record_attempt(k, res, xk, tag):
            eq = max_abs(prob.cons(xk))
            attempts.append({
                'attempt': k, 'tag': tag, 'success': bool(getattr(res, 'success', False)),
                'nit': int(getattr(res, 'nit', -1)), 'eq': eq,
                'message': str(getattr(res, 'message', '')),
                'in_bounds': bool(np.all(xk >= lb - 1e-9) and np.all(xk <= ub + 1e-9)),
            })
            return eq

        for k in range(config.n_retries + 1):
            if k == 0:
                x0 = np.clip(a_prior.copy(), lb, ub)
                tag = 'prior'
            elif k == 1:
                # constant q0 warm start
                q0 = prob.q0
                x0 = np.clip(np.concatenate([np.full(4, q0[j]) for j in range(7)]), lb, ub)
                tag = 'const_q0'
            else:
                # target-only IK
                try:
                    x0 = np.clip(target_only_ik_warmstart(prob.p_target, prob.R_target, prob.q0,
                                                          self.model, self.site, self.link4, self.jnt_range), lb, ub)
                except Exception:
                    x0 = np.clip(best_x.copy(), lb, ub)
                tag = 'target_ik'
            try:
                res = minimize(obj, x0, jac=obj_grad, method='SLSQP', bounds=bounds,
                               constraints=[constraint],
                               options={'maxiter': config.max_iter * (k + 1), 'ftol': 1e-12 / (10 ** min(k, 3)), 'disp': False})
                xk = np.clip(np.asarray(res.x, dtype=float), lb, ub)
            except Exception as e:
                class _R: success = False; nit = -1; message = str(e)
                res = _R()
                xk = np.clip(x0.copy(), lb, ub)
            eq = record_attempt(k, res, xk, tag)
            if eq < best_eq:
                best_eq = eq
                best_x = xk.copy()
            if best_eq <= config.tol:
                break
        return {'x': best_x, 'eq': best_eq, 'attempts': attempts}

    def solve(self, c_prior: np.ndarray, q0: np.ndarray, p_target: np.ndarray, R_target: np.ndarray,
              lambda_smooth: float, config: SolverConfig | None = None) -> dict:
        config = config or SolverConfig()
        c_prior = np.asarray(c_prior, dtype=float).reshape(24, 7).copy()
        q0 = np.asarray(q0, dtype=float).reshape(7).copy()
        p_target = np.asarray(p_target, dtype=float).reshape(4, 3)
        R_target = np.asarray(R_target, dtype=float).reshape(4, 3, 3)
        lam = float(lambda_smooth)

        smat = self.get_smat(lam)
        sbasis = self.get_sbasis(lam)

        # valid q0 check
        lo = self.jnt_range[:, 0]
        hi = self.jnt_range[:, 1]
        q0_in_bounds = bool(np.all(q0 >= lo - 1e-9) and np.all(q0 <= hi + 1e-9) and np.isfinite(q0).all())

        # c_star and a_prior
        c_star = c_star_for_prior(c_prior, q0, smat)
        a_star_prior = np.concatenate([
            sbasis['A'][:, 0] * q0[j] + sbasis['Ef'] @ c_star[:, j] for j in range(7)
        ])

        # Build a lightweight problem-like object for cons/jac
        prob = ClipProblem.__new__(ClipProblem)
        prob.clip = -1
        prob.q0 = q0
        prob.p_target = p_target
        prob.R_target = R_target
        prob.model = self.model
        prob.site = self.site
        prob.link4 = self.link4
        prob.A = sbasis['A']
        prob.E = sbasis['E']
        prob.G = sbasis['G']
        prob.Ginv = sbasis['Ginv']
        prob.const = np.concatenate([prob.A[:, 0] * q0[j] for j in range(7)])

        slsqp = self._solve_anchor_slsqp(prob, a_star_prior, sbasis, config)
        a_star = slsqp['x']
        attempts = slsqp['attempts']

        # unconstrained coefficient recovery
        c_rec = controls_from_anchor_vec(a_star, c_star, q0, sbasis)
        c_rec[0, :] = q0

        pre_chk = check_controls_bounds(c_rec, self.jnt_range, self.B65)
        repaired_by_qp = False
        qp_info = None
        c_out = c_rec
        post_chk = pre_chk

        if (not pre_chk['ok']) and config.repair_qp:
            # anchor angles from solved a_star, shape (4,7)
            anchor_angles = np.stack([a_star[j * 4:(j + 1) * 4] for j in range(7)], axis=1)  # (4,7)
            # ensure anchor angles in bounds
            anchor_angles = np.clip(anchor_angles, lo[None, :], hi[None, :])
            rep = repair_controls_qp(c_rec, c_star, q0, anchor_angles, smat, sbasis, self.jnt_range, self.B65)
            qp_info = {k: v for k, v in rep.items() if k != 'c_rep'}
            c_out = rep['c_rep']
            post_chk = rep['post_check']
            repaired_by_qp = True

        # final diagnostics
        q_out = self.B65 @ c_out
        final_chk = check_controls_bounds(c_out, self.jnt_range, self.B65)
        # anchor residuals via FK
        pe, re = BAD, BAD
        # better: eval at anchor vec
        a_out = anchor_vec_from_controls(c_out, sbasis['A'])
        g_cons = prob.cons(a_out)
        eq_res = max_abs(g_cons)
        try:
            nodes = a_out.reshape(7, 4).T
            pos, rot, _ = fk_full(nodes, self.model, self.site, self.link4)
            pe = max_abs(np.linalg.norm(pos - p_target, axis=1))
            from scipy.spatial.transform import Rotation
            re = max(float(Rotation.from_matrix(R_target[k].T @ rot[k]).magnitude()) for k in range(4))
        except Exception:
            pass

        # stationarity / KKT in 28-d (on the a_star used for recovery/repair anchor)
        a_eval = anchor_vec_from_controls(c_out, sbasis['A'])
        try:
            J = prob.jac(a_eval)
            grad = sbasis['Ginv'] @ (a_eval - a_star_prior)
            if np.isfinite(J).all() and np.isfinite(grad).all():
                lam_m = -np.linalg.lstsq(J.T, grad, rcond=None)[0]
                stat_res = max_abs(grad + J.T @ lam_m)
            else:
                stat_res = BAD
        except Exception:
            stat_res = BAD

        anchor_ok = bool(pe <= config.tol and re <= config.tol)
        bounds_ok = bool(final_chk['ok'])
        ok = bool(anchor_ok and bounds_ok and np.isfinite(q_out).all())

        fallback_used = bool(repaired_by_qp or (len(attempts) > 1))
        fallback_reason = []
        if len(attempts) > 1:
            fallback_reason.append(f"retries:{','.join(a['tag'] for a in attempts)}")
        if repaired_by_qp:
            fallback_reason.append('repair_qp')

        # recovery dev: difference between recovered controls anchor and a_eval
        a_rec = anchor_vec_from_controls(c_rec, sbasis['A'])
        recov_dev = max_abs(a_rec - a_star)

        result = {
            'ok': ok,
            'anchor_ok': anchor_ok,
            'bounds_ok': bounds_ok,
            'eq_res': float(eq_res),
            'stationarity_res': float(stat_res) if np.isfinite(stat_res) else BAD,
            'kkt_res': float(max(eq_res, stat_res)) if np.isfinite(stat_res) else BAD,
            'recovery_dev_rad': float(recov_dev) if np.isfinite(recov_dev) else BAD,
            'anchor_pos_err_m': float(pe) if np.isfinite(pe) else BAD,
            'anchor_rot_err_rad': float(re) if np.isfinite(re) else BAD,
            'bound_violations_pre_repair': int(pre_chk['violation_count']),
            'bound_violations_post': int(final_chk['violation_count']),
            'max_abs_violation_pre_repair': float(pre_chk['max_abs_violation']),
            'max_abs_violation_post': float(final_chk['max_abs_violation']),
            'repaired_by_qp': bool(repaired_by_qp),
            'qp_status': qp_info,
            'fallback_used': fallback_used,
            'fallback_reason': ';'.join(fallback_reason),
            'retries': int(len(attempts) - 1),
            'attempts': attempts,
            'q0_in_bounds': q0_in_bounds,
            'max_abs_q': float(np.max(np.abs(q_out))) if np.isfinite(q_out).all() else BAD,
            'min_abs_margin_to_bounds': float(min(np.min(q_out - lo[None, :]), np.min(hi[None, :] - q_out))) if np.isfinite(q_out).all() else BAD,
            'objective': float(0.5 * (a_eval - a_star_prior) @ sbasis['Ginv'] @ (a_eval - a_star_prior)) if np.isfinite(a_eval).all() else BAD,
            'c_out': c_out,
            'q_out': q_out,
            'a_star': a_star,
            'lambda': float(lam),
            'ift_applicable': bool(ok and (not repaired_by_qp) and anchor_ok and bounds_ok),
            'ift_reason': '' if (ok and not repaired_by_qp) else ('repaired_by_qp' if repaired_by_qp else 'not_converged_or_oob'),
        }
        if config.return_jacobian and result['ift_applicable']:
            try:
                result['jacobian'] = self.jacobian_anchor_to_controls(result, c_prior, lam)
            except Exception as e:
                result['jacobian'] = None
                result['ift_applicable'] = False
                result['ift_reason'] = f'jacobian_error:{e}'
        return result

    def jacobian_anchor_to_controls(self, result: dict, c_prior: np.ndarray, lam: float):
        """Sensitivity of free controls c_free (23,7) wrt anchor vector a (28,) for active unconstrained case.

        For unconstrained recovery c = c_* + Minv_Et @ Ginv_j @ (a_j-a_*_j), so dc_free_j/da_j = Minv_Et @ Ginv_j (23,4).
        Also da affects through KKT of constrained anchor solve; full dc/da_prior requires implicit diff.
        Here we return local mapping for fixed a_star (post-solve) and also KKT-based dc/da when applicable.
        """
        smat = self.get_smat(lam)
        sbasis = self.get_sbasis(lam)
        # per-joint linear recovery map: (23,4)
        Jrec = sbasis['Minv_Et'] @ sbasis['Ginvj']
        return {
            'dc_free_j_da_j': Jrec,  # same for all joints
            'note': 'Local linear recovery map; full IFT through anchor KKT requires active-set sensitivity.',
        }


_SCENE_CACHE = None


def load_scene_cached():
    global _SCENE_CACHE
    if _SCENE_CACHE is None:
        _SCENE_CACHE = load_scene()
    return _SCENE_CACHE


def project_sample(c_prior, q0, p_target, R_target, lambda_smooth, config: SolverConfig | None = None,
                   solver: BoundedSmoothSolver | None = None):
    solver = solver or BoundedSmoothSolver(*load_scene_cached())
    return solver.solve(c_prior, q0, p_target, R_target, lambda_smooth, config=config)


# ---------- batch parallel projection ----------

_W_SOLVER = None
_W_LAM = None
_W_CFG = None


def _init_worker(lam, cfg_dict, derivative_order):
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['NUMEXPR_NUM_THREADS'] = '1'
    global _W_SOLVER, _W_LAM, _W_CFG
    _W_SOLVER = BoundedSmoothSolver(derivative_order=derivative_order)
    _W_LAM = float(lam)
    _W_CFG = SolverConfig(**cfg_dict)


def _project_one(args):
    i, c_prior, q0, p_target, R_target = args
    try:
        r = _W_SOLVER.solve(c_prior, q0, p_target, R_target, _W_LAM, config=_W_CFG)
        out = {k: v for k, v in r.items() if k not in ('c_out', 'q_out', 'a_star', 'qp_status', 'attempts', 'jacobian')}
        # keep qp_status compact
        qp = r.get('qp_status')
        if qp is not None:
            out['qp_ok'] = bool(qp.get('ok', False))
            out['qp_post_violation_count'] = int(qp.get('post_check', {}).get('violation_count', -1))
        out['attempts_summary'] = [{'tag': a['tag'], 'eq': float(a['eq']), 'success': bool(a['success']), 'nit': int(a['nit'])} for a in r.get('attempts', [])]
        return i, r['c_out'], r['q_out'], out
    except Exception as e:
        c_prior = np.asarray(c_prior, dtype=float)
        return i, c_prior, np.full((65, 7), np.nan), {
            'ok': False, 'anchor_ok': False, 'bounds_ok': False, 'error': str(e),
            'traceback': traceback.format_exc(), 'fallback_used': True, 'fallback_reason': 'exception',
        }


def project_controls(c_priors, q0s, p_targets, R_targets, lam, n_workers=4,
                     config: SolverConfig | None = None, *, derivative_order=2):
    """Project (N,24,7) controls. Returns (c_out, q_out, reports)."""
    config = config or SolverConfig()
    c_priors = np.asarray(c_priors, dtype=float)
    q0s = np.asarray(q0s, dtype=float)
    p_targets = np.asarray(p_targets, dtype=float)
    R_targets = np.asarray(R_targets, dtype=float)
    n = len(c_priors)
    tasks = [(i, c_priors[i], q0s[i], p_targets[i], R_targets[i]) for i in range(n)]
    cfg_dict = asdict(config)
    ctx = __import__('multiprocessing').get_context('fork')
    # limit threads in parent too
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['NUMEXPR_NUM_THREADS'] = '1'
    c_out = np.empty_like(c_priors)
    q_out = np.empty((n, 65, 7), dtype=float)
    reports = [None] * n
    with ctx.Pool(processes=n_workers, initializer=_init_worker, initargs=(float(lam), cfg_dict, derivative_order)) as pool:
        for i, co, qo, rep in pool.imap_unordered(_project_one, tasks, chunksize=1):
            c_out[i] = co
            q_out[i] = qo
            reports[i] = rep
            rep['index'] = i
    return c_out, q_out, reports


def save_npz_atomic(path: str | Path, **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **kwargs)
    tmp.replace(path)
    return path


# ---------- IO / pipeline helpers ----------

def load_split(data, split: str):
    return {
        'q': np.asarray(data[f'q_{split}'], dtype=float),
        'qdot': np.asarray(data[f'qdot_{split}'], dtype=float) if f'qdot_{split}' in data else None,
        'p': np.asarray(data[f'p_{split}'], dtype=float),
        'R': np.asarray(data[f'R_{split}'], dtype=float),
        'episode_id': np.asarray(data[f'episode_{split}']),
        'start_frame': np.asarray(data[f'start_{split}']),
    }


def match_raw_to_split(raw: dict, split: dict) -> np.ndarray:
    ep = np.asarray(raw['episode_id'])
    sf = np.asarray(raw['start_frame'])
    sp_ep = np.asarray(split['episode_id'])
    sp_sf = np.asarray(split['start_frame'])
    lookup = {(int(e), int(s)): i for i, (e, s) in enumerate(zip(sp_ep, sp_sf))}
    idx = []
    for e, s in zip(ep, sf):
        k = (int(e), int(s))
        if k not in lookup:
            raise KeyError(f'raw clip ({e},{s}) not in split')
        idx.append(lookup[k])
    return np.array(idx, dtype=int)


def load_raw_npz(path: str | Path) -> dict:
    with np.load(Path(path), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def normalize_raw(raw: dict, split_n: int | None = None) -> dict:
    """Normalize raw to q(N,10,65,7), controls(N,10,24,7), episode_id(N), start_frame(N)."""
    out = dict(raw)
    q = out.get('q')
    c = out.get('controls')
    if c is None:
        raise ValueError('raw npz missing controls')
    c = np.asarray(c, dtype=float)
    if c.ndim == 3:
        # (N,24,7) -> (N,1,24,7)
        c = c[:, None]
    if c.ndim != 4:
        raise ValueError(f'unexpected controls shape {c.shape}')
    n, d, a, b = c.shape
    if (a, b) != (24, 7):
        # maybe (N,10,7,24)
        if (a, b) == (7, 24):
            c = np.transpose(c, (0, 1, 3, 2))
        else:
            raise ValueError(f'unexpected controls shape {c.shape}')
    out['controls'] = c
    if q is not None:
        q = np.asarray(q, dtype=float)
        if q.ndim == 3:
            q = q[:, None]
        out['q'] = q
    out['episode_id'] = np.asarray(out['episode_id'])
    out['start_frame'] = np.asarray(out['start_frame'])
    return out


def raw_controls_for_split(raw: dict, split: dict) -> np.ndarray:
    """Return controls aligned to split order, shape (N_split, D, 24,7)."""
    raw = normalize_raw(raw)
    idx = match_raw_to_split(raw, split)
    c = raw['controls']
    if len(idx) != len(split['q']):
        missing = set(range(len(split['q']))) - set(idx.tolist())
        raise ValueError(f'raw missing {len(missing)} split clips, first={sorted(list(missing))[:5]}')
    out = np.empty((len(split['q']),) + c.shape[1:], dtype=float)
    for i, si in enumerate(idx):
        out[si] = c[i]
    return out


def project_raw_file(raw_path: str | Path, split: dict, lam: float, out_path: str | Path,
                     method: str, seed: int, n_workers: int = 4, prior_mode: str = 'raw',
                     config: SolverConfig | None = None, log_path: str | Path | None = None,
                     *, derivative_order=2) -> dict:
    """Project a raw NPZ file (N,D,24,7) onto bounded smooth manifold.

    prior_mode: 'raw' uses raw controls as prior; 'zero_q0' uses constant q0 prior; 'euclidean' forces lam=0.
    """
    config = config or SolverConfig()
    raw = load_raw_npz(raw_path)
    raw_n = normalize_raw(raw)
    c_split = raw_controls_for_split(raw_n, split)  # (N,D,24,7)
    N, D = c_split.shape[:2]
    q_split = split['q']
    q0s = q_split[:, 0]
    p_t = split['p'][:, POS]
    R_t = split['R'][:, POS]

    # flatten
    c_flat = c_split.reshape(N * D, 24, 7).copy()
    q0_flat = np.repeat(q0s, D, axis=0)
    p_flat = np.repeat(p_t, D, axis=0)
    R_flat = np.repeat(R_t, D, axis=0)

    if prior_mode == 'zero_q0':
        for i in range(len(c_flat)):
            c_flat[i] = np.repeat(q0_flat[i][None, :], 24, axis=0)
    lam_use = 0.0 if prior_mode == 'euclidean' else float(lam)

    log(f'project_raw_file {method} raw={raw_path} N={N} D={D} lam={lam_use:g} order={derivative_order} workers={n_workers}', log_path)
    t0 = time.time()
    c_out, q_out, reports = project_controls(
        c_flat, q0_flat, p_flat, R_flat, lam_use, n_workers=n_workers, config=config,
        derivative_order=derivative_order,
    )
    elapsed = time.time() - t0

    c_out = c_out.reshape(N, D, 24, 7)
    q_out = q_out.reshape(N, D, 65, 7)
    # reshape reports
    rep_nd = []
    for i in range(N):
        row = []
        for d in range(D):
            r = reports[i * D + d]
            r['clip'] = i
            r['draw'] = d
            r['episode_id'] = int(split['episode_id'][i])
            r['start_frame'] = int(split['start_frame'][i])
            row.append(r)
        rep_nd.append(row)

    ok = np.array([[bool(r['ok']) for r in row] for row in rep_nd], dtype=bool)
    anchor_ok = np.array([[bool(r.get('anchor_ok', False)) for r in row] for row in rep_nd], dtype=bool)
    bounds_ok = np.array([[bool(r.get('bounds_ok', False)) for r in row] for row in rep_nd], dtype=bool)
    repaired = np.array([[bool(r.get('repaired_by_qp', False)) for r in row] for row in rep_nd], dtype=bool)
    fallback = np.array([[bool(r.get('fallback_used', False)) for r in row] for row in rep_nd], dtype=bool)

    # full audit over all samples, all timesteps/joints
    all_q = q_out.reshape(-1, 7)
    finite_mask = np.isfinite(all_q).all(axis=1)
    audit = {
        'n_clips': N, 'n_draws': D, 'n_samples': int(N * D),
        'ok_count': int(ok.sum()), 'anchor_ok_count': int(anchor_ok.sum()),
        'bounds_ok_count': int(bounds_ok.sum()),
        'repaired_count': int(repaired.sum()), 'fallback_count': int(fallback.sum()),
        'failure_count': int((~ok).sum()),
        'q_min': float(np.nanmin(q_out)), 'q_max': float(np.nanmax(q_out)),
        'q_abs_max': float(np.nanmax(np.abs(q_out))),
        'any_nonfinite': bool(not np.isfinite(q_out).all()),
        'elapsed_s': elapsed,
    }
    # per-joint bounds audit
    jnt_range = physical_joint_limits(load_scene_cached()[0])
    audit['joint_min'] = [float(np.nanmin(q_out[..., j])) for j in range(7)]
    audit['joint_max'] = [float(np.nanmax(q_out[..., j])) for j in range(7)]
    audit['joint_limit_lo'] = jnt_range[:, 0].tolist()
    audit['joint_limit_hi'] = jnt_range[:, 1].tolist()
    audit['joint_violations'] = [int(np.count_nonzero((q_out[..., j] < jnt_range[j, 0] - 1e-9) | (q_out[..., j] > jnt_range[j, 1] + 1e-9))) for j in range(7)]

    distinct_draws_meta = 1 if prior_mode == 'zero_q0' else D
    sample_noise_identical = False if prior_mode == 'zero_q0' else True
    meta = {
        'method': np.asarray(method),
        'seed': np.asarray(int(seed)),
        'lambda_smooth': np.asarray(float(lam_use)),
        'prior_mode': np.asarray(prior_mode),
        'distinct_draws': np.asarray(distinct_draws_meta, dtype=np.int64),
        'sample_noise_identical_across_methods': np.asarray(sample_noise_identical),
        'source_raw': np.asarray(str(raw_path)),
        'elapsed_s': np.asarray(elapsed),
        'audit_q_min': np.asarray(audit['q_min']),
        'audit_q_max': np.asarray(audit['q_max']),
        'ok_mask': ok,
        'anchor_ok_mask': anchor_ok,
        'bounds_ok_mask': bounds_ok,
        'repaired_by_qp_mask': repaired,
        'fallback_mask': fallback,
    }

    save_npz_atomic(out_path,
                    q=q_out.astype(np.float64),
                    controls=c_out.astype(np.float64),
                    episode_id=np.asarray(split['episode_id'], dtype=np.int64),
                    start_frame=np.asarray(split['start_frame'], dtype=np.int64),
                    **meta)
    # write report json atomically
    rep_path = Path(out_path).with_suffix('.report.json')
    rep_tmp = rep_path.with_suffix('.report.json.tmp')
    rep = {'audit': audit, 'method': method, 'seed': seed, 'lambda': lam_use, 'prior_mode': prior_mode,
           'reports_flat': [{k: v for k, v in r.items() if k not in ('traceback',)} for r in reports]}
    rep_tmp.write_text(json.dumps(rep, indent=2))
    rep_tmp.replace(rep_path)
    log(f'saved {out_path} ok={audit["ok_count"]}/{audit["n_samples"]} failures={audit["failure_count"]} elapsed={elapsed:.1f}s', log_path)
    return {'audit': audit, 'report_path': str(rep_path), 'out_path': str(out_path)}


# ---------- physics eval for selection ----------

def eval_physics_draw0(c24, q0, qdot0, p_target, R_target, q_truth, model, site, link4):
    from mujoco_eval import rollout as raw_rollout
    from eval_common import physical_joint_limits, rotation_error as rot_err_fn

    phys_limits = physical_joint_limits(model)
    native_ticks = np.arange(int(np.ceil(DURATION / 0.002))) * 0.002
    u_ticks = np.clip(native_ticks / DURATION, 0.0, 1.0)
    Bticks = BSpline.design_matrix(u_ticks, KNOTS, 3).toarray()
    commands = Bticks @ np.asarray(c24, dtype=float)
    if not np.isfinite(commands).all():
        return {'exec_ok': False, 'anchor_pos_err_mm': BAD, 'anchor_rot_err_deg': BAD,
                'torque_sat_pct': 100.0, 'nonanchor_joint_rmse_rad': BAD, 'error': 'nonfinite_commands'}
    ref = lambda t: commands[min(int(round(float(t) / 0.002)), len(commands) - 1)]
    sample_t = np.unique(np.r_[native_ticks, POS * DT, DURATION])
    try:
        run = raw_rollout(ref, np.asarray(q0, dtype=float), np.asarray(qdot0, dtype=float), sample_t, model)
    except Exception as e:
        return {'exec_ok': False, 'anchor_pos_err_mm': BAD, 'anchor_rot_err_deg': BAD,
                'torque_sat_pct': 100.0, 'nonanchor_joint_rmse_rad': BAD, 'error': str(e)}
    q = np.asarray(run['q'])
    ee_pos = np.asarray(run['ee'])
    _, ee_rot, _ = fk_full(q.reshape(-1, 7), model, site, link4)
    ee_rot = ee_rot.reshape(len(sample_t), 3, 3)
    idx = np.array([int(np.argmin(np.abs(sample_t - k * DT))) for k in POS])
    pos_err = np.array([np.linalg.norm(ee_pos[i] - p_target[j]) for j, i in enumerate(idx)])
    rot_err = np.array([rot_err_fn(ee_rot[i], R_target[j]) for j, i in enumerate(idx)])
    native_q = np.asarray(run['native_q'])
    native_tau = np.asarray(run['native_torque'])[:-1]
    viol = int(np.sum((native_q < phys_limits[:, 0] - 1e-9) | (native_q > phys_limits[:, 1] + 1e-9)))
    finite = bool(np.isfinite(q).all() and np.isfinite(native_q).all() and np.isfinite(native_tau).all())
    warn_counts = run.get('warning_counts', {})
    has_warn = any(int(v) > 0 for v in warn_counts.values())
    ok = bool(finite and (not has_warn) and viol == 0 and
              pos_err.max() <= 0.010 and rot_err.max() <= np.deg2rad(5))
    grid_t = np.arange(65) * DT
    grid_idx = np.array([int(np.argmin(np.abs(sample_t - t))) for t in grid_t])
    q_grid = q[grid_idx]
    mask = np.ones(65, dtype=bool)
    mask[POS] = False
    nonanchor_rmse = float(np.sqrt(np.mean((q_grid[mask] - q_truth[mask]) ** 2)))
    torque_sat = float(np.mean(np.any(
        np.abs(native_tau) >= np.abs(TORQUE_LIMITS).max(axis=1) * (1 - 1e-6), axis=-1)) * 100)
    return {
        'exec_ok': ok, 'finite': finite, 'has_warn': has_warn, 'viol': viol,
        'anchor_pos_err_mm': float(pos_err.max() * 1000),
        'anchor_rot_err_deg': float(np.rad2deg(rot_err.max())),
        'torque_sat_pct': torque_sat,
        'nonanchor_joint_rmse_rad': nonanchor_rmse,
        'warnings': {k: int(v) for k, v in warn_counts.items()},
    }


def diversity_metrics(q_draws: np.ndarray, valid_mask: np.ndarray | None = None,
                      ee_pos: np.ndarray | None = None, elbow_pos: np.ndarray | None = None):
    """Compute pairwise diversity over valid draws only.

    q_draws: (D,65,7)
    valid_mask: (D,) bool; only passing draws are used. If None, finite draws are used.
    ee_pos/elbow_pos: optional precomputed FK, shape (D,65,3), to allow one batched FK call.

    Returns EE nonanchor RMS (mm) over frames excluding 0 and anchors, and elbow (link4)
    RMS (mm) over the four anchors. Counts valid clips/pairs separately.
    """
    D = int(q_draws.shape[0])
    finite = np.isfinite(q_draws).all(axis=(1, 2))
    if valid_mask is None:
        valid_mask = finite
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool) & finite
    valid_idx = np.where(valid_mask)[0]
    n_valid = int(len(valid_idx))
    n_pairs = int(n_valid * (n_valid - 1) // 2)

    frame_mask = np.ones(65, dtype=bool)
    frame_mask[0] = False
    frame_mask[POS] = False

    out = {
        'div_nonanchor_ee_rms_mm': float('nan'),
        'div_elbow_anchor_mm': float('nan'),
        # Backward-compatible keys: old name was misleading (joint, not EE). Keep explicit NaN
        # when unavailable rather than falling back to joint-space.
        'div_nonanchor_joint_rms': float('nan'),
        'n_valid_clips': n_valid,
        'n_valid_pairs': n_pairs,
        'n_total_clips': D,
    }
    if n_pairs <= 0:
        return out

    q_valid = np.asarray(q_draws[valid_idx], dtype=float)
    if ee_pos is None or elbow_pos is None:
        model, site, link4 = load_scene_cached()
        pos, _, elbow = fk_full(q_valid.reshape(-1, 7), model, site, link4)
        pos = pos.reshape(n_valid, 65, 3)
        elbow = elbow.reshape(n_valid, 65, 3)
    else:
        pos = np.asarray(ee_pos[valid_idx], dtype=float)
        elbow = np.asarray(elbow_pos[valid_idx], dtype=float)

    pair_ee = []
    pair_elbow = []
    for a in range(n_valid):
        for b in range(a + 1, n_valid):
            ee_rms = float(np.sqrt(np.mean(np.sum((pos[a, frame_mask] - pos[b, frame_mask]) ** 2, axis=-1))))
            el_rms = float(np.sqrt(np.mean(np.sum((elbow[a, POS] - elbow[b, POS]) ** 2, axis=-1))))
            pair_ee.append(ee_rms)
            pair_elbow.append(el_rms)
    out['div_nonanchor_ee_rms_mm'] = float(np.mean(pair_ee) * 1000.0)
    out['div_elbow_anchor_mm'] = float(np.mean(pair_elbow) * 1000.0)
    out['div_nonanchor_joint_rms'] = out['div_nonanchor_ee_rms_mm']
    return out


def select_lambda(raw_val_path: str | Path, out_path: str | Path, candidates=None, n_workers: int = 4,
                  log_path: str | Path | None = None) -> dict:
    candidates = [0.03, 0.1, 0.3, 1.0] if candidates is None else [float(x) for x in candidates]
    raw = load_raw_npz(raw_val_path)
    raw = normalize_raw(raw)
    data = load_pose_dataset(POSE_DATASET)
    val = load_split(data, 'val')
    c_val = raw_controls_for_split(raw, val)  # (90,D,24,7)
    N, D = c_val.shape[:2]
    assert N == 90, f'expected 90 val clips, got {N}'
    q0s = val['q'][:, 0]
    p_t = val['p'][:, POS]
    R_t = val['R'][:, POS]
    model, site, link4 = load_scene_cached()
    _ = build_bspline_mats()[0]

    nonanchor_mask = np.ones(65, dtype=bool)
    nonanchor_mask[0] = False
    nonanchor_mask[POS] = False
    cand_min = float(min(candidates))
    cand_max = float(max(candidates))

    results = {}
    for lam in candidates:
        log(f'lambda selection lam={lam}', log_path)
        c_flat = c_val.reshape(N * D, 24, 7)
        q0_flat = np.repeat(q0s, D, axis=0)
        p_flat = np.repeat(p_t, D, axis=0)
        R_flat = np.repeat(R_t, D, axis=0)
        c_out, q_out, reports = project_controls(c_flat, q0_flat, p_flat, R_flat, lam, n_workers=n_workers)
        c_out = c_out.reshape(N, D, 24, 7)
        q_out = q_out.reshape(N, D, 65, 7)
        reports_nd = [reports[i * D:(i + 1) * D] for i in range(N)]

        # One batched FK call for completed q across all clips/draws.
        q_flat = q_out.reshape(N * D, 65, 7)
        finite_flat = np.isfinite(q_flat).all(axis=(1, 2))
        pos_flat = np.full((N * D, 65, 3), np.nan, dtype=float)
        elbow_flat = np.full((N * D, 65, 3), np.nan, dtype=float)
        if finite_flat.any():
            pos_ok, _, elbow_ok = fk_full(q_flat[finite_flat].reshape(-1, 7), model, site, link4)
            pos_flat[finite_flat] = pos_ok.reshape(int(finite_flat.sum()), 65, 3)
            elbow_flat[finite_flat] = elbow_ok.reshape(int(finite_flat.sum()), 65, 3)
        pos_all = pos_flat.reshape(N, D, 65, 3)
        elbow_all = elbow_flat.reshape(N, D, 65, 3)

        valid_flags = np.zeros((N, D), dtype=bool)
        rmse_valid = []
        rmse_all = []
        div_ee = []
        div_elbow = []
        valid_pairs_total = 0
        valid_clips_total = 0
        per_clip = []
        for i in range(N):
            clip_valid = []
            for d in range(D):
                r = reports_nd[i][d]
                is_valid = bool(r.get('anchor_ok', False) and r.get('bounds_ok', False) and finite_flat[i * D + d])
                valid_flags[i, d] = is_valid
                clip_valid.append(is_valid)
                rmse = float(np.sqrt(np.mean((q_out[i, d, nonanchor_mask] - val['q'][i, nonanchor_mask]) ** 2)))
                rmse_all.append(rmse)
                if is_valid:
                    rmse_valid.append(rmse)
            dm = diversity_metrics(q_out[i], valid_mask=valid_flags[i], ee_pos=pos_all[i], elbow_pos=elbow_all[i])
            div_ee.append(dm['div_nonanchor_ee_rms_mm'])
            div_elbow.append(dm['div_elbow_anchor_mm'])
            valid_pairs_total += int(dm['n_valid_pairs'])
            valid_clips_total += int(dm['n_valid_clips'])
            per_clip.append({
                'clip_index': int(i),
                'episode_id': int(val['episode_id'][i]),
                'start_frame': int(val['start_frame'][i]),
                'valid_draws': int(np.sum(valid_flags[i])),
                'valid_pairs': int(dm['n_valid_pairs']),
                'div_nonanchor_ee_rms_mm': dm['div_nonanchor_ee_rms_mm'],
                'div_elbow_anchor_mm': dm['div_elbow_anchor_mm'],
                'draw_valid_mask': [bool(x) for x in clip_valid],
            })

        phys_ok = 0
        phys_rows = []
        for i in range(N):
            pr = eval_physics_draw0(c_out[i, 0], val['q'][i, 0], np.zeros(7), p_t[i], R_t[i], val['q'][i], model, site, link4)
            phys_ok += int(bool(pr['exec_ok']))
            phys_rows.append(pr)

        valid_draw_count = int(valid_flags.sum())
        result = {
            'lambda': float(lam),
            'is_interior_grid_point': bool(cand_min < float(lam) < cand_max),
            'pose_valid_rate': float(np.mean(valid_flags)),
            'pose_valid_draws': valid_draw_count,
            'pose_valid_draws_total': int(N * D),
            'mean_nonanchor_joint_rmse_rad_valid': float(np.mean(rmse_valid)) if rmse_valid else float('nan'),
            'mean_nonanchor_joint_rmse_rad_all': float(np.mean(rmse_all)) if rmse_all else float('nan'),
            # Backward-compatible key name; selection uses valid-only RMSE excluding frame 0.
            'mean_nonanchor_joint_rmse_rad': float(np.mean(rmse_valid)) if rmse_valid else float('nan'),
            'physics_draw0_success': int(phys_ok),
            'physics_draw0_success_rate': float(phys_ok / N),
            'div_nonanchor_ee_rms_mm': float(np.nanmean(div_ee)) if len(div_ee) else float('nan'),
            'div_elbow_anchor_mm': float(np.nanmean(div_elbow)) if len(div_elbow) else float('nan'),
            # Compatibility alias for existing readers; now EE-mm, not joint-rad.
            'div_nonanchor_joint_rms': float(np.nanmean(div_ee)) if len(div_ee) else float('nan'),
            'n_clips': int(N),
            'n_draws': int(D),
            'n_valid_clips_with_pairs': int(sum(1 for c in per_clip if c['valid_pairs'] > 0)),
            'n_valid_clips_total': int(valid_clips_total),
            'n_valid_pairs_total': int(valid_pairs_total),
            'projection_failures': int(sum(1 for r in reports if not r.get('ok', False))),
            'per_clip_metrics': per_clip,
            'physics_draw0': phys_rows,
            'metric_definition': {
                'joint_rmse': 'sqrt(mean((q_pred-q_gt)^2)) over joints and frames excluding frame 0 and anchors [16,32,48,64]; selection uses only draws passing pose(anchor_ok) and physical-grid bounds(bounds_ok) and finite q.',
                'div_nonanchor_ee_rms_mm': 'mean pairwise 3D EE RMS over frames excluding frame 0 and anchors, mm, computed from one batched fk_full call over completed q; only valid draws count.',
                'div_elbow_anchor_mm': 'mean pairwise 3D link4 RMS over four anchors, mm, computed from same batched fk_full call; only valid draws count.',
                'valid_pair_counting': 'pairs counted within each clip among valid draws only; n_valid_pairs_total sums per-clip valid pairs.',
            },
        }
        results[str(lam)] = result
        log(
            f'  lam={lam}: phys={phys_ok}/{N} pose={result["pose_valid_rate"]:.3f} '
            f'rmse_valid={result["mean_nonanchor_joint_rmse_rad_valid"]:.5f} '
            f'div_ee_mm={result["div_nonanchor_ee_rms_mm"]:.3f} '
            f'div_elbow_mm={result["div_elbow_anchor_mm"]:.3f} '
            f'valid_draws={valid_draw_count}/{N * D} valid_pairs={valid_pairs_total}',
            log_path,
        )

    # Selection per PLAN: div1/div2 >= 80% of ref lambda=0.1, phys within 2 episodes of best,
    # prefer eligible interior grid points, then min mean nonanchor joint RMSE (valid, no frame0).
    ref_key = '0.1' if '0.1' in results else ('0.10' if '0.10' in results else str(candidates[min(1, len(candidates) - 1)]))
    ref = results[ref_key]
    ref_div1 = ref['div_nonanchor_ee_rms_mm']
    ref_div2 = ref['div_elbow_anchor_mm']
    best_phys = max(int(r['physics_draw0_success']) for r in results.values())
    eligible = []
    for lam in candidates:
        r = results[str(lam)]
        div1_ok = bool(np.isfinite(ref_div1) and ref_div1 > 0 and np.isfinite(r['div_nonanchor_ee_rms_mm']) and r['div_nonanchor_ee_rms_mm'] >= 0.8 * ref_div1)
        div2_ok = bool(np.isfinite(ref_div2) and ref_div2 > 0 and np.isfinite(r['div_elbow_anchor_mm']) and r['div_elbow_anchor_mm'] >= 0.8 * ref_div2)
        within2 = bool(int(r['physics_draw0_success']) >= best_phys - 2)
        r['div1_ok_80pct_ref0p1'] = div1_ok
        r['div2_ok_80pct_ref0p1'] = div2_ok
        r['phys_within_2_of_best'] = within2
        r['eligible'] = bool(div1_ok and div2_ok and within2)
        if r['eligible']:
            eligible.append(float(lam))

    interior_candidates = [float(lam) for lam in candidates if cand_min < float(lam) < cand_max]
    eligible_interior = [lam for lam in eligible if lam in interior_candidates]

    def _rmse_key(lam_val):
        r = results[str(lam_val)]
        rmse = r.get('mean_nonanchor_joint_rmse_rad_valid', float('nan'))
        return float(rmse) if np.isfinite(rmse) else float('inf')

    selected_from_interior = False
    if eligible_interior:
        eligible_interior.sort(key=_rmse_key)
        selected = float(eligible_interior[0])
        selected_from_interior = True
    elif eligible:
        eligible.sort(key=_rmse_key)
        selected = float(eligible[0])
    else:
        ranked = sorted([float(l) for l in candidates], key=lambda l: (-int(results[str(l)]['physics_draw0_success']), _rmse_key(l)))
        selected = float(ranked[0])

    selection_boundary = (not selected_from_interior) or (not (cand_min < selected < cand_max))

    out = {
        'selected_lambda': float(selected),
        'selection_boundary': bool(selection_boundary),
        'selected_from_eligible_interior': bool(selected_from_interior),
        'best_physics_draw0_success': int(best_phys),
        'reference_lambda': 0.1,
        'reference_lambda_key': ref_key,
        'interior_grid_points': interior_candidates,
        'candidates': results,
        'eligible_lambdas': [float(x) for x in eligible],
        'eligible_interior_lambdas': [float(x) for x in eligible_interior],
        'rule': 'eligible if div_nonanchor_ee_rms_mm>=80%*ref0.1 and div_elbow_anchor_mm>=80%*ref0.1 and physics_draw0_success>=best-2; prefer eligible interior grid points; among chosen pool min mean_nonanchor_joint_rmse_rad_valid (excluding frame0 and anchors, valid draws only); boundary if selected outside interior.',
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(out_path).with_suffix('.json.tmp')
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(Path(out_path))
    log(f'lambda selected={selected} boundary={selection_boundary} interior={selected_from_interior} -> {out_path}', log_path)
    return out


# ---------- CLI ----------

def cmd_select_lambda(args):
    select_lambda(args.raw_val, args.out, candidates=args.candidates, n_workers=args.workers, log_path=args.log)


def cmd_project(args):
    data = load_pose_dataset(POSE_DATASET)
    split = load_split(data, args.split)
    cfg = SolverConfig(tol=args.tol, max_iter=args.max_iter, n_retries=args.n_retries)
    project_raw_file(args.raw, split, args.lam, args.out, args.method, args.seed,
                     n_workers=args.workers, prior_mode=args.prior_mode, config=cfg, log_path=args.log,
                     derivative_order=args.derivative_order)


def cmd_verify_2pi(args):
    # 2pi regression: adding 2pi to joint targets should not happen in bounded physical space;
    # but we verify the solver is numerically stable and doesn't create 2pi jumps in recovery.
    # Build a synthetic case where an unbounded solver might jump by 2pi.
    log_path = args.log
    log('verify_2pi start', log_path)
    model, site, link4 = load_scene_cached()
    solver = BoundedSmoothSolver(model, site, link4)
    data = load_pose_dataset(POSE_DATASET)
    test = load_split(data, 'test')
    # pick a clip
    i = 0
    q0 = test['q'][i, 0]
    p_t = test['p'][i, POS]
    R_t = test['R'][i, POS]
    # prior: q0 constant shifted by 2pi on a joint where within bounds? jnt_range is ~[-2.9,2.9] so +2pi out of bounds
    # Instead test: prior control points near upper bound; ensure solver stays in bounds and no 2pi jump.
    c_prior = np.repeat(q0[None, :], 24, axis=0)
    c_prior[5:, 0] += 2 * np.pi  # deliberately out of bounds
    r = solver.solve(c_prior, q0, p_t, R_t, 0.1)
    ok = bool(r['bounds_ok'] and r['anchor_ok'] and np.max(np.abs(r['q_out'])) < 10.0)
    out = {'ok': ok, 'bounds_ok': r['bounds_ok'], 'anchor_ok': r['anchor_ok'],
           'q_abs_max': float(np.max(np.abs(r['q_out']))), 'max_violation_post': r['bound_violations_post']}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    log(f'verify_2pi ok={ok} {out}', log_path)
    return out


def build_parser():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    sp = sub.add_parser('select-lambda')
    sp.add_argument('--raw-val', required=True)
    sp.add_argument('--out', required=True)
    sp.add_argument('--candidates', nargs='+', type=float, default=[0.03, 0.1, 0.3, 1.0])
    sp.add_argument('--workers', type=int, default=4)
    sp.add_argument('--log', default=None)
    sp.set_defaults(func=cmd_select_lambda)

    sp = sub.add_parser('project')
    sp.add_argument('--derivative-order', type=int, choices=(1, 2), default=2,
                    help='1 for velocity cost, 2 for acceleration cost')
    sp.add_argument('--raw', required=True)
    sp.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    sp.add_argument('--lam', type=float, required=True)
    sp.add_argument('--out', required=True)
    sp.add_argument('--method', required=True)
    sp.add_argument('--seed', type=int, default=211)
    sp.add_argument('--workers', type=int, default=4)
    sp.add_argument('--prior-mode', default='raw', choices=['raw', 'zero_q0', 'euclidean'])
    sp.add_argument('--tol', type=float, default=TOL)
    sp.add_argument('--max-iter', type=int, default=MAX_ITER)
    sp.add_argument('--n-retries', type=int, default=N_RETRIES)
    sp.add_argument('--log', default=None)
    sp.set_defaults(func=cmd_project)

    sp = sub.add_parser('verify-2pi')
    sp.add_argument('--out', default=str(THIS_DIR / 'results' / 'verify_2pi.json'))
    sp.add_argument('--log', default=str(THIS_DIR / 'logs' / 'verify_2pi.log'))
    sp.set_defaults(func=cmd_verify_2pi)

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
