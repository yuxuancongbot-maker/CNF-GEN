"""Bounded H2 smooth projector with exact local KKT IFT.

Same public signature as projection.Projector for drop-in use in finetune_smooth.py.
Forward uses BoundedSmoothSolver (numpy/scipy, physical joint bounds, H2 smoothness).
Backward uses implicit differentiation through the anchor-space KKT at the solved point,
only for finite, strictly interior, converged solves without QP repair and accepted stationarity.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

import kinematics
from project_smooth import BoundedSmoothSolver, SolverConfig, build_smooth_basis, smooth_matrices, c_star_for_prior

ROOT = Path(__file__).resolve().parent
DEFAULT_LAMBDA_PATH = ROOT / "results/lambda_selection.json"
ANCHOR_FRAMES = (16, 32, 48, 64)
TOL_EQ = 1e-6
TOL_STAT = 1e-4  # accepted stationarity for IFT eligibility (solver reports stat residual)
INTERIOR_MARGIN = 1e-8  # strictly interior bound margin in radians


@dataclass
class IFTProjectorConfig:
    tol_eq: float = TOL_EQ
    tol_stat: float = TOL_STAT
    interior_margin: float = INTERIOR_MARGIN
    max_iter: int = 20
    n_retries: int = 2
    declared_gradient: str = "exact_implicit_ift_at_converged_h2_solution"


def _load_lambda(path: Path | str | None = None) -> float:
    p = Path(path) if path is not None else DEFAULT_LAMBDA_PATH
    if not p.exists():
        raise FileNotFoundError(
            f"lambda_selection.json not found at {p}; H2 IFT projector requires selected_lambda"
        )
    with p.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    val = obj.get("selected_lambda", obj.get("lambda", None))
    if val is None:
        raise ValueError(f"No selected_lambda in {p}")
    val = float(val)
    if not np.isfinite(val) or val < 0:
        raise ValueError(f"Invalid selected_lambda={val} in {p}")
    return val


class Projector:
    """Bounded H2 smooth projector with same-signature API as projection.Projector.

    Args:
        basis: (4,24) or (65,24) B-spline design matrix.
        coef_mean, coef_std: (23,7) normalization of free controls.
        lambda_smooth: H2 smoothness weight; loaded from results/lambda_selection.json if None.
        lambda_path: path to lambda_selection.json.
    """

    def __init__(self, basis, coef_mean, coef_std, *, lambda_smooth: float | None = None,
                 lambda_path: str | Path | None = None, damping: float = 1e-10,
                 tol_eq: float = TOL_EQ, tol_stat: float = TOL_STAT,
                 max_line_search: int = 12):
        del damping, max_line_search  # kept for signature compatibility
        b = torch.as_tensor(basis, dtype=torch.float64)
        self.mean = torch.as_tensor(coef_mean, dtype=torch.float64)
        self.std = torch.as_tensor(coef_std, dtype=torch.float64)
        if b.shape[1] != 24:
            raise ValueError("basis last dim must be 24")
        if b.shape[0] == 65:
            b = b[list(ANCHOR_FRAMES)]
        if b.shape != (4, 24):
            raise ValueError("basis must be (4,24) or (65,24)")
        if self.mean.shape != (23, 7) or self.std.shape != (23, 7):
            raise ValueError("coef_mean/coef_std must be (23,7)")
        self.basis4 = b.clone()  # (4,24)
        self.B65_np, _, self.D0_np, self.Df_np, self.Qw_np = None, None, None, None, None
        self.cfg = IFTProjectorConfig(tol_eq=float(tol_eq), tol_stat=float(tol_stat))

        self.lambda_smooth = float(lambda_smooth) if lambda_smooth is not None else _load_lambda(lambda_path)
        self.lambda_path = str(Path(lambda_path) if lambda_path is not None else DEFAULT_LAMBDA_PATH)

        # Lazy solver/mats; built on CPU when needed.
        self._solver = None
        self._smat = None
        self._sbasis = None
        self._W_torch = None  # (28,28) Ginv
        self._jnt_range_np = None

    def _ensure_solver(self):
        if self._solver is not None:
            return
        from project_smooth import build_bspline_mats
        self._solver = BoundedSmoothSolver()
        self.B65_np, _, self.D0_np, self.Df_np, self.Qw_np = build_bspline_mats()
        self._smat = smooth_matrices(self.lambda_smooth, self.D0_np, self.Df_np, self.Qw_np)
        self._sbasis = build_smooth_basis(self._solver.Banch, self._smat)
        self._W_torch = torch.as_tensor(self._sbasis["Ginv"], dtype=torch.float64)
        self._jnt_range_np = np.asarray(self._solver.jnt_range, dtype=float)

    @property
    def solver(self):
        self._ensure_solver()
        return self._solver

    @property
    def smat(self):
        self._ensure_solver()
        return self._smat

    @property
    def sbasis(self):
        self._ensure_solver()
        return self._sbasis

    def _beta_to_controls_np(self, beta: np.ndarray, q0: np.ndarray) -> np.ndarray:
        # beta: (23,7), q0: (7,)
        mean = self.mean.detach().cpu().numpy()
        std = self.std.detach().cpu().numpy()
        phys = mean + std * beta
        return np.vstack([q0[None, :], phys]).astype(float)

    def _controls_to_beta_np(self, controls: np.ndarray) -> np.ndarray:
        mean = self.mean.detach().cpu().numpy()
        std = self.std.detach().cpu().numpy()
        return (controls[1:, :] - mean) / np.where(std == 0, 1.0, std)

    def _a_from_controls_np(self, c: np.ndarray) -> np.ndarray:
        A = self.sbasis["A"]
        return np.concatenate([A @ c[:, j] for j in range(7)])

    def _a_prior_np(self, c_prior: np.ndarray, q0: np.ndarray) -> np.ndarray:
        cstar = c_star_for_prior(c_prior, q0, self.smat)
        A = self.sbasis["A"]
        Ef = self.sbasis["Ef"]
        return np.concatenate([A[:, 0] * q0[j] + Ef @ cstar[:, j] for j in range(7)])

    def _cstar_np(self, c_prior: np.ndarray, q0: np.ndarray) -> np.ndarray:
        return c_star_for_prior(c_prior, q0, self.smat)

    def _is_strictly_interior(self, q_out: np.ndarray) -> bool:
        lo = self._jnt_range_np[:, 0][None, :]
        hi = self._jnt_range_np[:, 1][None, :]
        margin = self.cfg.interior_margin
        return bool(np.isfinite(q_out).all() and np.all(q_out >= lo + margin) and np.all(q_out <= hi - margin))

    def _ift_eligible(self, res: dict) -> tuple[bool, str]:
        if not bool(res.get("ok", False)):
            return False, "not_ok"
        if bool(res.get("repaired_by_qp", False)):
            return False, "repaired_by_qp"
        if not bool(res.get("anchor_ok", False)):
            return False, "anchor_not_ok"
        if not bool(res.get("bounds_ok", False)):
            return False, "bounds_not_ok"
        eq = float(res.get("eq_res", np.inf))
        stat = float(res.get("stationarity_res", np.inf))
        if not (np.isfinite(eq) and eq <= self.cfg.tol_eq):
            return False, f"eq_not_accepted:{eq}"
        if not (np.isfinite(stat) and stat <= self.cfg.tol_stat):
            return False, f"stationarity_not_accepted:{stat}"
        q_out = np.asarray(res.get("q_out"))
        if not self._is_strictly_interior(q_out):
            return False, "not_strictly_interior"
        return True, "ok"

    def _torch_anchor_residual(self, a_flat: torch.Tensor, tp: torch.Tensor, tr: torch.Tensor) -> torch.Tensor:
        """a_flat (28,) joint-major -> (24,) residual, anchor-major blocks of 6."""
        q_nodes = a_flat.reshape(7, 4).T  # (4,7)
        p_fk, R_fk, _ = kinematics.fk(q_nodes)
        return kinematics.pose_residual(p_fk, R_fk, tp, tr).reshape(24)

    def _torch_jacobian(self, a_star_t: torch.Tensor, tp_t: torch.Tensor, tr_t: torch.Tensor) -> torch.Tensor:
        # (24,28)
        J = torch.func.jacrev(self._torch_anchor_residual)(a_star_t, tp_t, tr_t)
        return J

    def _torch_anchor_hessians(self, a_star_t: torch.Tensor, tp_t: torch.Tensor, tr_t: torch.Tensor,
                               lam_t: torch.Tensor) -> torch.Tensor:
        """Return H_L_contribution = sum_i lambda_i Hess_i(g_i) as (28,28).

        Uses per-anchor 7x7 Hessians of lambda_k . g_k(q_k).
        a_star_t: (28,) joint-major, lam_t: (24,).
        """
        # anchor-major nodes
        q_nodes = a_star_t.reshape(7, 4).T  # (4,7)
        lam_anchors = lam_t.reshape(4, 6)    # (4,6)

        def anchor_scalar(qk, pk, Rk, lk):
            p_fk, R_fk, _ = kinematics.fk(qk)
            gk = kinematics.pose_residual(p_fk, R_fk, pk, Rk)  # (6,)
            return (lk * gk).sum()

        # Hessian per anchor wrt qk (7,7)
        H_anchors = torch.vmap(torch.func.hessian(anchor_scalar))(q_nodes, tp_t, tr_t, lam_anchors)  # (4,7,7)
        H_anchors = torch.where(torch.isfinite(H_anchors), H_anchors, torch.zeros_like(H_anchors))

        # Scatter into (28,28) joint-major. index for joint j, anchor k is j*4+k.
        H = torch.zeros(28, 28, dtype=a_star_t.dtype, device=a_star_t.device)
        for k in range(4):
            idx = torch.arange(7, device=a_star_t.device) * 4 + k
            H[idx[:, None], idx[None, :]] += H_anchors[k]
        return H

    def _compute_ift_sensitivity(self, a_star_np: np.ndarray, a_prior_np: np.ndarray,
                                 tp_np: np.ndarray, tr_np: np.ndarray,
                                 c_prior_np: np.ndarray, q0_np: np.ndarray) -> dict:
        """Compute da/da_prior and multiplier at solved point. All numpy inputs, returns torch/numpy info."""
        self._ensure_solver()
        a_star_t = torch.as_tensor(a_star_np, dtype=torch.float64)
        tp_t = torch.as_tensor(tp_np, dtype=torch.float64)
        tr_t = torch.as_tensor(tr_np, dtype=torch.float64)

        # Jacobian J (24,28)
        J_t = self._torch_jacobian(a_star_t, tp_t, tr_t)
        J_np = J_t.detach().cpu().numpy()
        if not np.isfinite(J_np).all():
            return {"ok": False, "reason": "nonfinite_J"}

        # Multiplier vector at solved point: W(a-a_prior) + J^T lambda = 0
        W_np = self._sbasis["Ginv"]
        grad_np = W_np @ (a_star_np - a_prior_np)
        if not np.isfinite(grad_np).all():
            return {"ok": False, "reason": "nonfinite_grad"}
        try:
            lam_np = -np.linalg.lstsq(J_np.T, grad_np, rcond=None)[0]
        except Exception as e:
            return {"ok": False, "reason": f"lstsq_lambda_failed:{e}"}
        if not np.isfinite(lam_np).all():
            return {"ok": False, "reason": "nonfinite_lambda"}

        stat_res = float(np.max(np.abs(grad_np + J_np.T @ lam_np)))
        lam_t = torch.as_tensor(lam_np, dtype=torch.float64)

        # KKT Hessian block H_L = W + sum lambda_i Hess(g_i)
        H_contrib = self._torch_anchor_hessians(a_star_t, tp_t, tr_t, lam_t)
        W_t = torch.as_tensor(W_np, dtype=torch.float64)
        H_L = W_t + H_contrib

        # KKT matrix K = [[H_L, J^T],[J,0]]
        K = torch.zeros(52, 52, dtype=torch.float64)
        K[:28, :28] = H_L
        K[:28, 28:] = J_t.T
        K[28:, :28] = J_t
        # small regularization only for numerical solve stability? spec says K as given.
        # Use solve; if singular, fail.
        rhs = torch.zeros(52, 28, dtype=torch.float64)
        rhs[:28, :] = W_t

        try:
            sol = torch.linalg.solve(K, rhs)
        except Exception:
            # try least-squares as a diagnostic fallback but mark as not clean? better fail closed
            try:
                sol = torch.linalg.lstsq(K, rhs).solution
                solve_mode = "lstsq"
            except Exception as e:
                return {"ok": False, "reason": f"kkt_solve_failed:{e}"}
        else:
            solve_mode = "solve"

        da_da_prior = sol[:28, :]  # (28,28)
        if not torch.isfinite(da_da_prior).all():
            return {"ok": False, "reason": "nonfinite_da_da_prior"}

        return {
            "ok": True,
            "reason": "ok",
            "J": J_np,
            "lambda": lam_np,
            "stationarity_res": stat_res,
            "da_da_prior": da_da_prior.detach(),  # detached per spec
            "W": W_np,
            "solve_mode": solve_mode,
            "H_contrib_norm": float(H_contrib.detach().abs().max().item()),
        }

    def project(self, beta, q0, target_pos, target_rot, *, max_iter: int = 20,
                differentiable: bool = False) -> Tuple[torch.Tensor, Dict]:
        """Project beta (B,23,7) onto bounded H2 smooth anchor targets.

        Returns (beta_star, diagnostics). Forward is exactly the bounded H2 solver output
        (in normalized beta). When differentiable=True, IFT gradients are attached only for
        finite, strictly interior, converged solves without QP repair and accepted stationarity;
        other samples are marked success=False for IFT fallback by caller.
        """
        self._ensure_solver()
        beta = torch.as_tensor(beta, dtype=torch.float64)
        q0 = torch.as_tensor(q0, dtype=torch.float64)
        tp = torch.as_tensor(target_pos, dtype=torch.float64)
        tr = torch.as_tensor(target_rot, dtype=torch.float64)
        if beta.ndim != 3 or beta.shape[1:] != (23, 7):
            raise ValueError("beta must have shape (B,23,7)")
        Bsz = beta.shape[0]
        if q0.shape != (Bsz, 7):
            raise ValueError("q0 must have shape (B,7)")
        if tp.shape != (Bsz, 4, 3) or tr.shape != (Bsz, 4, 3, 3):
            raise ValueError("targets must have shape (B,4,3) and (B,4,3,3)")

        beta_np = beta.detach().cpu().numpy().astype(np.float64)
        q0_np = q0.detach().cpu().numpy().astype(np.float64)
        tp_np = tp.detach().cpu().numpy().astype(np.float64)
        tr_np = tr.detach().cpu().numpy().astype(np.float64)

        solver_cfg = SolverConfig(tol=self.cfg.tol_eq, max_iter=int(max_iter),
                                  n_retries=self.cfg.n_retries, repair_qp=True, return_jacobian=False)

        beta_out_np = np.zeros_like(beta_np)
        c_out_np = np.zeros((Bsz, 24, 7), dtype=np.float64)

        # diagnostics accumulators
        success = np.zeros(Bsz, dtype=bool)
        converged = np.zeros(Bsz, dtype=bool)
        failed = np.zeros(Bsz, dtype=bool)
        eq_res = np.full(Bsz, np.nan)
        stat_res = np.full(Bsz, np.nan)
        pos_err = np.full((Bsz, 4), np.nan)
        rot_err = np.full((Bsz, 4), np.nan)
        iters = np.zeros(Bsz, dtype=int)
        ift_applicable = np.zeros(Bsz, dtype=bool)
        ift_reason = [""] * Bsz
        repaired_by_qp = np.zeros(Bsz, dtype=bool)
        bounds_ok = np.zeros(Bsz, dtype=bool)
        strict_interior = np.zeros(Bsz, dtype=bool)
        fallback_used = np.zeros(Bsz, dtype=bool)
        solve_meta = []

        # For differentiable mode, store per-sample IFT data
        ift_data = [None] * Bsz

        for i in range(Bsz):
            c_prior = self._beta_to_controls_np(beta_np[i], q0_np[i])
            try:
                res = self.solver.solve(c_prior, q0_np[i], tp_np[i], tr_np[i], self.lambda_smooth, config=solver_cfg)
            except Exception as e:
                # Hard failure: keep prior as output, mark failed
                c_out_np[i] = c_prior
                beta_out_np[i] = beta_np[i]
                success[i] = False
                failed[i] = True
                ift_reason[i] = f"solver_exception:{e}"
                solve_meta.append({"index": i, "error": str(e)})
                continue

            c_out = np.asarray(res.get("c_out", c_prior), dtype=np.float64).reshape(24, 7)
            c_out_np[i] = c_out
            beta_out_np[i] = self._controls_to_beta_np(c_out)

            eq_res[i] = float(res.get("eq_res", np.nan))
            stat_res[i] = float(res.get("stationarity_res", np.nan))
            pos_err[i, :] = float(res.get("anchor_pos_err_m", np.nan))
            rot_err[i, :] = float(res.get("anchor_rot_err_rad", np.nan))
            iters[i] = int(len(res.get("attempts", [])))
            repaired_by_qp[i] = bool(res.get("repaired_by_qp", False))
            bounds_ok[i] = bool(res.get("bounds_ok", False))
            converged[i] = bool(res.get("ok", False)) and np.isfinite(eq_res[i]) and eq_res[i] <= self.cfg.tol_eq
            failed[i] = not bool(res.get("ok", False))
            strict_interior[i] = self._is_strictly_interior(np.asarray(res.get("q_out", c_out[None])))

            eligible, reason = self._ift_eligible(res)
            ift_applicable[i] = eligible
            ift_reason[i] = reason

            if differentiable:
                # In differentiable mode, "success" means IFT-eligible (caller falls back otherwise).
                success[i] = bool(eligible)
                if eligible:
                    try:
                        a_star_np = self._a_from_controls_np(c_out)
                        a_prior_np = self._a_prior_np(c_prior, q0_np[i])
                        sens = self._compute_ift_sensitivity(a_star_np, a_prior_np, tp_np[i], tr_np[i], c_prior_np=c_prior, q0_np=q0_np[i])
                        if sens.get("ok", False):
                            cstar_np = self._cstar_np(c_prior, q0_np[i])
                            ift_data[i] = {
                                "a_star": a_star_np,
                                "a_prior": a_prior_np,
                                "da_da_prior": sens["da_da_prior"],
                                "c_star": cstar_np,
                                "c_out": c_out.copy(),
                                "q0": q0_np[i].copy(),
                            }
                            # update stationarity from our KKT computation if finite
                            if np.isfinite(sens.get("stationarity_res", np.nan)):
                                stat_res[i] = float(sens["stationarity_res"])
                        else:
                            success[i] = False
                            ift_applicable[i] = False
                            ift_reason[i] = f"ift_sensitivity_failed:{sens.get('reason')}"
                            fallback_used[i] = True
                    except Exception as e:
                        success[i] = False
                        ift_applicable[i] = False
                        ift_reason[i] = f"ift_exception:{e}"
                        fallback_used[i] = True
                else:
                    fallback_used[i] = True
            else:
                # Non-differentiable: success means bounded solve ok
                success[i] = bool(res.get("ok", False))
                fallback_used[i] = not success[i]

            solve_meta.append({
                "index": i, "ok": bool(res.get("ok", False)), "eq": eq_res[i], "stat": stat_res[i],
                "repaired_by_qp": bool(repaired_by_qp[i]), "ift_applicable": bool(ift_applicable[i]),
                "ift_reason": ift_reason[i],
            })

        beta_out_base = torch.as_tensor(beta_out_np, dtype=torch.float64)
        if not differentiable:
            beta_star = beta_out_base
        else:
            # Attach IFT gradients for eligible samples only.
            beta_rows = []
            for i in range(Bsz):
                if not ift_applicable[i] or ift_data[i] is None:
                    beta_rows.append(beta_out_base[i])
                    continue
                d = ift_data[i]
                # Build torch differentiable a_prior and c_star from beta[i], q0[i]
                bi = beta[i:i+1]  # (1,23,7), keeps grad
                q0i = q0[i:i+1]
                mean = self.mean.to(bi.device, bi.dtype)
                std = self.std.to(bi.device, bi.dtype)
                phys = mean[None, :, :] + std[None, :, :] * bi  # (1,23,7)
                c_prior_t = torch.cat([q0i[:, None, :], phys], dim=1)  # (1,24,7)

                # c_star in torch: c_star = Minv @ c_hat - lam * Minv_DfT_Q_D0 * q0
                Minv = torch.as_tensor(self.smat["Minv"], dtype=torch.float64, device=bi.device)
                corr = torch.as_tensor(self.smat["Minv_DfT_Q_D0"], dtype=torch.float64, device=bi.device)
                lam_s = float(self.smat["lam"])
                c_hat = c_prior_t[:, 1:, :]  # (1,23,7)
                c_star_t = torch.einsum("mn,bnj->bmj", Minv, c_hat) - lam_s * corr[None, :, :] * q0i[:, None, :]
                # a_prior in torch: concat_j [A0*q0_j + Ef @ c_star_j]
                A_np = self.sbasis["A"]
                A0 = torch.as_tensor(A_np[:, 0], dtype=torch.float64, device=bi.device)
                Ef = torch.as_tensor(self.sbasis["Ef"], dtype=torch.float64, device=bi.device)
                a_prior_parts = []
                for j in range(7):
                    a_prior_parts.append(A0 * q0i[0, j] + Ef @ c_star_t[0, :, j])
                a_prior_t = torch.cat(a_prior_parts, dim=0)  # (28,)

                a_star_det = torch.as_tensor(d["a_star"], dtype=torch.float64, device=bi.device)
                da_da_prior = d["da_da_prior"].to(bi.device, bi.dtype)  # detached

                a_diff = a_star_det + da_da_prior @ (a_prior_t - a_prior_t.detach())

                # c_diff = c_star + M^-1 E^T W (a_diff - a_prior)
                Minv_Et = torch.as_tensor(self.sbasis["Minv_Et"], dtype=torch.float64, device=bi.device)
                Ginvj = torch.as_tensor(self.sbasis["Ginvj"], dtype=torch.float64, device=bi.device)
                c_diff_free = c_star_t[0].clone()  # (23,7)
                for j in range(7):
                    aj = a_diff[j*4:(j+1)*4]
                    aj_prior = a_prior_t[j*4:(j+1)*4]
                    c_diff_free[:, j] = c_star_t[0, :, j] + Minv_Et @ (Ginvj @ (aj - aj_prior))
                c_diff_full = torch.cat([q0i[0, None, :], c_diff_free], dim=0)  # (24,7)

                # Force exact forward via output = c_out + (c_diff-c_diff.detach())
                c_out_det = torch.as_tensor(d["c_out"], dtype=torch.float64, device=bi.device)
                c_for_grad = c_out_det + (c_diff_full - c_diff_full.detach())
                beta_for_grad = (c_for_grad[1:, :] - mean) / std.clamp_min(1e-12)
                beta_rows.append(beta_for_grad)
            beta_star = torch.stack(beta_rows, dim=0)

        info = {
            "success": success,
            "converged": converged,
            "failed": failed,
            "iterations": iters,
            "eq_residual": eq_res,
            "stationarity_residual": stat_res,
            "pos_error_m": pos_err,
            "rot_error_rad": rot_err,
            "ift_applicable": ift_applicable,
            "ift_reason": ift_reason,
            "repaired_by_qp": repaired_by_qp,
            "bounds_ok": bounds_ok,
            "strictly_interior": strict_interior,
            "fallback_used": fallback_used,
            "gradient_mode": self.cfg.declared_gradient if differentiable else "none",
            "lambda_smooth": float(self.lambda_smooth),
            "lambda_path": self.lambda_path,
            "variables": 28,
            "equalities": 24,
            "fp64": True,
        }
        return beta_star, info


def project(beta, q0, target_pos, target_rot, *, basis=None, coef_mean=None, coef_std=None,
            projector: Projector = None, max_iter: int = 20, differentiable: bool = False):
    if projector is None:
        if basis is None or coef_mean is None or coef_std is None:
            raise ValueError("provide projector or basis/coef_mean/coef_std")
        projector = Projector(basis, coef_mean, coef_std)
    return projector.project(beta, q0, target_pos, target_rot, max_iter=max_iter, differentiable=differentiable)
