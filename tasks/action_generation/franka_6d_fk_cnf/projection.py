"""FP64 equality-constrained projection of normalized B-spline coefficients.

The 23x7 free coefficients ``beta`` are the normalized controls of a clamped
cubic B-spline whose control 0 is clamped to q0.  At the four anchor frames,

    a[j, i] = A[i,0] q0[j] + sum_k A[i,k+1] std[k,j] beta[k,j],

with A the anchor design matrix.  Stacking the 4x7 joints gives a 28-vector
``a = b(q0) + E beta``.  Minimizing 1/2 ||beta-beta_hat||^2 subject to the 24
6D anchor residuals is the same as minimizing
1/2 (a-a_hat)^T (E E^T)^{-1} (a-a_hat) with the same constraints; the optimal
coefficients are recovered by ``beta* = beta_hat + E^T (E E^T)^{-1} (a*-a_hat)``.

The solver is a damped FP64 SQP/KKT iteration on 28 primal / 24 dual variables.
Jacobians are obtained with ``torch.func.jacrev`` of a ``torch.vmap`` over the
four anchors (never finite differences).  With ``differentiable=True`` the
forward pass is still the converged FP64 solve, but gradients are those of an
*exact implicit function theorem* step at that solution: one differentiable
Newton solve of the KKT system with the converged primal/dual iterate detached.
This keeps the curvature term ``d(J^T lambda)/da`` (so it is exact IFT, not a
Gauss-Newton approximation) and does not build a graph through solver
iterations.  verify_kinematics.py checks it against finite differences.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch

import kinematics

ANCHOR_FRAMES = kinematics.ANCHOR_FRAMES
TOL_EQ = 1e-9          # m / rad, stricter than the 1e-6 acceptance threshold
TOL_STAT = 1e-7


@dataclass
class ProjectorConfig:
    damping: float = 1e-10
    tol_eq: float = TOL_EQ
    tol_stat: float = TOL_STAT
    max_line_search: int = 12
    declared_gradient: str = 'exact_implicit_ift_at_converged_solution'


class Projector:
    """Project normalized 23x7 priors onto four 6D TCP anchor targets.

    Args:
        basis: clamped cubic B-spline design matrix, shape (4,24), mapping the
            24 physical controls (control 0 = q0) to frames 16/32/48/64.
        coef_mean, coef_std: (23,7) training normalization of free controls:
            physical control k = coef_mean[k] + coef_std[k] * beta[k].
    """

    def __init__(self, basis, coef_mean, coef_std, *, damping: float = 1e-10,
                 tol_eq: float = TOL_EQ, tol_stat: float = TOL_STAT,
                 max_line_search: int = 12):
        b = torch.as_tensor(basis, dtype=torch.float64)
        self.mean = torch.as_tensor(coef_mean, dtype=torch.float64)
        self.std = torch.as_tensor(coef_std, dtype=torch.float64)
        if b.shape[1] != 24:
            raise ValueError('basis last dim must be 24')
        if b.shape[0] == 65:
            b = b[list(ANCHOR_FRAMES)]  # slice full (65,24) basis to anchor rows (4,24)
        if b.shape != (4, 24):
            raise ValueError('basis must be the (4,24) or (65,24) anchor design matrix')
        if self.mean.shape != (23, 7) or self.std.shape != (23, 7):
            raise ValueError('coef_mean / coef_std must be (23,7)')
        if torch.any(self.std <= 0):
            raise ValueError('coef_std must be strictly positive')
        self.basis0 = b[:, 0].clone()          # (4,)
        self.Afree = b[:, 1:].clone()          # (4,23)
        if not torch.allclose(b.sum(dim=1), torch.ones(4, dtype=b.dtype, device=b.device), atol=1e-8):
            raise ValueError('B-spline design matrix must partition unity (rows)')
        # E[j,i,k] = Afree[i,k] * std[k,j]  (joint-major anchor blocks).
        ej = self.Afree[None, :, :] * self.std.T[:, None, :]     # (7,4,23)
        gram = torch.einsum('jik,jpk->jip', ej, ej)               # (7,4,4) = E E^T
        self.W = torch.block_diag(*[torch.linalg.inv(g) for g in gram.unbind(0)])  # (28,28) = blkdiag((E E^T)^{-1})
        self.gram = gram
        self.gram_min_eig = float(torch.linalg.eigvalsh(gram).min())
        self.cfg = ProjectorConfig(float(damping), float(tol_eq), float(tol_stat),
                                   int(max_line_search))

    # ------------------------------------------------------------------ #
    # Anchor-space maps
    # ------------------------------------------------------------------ #
    def _b(self, q0: torch.Tensor) -> torch.Tensor:
        """(B,7,4) anchor angles from the mean coefficients and q0."""
        base = torch.einsum('ik,kl->li', self.Afree, self.mean)   # (7,4)
        return base[None] + self.basis0[None, None, :] * q0[:, :, None]

    def _Ebeta(self, beta: torch.Tensor) -> torch.Tensor:
        """(B,7,4) contribution E @ beta_flat."""
        return torch.einsum('ik,bkj->bji', self.Afree, self.std[None] * beta)

    def _W_apply(self, x: torch.Tensor) -> torch.Tensor:
        """(B,7,4) -> W x, W = (E E^T)^{-1}."""
        x_flat = x.reshape(x.shape[0], -1)  # (B,28)
        result = torch.matmul(self.W, x_flat[..., None]).squeeze(-1)  # (B,28)
        return result.reshape(*x.shape)      # (B,7,4)

    def _recover(self, beta, a_hat, a):
        d = self._W_apply(a - a_hat)                               # (B,7,4)
        dcoef = torch.einsum('ik,bji->bkj', self.Afree, d) * self.std[None]
        return beta + dcoef

    # ------------------------------------------------------------------ #
    # Residuals and vectorized Jacobians (jacrev of vmap over anchors)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _res_one(qi, pi, Ri):
        p, R, _ = kinematics.fk(qi)
        return kinematics.pose_residual(p, R, pi, Ri)

    def _g(self, a: torch.Tensor, tp: torch.Tensor, tr: torch.Tensor) -> torch.Tensor:
        """(B,7,4) anchor joints -> (B,4,6) residuals."""
        b = a.shape[0]
        nodes = a.transpose(1, 2).reshape(-1, 7)
        values = torch.vmap(self._res_one)(nodes, tp.reshape(-1, 3), tr.reshape(-1, 3, 3))
        return values.reshape(b, 4, 6)

    def _g_one(self, a_flat: torch.Tensor, tp: torch.Tensor, tr: torch.Tensor) -> torch.Tensor:
        """Single clip: (28,) -> (24,) residual in anchor-major order."""
        return self._g(a_flat.reshape(1, 7, 4), tp[None], tr[None]).reshape(24)

    def _jac(self, a_flat: torch.Tensor, tp: torch.Tensor, tr: torch.Tensor) -> torch.Tensor:
        """Batched Jacobian (B,24,28) of the flattened residual."""
        return torch.vmap(torch.func.jacrev(self._g_one))(a_flat, tp, tr)

    # ------------------------------------------------------------------ #
    # Damped FP64 SQP
    # ------------------------------------------------------------------ #
    def _kkt(self, J, g, grad, W, reg):
        """Solve [W+damp I, J^T; J, -damp I] [da; dlambda] = [-grad; -g]."""
        b = J.shape[0]
        mat = torch.zeros(b, 52, 52, dtype=J.dtype, device=J.device)
        mat[:, :28, :28] = W + reg[:, None, None] * torch.eye(28, dtype=J.dtype, device=J.device)
        mat[:, :28, 28:] = J.transpose(1, 2)
        mat[:, 28:, :28] = J
        mat[:, 28:, 28:] = -reg[:, None, None] * torch.eye(24, dtype=J.dtype, device=J.device)
        rhs = torch.cat((-grad, -g), dim=-1)
        try:
            sol = torch.linalg.solve(mat, rhs[..., None]).squeeze(-1)
        except torch.linalg.LinAlgError:
            sol = torch.linalg.lstsq(mat, rhs[..., None]).squeeze(-1)
        return sol[:, :28], sol[:, 28:]

    def _solve(self, a_hat, tp, tr, max_iter):
        b = a_hat.shape[0]
        a = a_hat.clone()
        lam = torch.zeros(b, 24, dtype=a.dtype, device=a.device)
        failed = torch.zeros(b, dtype=torch.bool, device=a.device)
        singular = torch.zeros(b, dtype=torch.bool, device=a.device)
        it_used = 0
        reg = (self.cfg.damping * self.W.diagonal(dim1=-2, dim2=-1).mean().clamp_min(1.0)).expand(b)
        for it in range(max_iter):
            g = self._g(a, tp, tr).reshape(b, 24)
            g_finite = torch.isfinite(g).all(-1)
            failed |= ~g_finite
            eq = g.abs().amax(-1)
            J = self._jac(a.reshape(b, 28), tp, tr)
            J_finite = torch.isfinite(J).reshape(b, -1).all(-1)
            failed |= ~J_finite
            # Zero out nonfinite J/g contributions for safe linear algebra; failed samples won't be accepted.
            g_safe = torch.where(g_finite[:, None], g, torch.zeros_like(g))
            J_safe = torch.where(J_finite[:, None, None], J, torch.zeros_like(J))
            grad = self._W_apply(a - a_hat).reshape(b, 28) + torch.bmm(
                J_safe.transpose(1, 2), lam[..., None]).squeeze(-1)
            stat = grad.abs().amax(-1)
            done = ((eq <= self.cfg.tol_eq) & (stat <= self.cfg.tol_stat)) | failed
            if bool(done.all()):
                it_used = it
                break
            da, dlam = self._kkt(J_safe, g_safe, grad, self.W, reg)
            da_finite = torch.isfinite(da).all(-1) & torch.isfinite(dlam).all(-1)
            failed |= (~done) & (~da_finite)
            done = done | failed
            da = torch.where((~done)[:, None], da, torch.zeros_like(da))
            dlam = torch.where((~done)[:, None], dlam, torch.zeros_like(dlam))
            # Full local KKT merit from start-of-step state.
            phi0 = 0.5 * (g_safe.pow(2).sum(-1) + grad.pow(2).sum(-1))
            a0, lam0 = a, lam
            alpha = torch.ones(b, dtype=a.dtype, device=a.device)
            accepted = torch.zeros(b, dtype=torch.bool, device=a.device)
            for _ in range(self.cfg.max_line_search):
                active = (~done) & (~accepted)
                if not bool(active.any()):
                    break
                a_trial = a0 + alpha[:, None, None] * da.reshape(b, 7, 4)
                gt = self._g(a_trial, tp, tr).reshape(b, 24)
                gt_finite = torch.isfinite(gt).all(-1)
                Jt = self._jac(a_trial.reshape(b, 28), tp, tr)
                Jt_finite = torch.isfinite(Jt).reshape(b, -1).all(-1)
                lam_t = lam0 + alpha[:, None] * dlam
                grad_t = self._W_apply(a_trial - a_hat).reshape(b, 28) + torch.bmm(
                    torch.where(Jt_finite[:, None, None], Jt, torch.zeros_like(Jt)).transpose(1, 2),
                    lam_t[..., None]).squeeze(-1)
                finite_t = gt_finite & Jt_finite & torch.isfinite(grad_t).all(-1)
                gt_safe = torch.where(gt_finite[:, None], gt, torch.zeros_like(gt))
                phit = 0.5 * (gt_safe.pow(2).sum(-1) + grad_t.pow(2).sum(-1))
                phit = torch.where(finite_t, phit, torch.full_like(phi0, torch.inf))
                ok = active & finite_t & (phit <= phi0 * (1.0 - 1e-4 * alpha))
                newly = ok & ~accepted
                if bool(newly.any()):
                    a = torch.where(newly[:, None, None], a_trial, a)
                    lam = torch.where(newly[:, None], lam_t, lam)
                    accepted |= newly
                alpha = torch.where(active & ~newly, alpha * 0.5, alpha)
            stalled = (~done) & (~accepted)
            if bool(stalled.any()):
                failed |= stalled
            it_used = it + 1
            if bool((done | failed).all()):
                break
        g = self._g(a, tp, tr).reshape(b, 24)
        J = self._jac(a.reshape(b, 28), tp, tr)
        J_sv = torch.where(torch.isfinite(J), J, torch.zeros_like(J))
        grad = self._W_apply(a - a_hat).reshape(b, 28) + torch.bmm(
            torch.where(torch.isfinite(J), J, torch.zeros_like(J)).transpose(1, 2),
            lam[..., None]).squeeze(-1)
        sv = torch.linalg.svdvals(J_sv)
        return a, lam, {
            'g': g, 'J': J, 'stationarity': grad,
            'min_sv': sv[:, -1], 'failed': failed, 'singular': singular,
            'iterations': it_used,
        }

    # ------------------------------------------------------------------ #
    # Exact IFT gradient wrapper (one differentiable KKT Newton step)
    # ------------------------------------------------------------------ #
    def _kkt_residual_one(self, z, a_hat_flat, tp, tr):
        a = z[:28].reshape(7, 4)
        lam = z[28:]
        g = self._g_one(a.reshape(28), tp, tr)
        J = torch.func.jacrev(self._g_one)(a.reshape(28), tp, tr)
        stat = self._W_apply((a - a_hat_flat.reshape(7, 4))[None]).reshape(28) + J.T @ lam
        return torch.cat((stat, g), dim=-1)

    def _implicit_step(self, a_star, lam, a_hat, tp, tr):
        b = a_star.shape[0]
        z0 = torch.cat((a_star.reshape(b, 28), lam), dim=-1).detach()
        a_hat_flat = a_hat.reshape(b, 28)
        A = torch.vmap(torch.func.jacrev(self._kkt_residual_one))(z0, a_hat_flat, tp, tr)
        # Protect unselected SO3 branches against NaN second derivatives; detach KKT matrix.
        A = torch.where(torch.isfinite(A), A, torch.zeros_like(A)).detach()
        F0 = torch.vmap(self._kkt_residual_one)(z0, a_hat_flat, tp, tr)
        F0 = torch.where(torch.isfinite(F0), F0, torch.zeros_like(F0))
        eye = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device).unsqueeze(0)
        reg = self.cfg.damping * A.diagonal(dim1=-2, dim2=-1).abs().mean(-1, keepdim=True).clamp_min(1.0)
        dz = -torch.linalg.solve(A + reg[:, :, None] * eye, F0[..., None]).squeeze(-1)
        return (z0 + dz)[:, :28].reshape(b, 7, 4)

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #
    def project(self, beta, q0, target_pos, target_rot, *, max_iter: int = 20,
                differentiable: bool = False) -> Tuple[torch.Tensor, Dict]:
        """Project beta (B,23,7) onto targets; return (beta_star, diagnostics).

        Shapes: q0 (B,7), target_pos (B,4,3), target_rot (B,4,3,3).  All
        computation is FP64 on the input device.  ``differentiable=False``
        returns a detached tensor; ``differentiable=True`` keeps exact IFT
        gradients with respect to beta, q0, target_pos and target_rot.
        """
        beta = torch.as_tensor(beta, dtype=torch.float64)
        q0 = torch.as_tensor(q0, dtype=torch.float64)
        tp = torch.as_tensor(target_pos, dtype=torch.float64)
        tr = torch.as_tensor(target_rot, dtype=torch.float64)
        if beta.ndim != 3 or beta.shape[1:] != (23, 7):
            raise ValueError('beta must have shape (B,23,7)')
        if q0.shape != (beta.shape[0], 7):
            raise ValueError('q0 must have shape (B,7)')
        if tp.shape != (beta.shape[0], 4, 3) or tr.shape != (beta.shape[0], 4, 3, 3):
            raise ValueError('targets must have shape (B,4,3) and (B,4,3,3)')
        b = beta.shape[0]
        a_hat = self._b(q0) + self._Ebeta(beta)
        with torch.no_grad():
            a_star, lam, diag = self._solve(a_hat.detach(), tp, tr, int(max_iter))
            beta_plain = self._recover(beta.detach(), a_hat.detach(), a_star)
        if differentiable:
            a_diff = self._implicit_step(a_star, lam, a_hat, tp, tr)
            beta_star = self._recover(beta.detach(), a_hat.detach(), a_star)
            beta_diff = self._recover(beta, a_hat, a_diff) - beta_star
            beta_out = beta_star + (beta_diff - beta_diff.detach())
        else:
            beta_out = beta_plain.detach()
        with torch.no_grad():
            g = diag['g']
            ge = g.reshape(b, 4, 6)
            pos_err = ge[..., :3].norm(dim=-1)
            rot_err = ge[..., 3:].norm(dim=-1)
            stations = diag['stationarity'].abs().amax(-1)
            eq = g.abs().amax(-1)
            nodes = a_star.transpose(1, 2).reshape(-1, 7)
            _, R_fk, _ = kinematics.fk(nodes)
            M = tr.transpose(-1, -2) @ R_fk.reshape(b, 4, 3, 3)
            near_pi = (((M.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5) < -1.0 + 1e-6)
            info = {
                'success': ((pos_err <= 1e-6).all(-1) & (rot_err <= 1e-6).all(-1)
                            & torch.isfinite(g).all(-1) & ~diag['failed']).cpu().numpy(),
                'converged': (eq <= self.cfg.tol_eq).cpu().numpy(),
                'failed': diag['failed'].cpu().numpy(),
                'iterations': int(diag['iterations']),
                'eq_residual': eq.cpu().numpy(),
                'stationarity_residual': stations.cpu().numpy(),
                'min_singular_value': diag['min_sv'].cpu().numpy(),
                'pos_error_m': pos_err.cpu().numpy(),
                'rot_error_rad': rot_err.cpu().numpy(),
                'near_pi_branches': near_pi.cpu().numpy(),
                'lambda_norm': lam.norm(dim=-1).cpu().numpy(),
                'beta_delta_rms': (beta_out.detach() - beta).pow(2).mean((1, 2)).sqrt().cpu().numpy(),
                'gradient_mode': self.cfg.declared_gradient,
                'variables': 28, 'equalities': 24,
                'fp64': True,
            }
        return beta_out, info


def project(beta, q0, target_pos, target_rot, *, basis=None, coef_mean=None,
            coef_std=None, projector: Projector = None, max_iter: int = 20,
            differentiable: bool = False):
    """Free-function adapter matching the handoff's ``projection.project``.

    A ``Projector`` instance may be supplied; otherwise basis/statistics must
    be provided explicitly.  This preserves a single solver implementation for
    training, sampling and evaluation callers.
    """
    if projector is None:
        if basis is None or coef_mean is None or coef_std is None:
            raise ValueError('provide projector or basis/coef_mean/coef_std')
        projector = Projector(basis, coef_mean, coef_std)
    return projector.project(beta, q0, target_pos, target_rot,
                             max_iter=max_iter, differentiable=differentiable)
