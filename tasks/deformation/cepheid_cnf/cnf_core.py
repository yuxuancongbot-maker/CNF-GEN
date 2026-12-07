"""CNF basis functions and linear constraint operators for 3D handle deformation.

Delegates FP64 hard projection to `learned_basis_hybrid_cnf.projection.hard_project_H`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
from learned_basis_hybrid_cnf.projection import hard_project_H


def _as_points3(value: np.ndarray | torch.Tensor) -> torch.Tensor:
    pts = torch.as_tensor(value, dtype=torch.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        raise ValueError(f"Expected non-empty [N, 3] coordinates, got {tuple(pts.shape)}")
    if not torch.isfinite(pts).all():
        raise ValueError("Coordinates must be finite")
    return pts


def gaussian_rbf_matrix(
    points: np.ndarray | torch.Tensor,
    centers: np.ndarray | torch.Tensor,
    length_scale: float,
) -> torch.Tensor:
    """Evaluate radial Gaussian RBF matrix [N, K]."""
    pts = _as_points3(points)
    ctrs = _as_points3(centers).to(device=pts.device)
    if not math.isfinite(length_scale) or length_scale <= 0.0:
        raise ValueError("length_scale must be positive and finite")
    sq_dist = (pts[:, None, :] - ctrs[None, :, :]).square().sum(dim=-1)
    return torch.exp(-0.5 * sq_dist / (length_scale * length_scale))


def matern52_kernel_matrix(
    points: np.ndarray | torch.Tensor,
    centers: np.ndarray | torch.Tensor,
    length_scale: float,
    *,
    gamma_tr: float = 0.0,
    gamma_lin: float = 0.0,
) -> torch.Tensor:
    """Evaluate C^2 Matérn-5/2 kernel matrix [N, K] with optional weak affine terms."""
    pts = _as_points3(points)
    ctrs = _as_points3(centers).to(device=pts.device)
    if not math.isfinite(length_scale) or length_scale <= 0.0:
        raise ValueError("length_scale must be positive and finite")
    if gamma_tr < 0.0 or gamma_lin < 0.0:
        raise ValueError("gamma_tr and gamma_lin must be non-negative")
    dist = torch.linalg.vector_norm(pts[:, None, :] - ctrs[None, :, :], dim=-1)
    s = (5.0**0.5) * dist / length_scale
    radial = (1.0 + s + s.square() / 3.0) * torch.exp(-s)
    if gamma_tr == 0.0 and gamma_lin == 0.0:
        return radial
    return radial + gamma_tr + gamma_lin * (pts @ ctrs.T)


def matern52_kernel_grad_x(
    points: np.ndarray | torch.Tensor,
    centers: np.ndarray | torch.Tensor,
    length_scale: float,
    *,
    gamma_lin: float = 0.0,
) -> torch.Tensor:
    """Analytic spatial gradient d/dx k(x, c_j) of Matérn-5/2 kernel, shape [N, 3, K].

    For k(r) = (1 + a r + a^2 r^2 / 3) exp(-a r) with a = sqrt(5)/ell:
        dk/dr = -(a^2 / 3) r (1 + a r) exp(-a r)
        nabla_x k(x, c) = -(a^2 / 3) (1 + a r) exp(-a r) * (x - c) + gamma_lin * c
    This is smooth and well-defined at r = 0 (no 1/r singularity).
    """
    pts = _as_points3(points)
    ctrs = _as_points3(centers).to(device=pts.device)
    if not math.isfinite(length_scale) or length_scale <= 0.0:
        raise ValueError("length_scale must be positive and finite")
    a = (5.0**0.5) / length_scale
    diff = pts[:, None, :] - ctrs[None, :, :]  # [N, K, 3]
    r = torch.linalg.vector_norm(diff, dim=-1)  # [N, K]
    coeff = -(a * a / 3.0) * (1.0 + a * r) * torch.exp(-a * r)  # [N, K]
    grad = coeff[:, :, None] * diff  # [N, K, 3]
    if gamma_lin != 0.0:
        grad = grad + gamma_lin * ctrs[None, :, :]
    return grad.permute(0, 2, 1).contiguous()  # [N, 3, K]


def build_intrinsic_biharmonic_basis(
    n_verts: int,
    edges: np.ndarray,
    handle_idx: np.ndarray,
    *,
    alpha: float = 8.0,
) -> np.ndarray:
    """Build surface-intrinsic screened biharmonic Green's basis [N, K].

    Column k solves (I + alpha * L_sym)^2 phi_k = e_{handle_idx[k]}, where
    L_sym = I - D^{-1/2} A D^{-1/2} is the normalized mesh graph Laplacian.
    """
    if alpha <= 0.0 or not math.isfinite(alpha):
        raise ValueError("alpha must be positive and finite")
    edges = np.asarray(edges, dtype=np.int64)
    handle_idx = np.asarray(handle_idx, dtype=np.int64)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    data = np.ones(len(rows), dtype=np.float64)
    adj = sp.csr_matrix((data, (rows, cols)), shape=(n_verts, n_verts))
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    d_inv_sqrt = sp.diags(inv_sqrt)
    l_sym = sp.eye(n_verts, format="csc") - d_inv_sqrt @ adj @ d_inv_sqrt
    system = (sp.eye(n_verts, format="csc") + alpha * l_sym).tocsc()
    lu = spla.splu(system)

    basis = np.zeros((n_verts, len(handle_idx)), dtype=np.float64)
    for k, h in enumerate(handle_idx):
        rhs = np.zeros(n_verts, dtype=np.float64)
        rhs[int(h)] = 1.0
        y = lu.solve(rhs)
        basis[:, k] = lu.solve(y)
    return basis


def project_linear_basis_batch(
    basis_all: np.ndarray | torch.Tensor,
    constraint_rows: np.ndarray | torch.Tensor,
    raw_disp_batch: np.ndarray,
    raw_at_constraints: np.ndarray,
    target_at_constraints: np.ndarray,
    *,
    max_cond: float = 1e6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Project a batch of [S, N, 3] displacement fields onto H c = b using hard_project_H.

    Args:
        basis_all: [N, D] basis values at all query/mesh vertices.
        constraint_rows: [K, D] linear constraint matrix H applied to basis columns.
        raw_disp_batch: [S, N, 3] raw prior displacements.
        raw_at_constraints: [S, K, 3] raw prior values evaluated at the K constraints.
        target_at_constraints: [K, 3] target values for the K constraints.
    """
    phi_all = torch.as_tensor(basis_all, dtype=torch.float64)
    H = torch.as_tensor(constraint_rows, dtype=torch.float64)
    tgt = torch.as_tensor(target_at_constraints, dtype=torch.float64)
    S = raw_disp_batch.shape[0]
    D = phi_all.shape[1]
    c0 = torch.zeros((3, D), dtype=torch.float64)

    out = np.empty_like(raw_disp_batch, dtype=np.float64)
    last_info: dict[str, Any] = {}
    for s in range(S):
        raw_s = torch.as_tensor(raw_disp_batch[s], dtype=torch.float64)
        raw_c = torch.as_tensor(raw_at_constraints[s], dtype=torch.float64)
        residual = tgt - raw_c  # [K, 3]
        coeffs, info = hard_project_H(H, c0, residual.T, max_cond=max_cond)
        out[s] = (raw_s + phi_all @ coeffs.T).numpy()
        last_info = info
    return out, last_info


def project_vertex_handles_batch(
    basis_all: np.ndarray | torch.Tensor,
    raw_disp_batch: np.ndarray,
    handle_idx: np.ndarray,
    target_disp: np.ndarray,
    *,
    max_cond: float = 1e6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact FP64 CNF hard projection for vertex handle constraints u(v_{h_i}) = d_i."""
    phi = torch.as_tensor(basis_all, dtype=torch.float64)
    h_idx = np.asarray(handle_idx, dtype=np.int64)
    return project_linear_basis_batch(
        phi,
        phi[h_idx],
        raw_disp_batch,
        raw_disp_batch[:, h_idx, :],
        target_disp,
        max_cond=max_cond,
    )


def evaluate_barycentric(
    field_vertices: np.ndarray,
    faces: np.ndarray,
    face_indices: np.ndarray,
    bary_coords: np.ndarray,
) -> np.ndarray:
    """Evaluate a vertex field [..., N, C] at surface interior points given by (face_idx, bary)."""
    tri = faces[face_indices]  # [M, 3]
    w = bary_coords  # [M, 3]
    if field_vertices.ndim == 2:
        vals = field_vertices[tri]  # [M, 3, C]
        return np.einsum("mi,mic->mc", w, vals)
    if field_vertices.ndim == 3:
        vals = field_vertices[:, tri, :]  # [S, M, 3, C]
        return np.einsum("mi,smic->smc", w, vals)
    raise ValueError(f"Unsupported field_vertices ndim={field_vertices.ndim}")


def project_barycentric_handles_batch(
    src_norm: np.ndarray,
    faces: np.ndarray,
    raw_disp_batch: np.ndarray,
    face_indices: np.ndarray,
    bary_coords: np.ndarray,
    target_disp: np.ndarray,
    *,
    kernel: str = "matern52",
    ell: float = 0.20,
    basis_all_override: np.ndarray | None = None,
    max_cond: float = 1e6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact FP64 CNF projection for barycentric surface-interior handles u(p_i) = d_i."""
    query_pts = evaluate_barycentric(src_norm, faces, face_indices, bary_coords)
    raw_at_pts = evaluate_barycentric(raw_disp_batch, faces, face_indices, bary_coords)

    if basis_all_override is not None:
        phi_all = np.asarray(basis_all_override, dtype=np.float64)
    elif kernel == "matern52":
        phi_all = matern52_kernel_matrix(src_norm, query_pts, ell).numpy()
    elif kernel == "gaussian":
        phi_all = gaussian_rbf_matrix(src_norm, query_pts, ell).numpy()
    else:
        raise ValueError(f"Unknown kernel: {kernel}")

    # Linear operator matching piecewise-linear barycentric evaluation on the deformed mesh
    H = evaluate_barycentric(phi_all, faces, face_indices, bary_coords)
    return project_linear_basis_batch(
        phi_all, H, raw_disp_batch, raw_at_pts, target_disp, max_cond=max_cond
    )


def solve_value_and_jacobian_matern52(
    src_norm: np.ndarray,
    raw_disp_all: np.ndarray,
    handle_idx: np.ndarray,
    target_disp: np.ndarray,
    jac_points: np.ndarray,
    jac_dirs: np.ndarray,
    raw_jac_derivs: np.ndarray,
    target_jac_derivs: np.ndarray,
    *,
    basis_centers: np.ndarray,
    ell: float = 0.25,
    gamma_lin: float = 0.0,
    max_cond: float = 1e6,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Solve joint point-displacement + local directional-Jacobian constraints in FP64.

    Returns (corrected_disp [N, 3], coefficients [3, D], solver_info).
    """
    pts = _as_points3(src_norm)
    ctrs = _as_points3(basis_centers)
    h_idx = np.asarray(handle_idx, dtype=np.int64)
    h_pts = pts[h_idx]

    phi_all = matern52_kernel_matrix(pts, ctrs, ell, gamma_lin=gamma_lin)
    H_val = matern52_kernel_matrix(h_pts, ctrs, ell, gamma_lin=gamma_lin)
    grad_q = matern52_kernel_grad_x(jac_points, ctrs, ell, gamma_lin=gamma_lin)
    dirs = torch.as_tensor(jac_dirs, dtype=torch.float64)
    H_jac = torch.einsum("jd,jdk->jk", dirs, grad_q)

    H = torch.cat([H_val, H_jac], dim=0)
    raw_t = torch.as_tensor(raw_disp_all, dtype=torch.float64)
    res_val = torch.as_tensor(target_disp, dtype=torch.float64) - raw_t[h_idx]
    res_jac = torch.as_tensor(target_jac_derivs, dtype=torch.float64) - torch.as_tensor(
        raw_jac_derivs, dtype=torch.float64
    )
    rhs = torch.cat([res_val, res_jac], dim=0)  # [K_total, 3]
    c0 = torch.zeros((3, ctrs.shape[0]), dtype=torch.float64)
    coeffs, info = hard_project_H(H, c0, rhs.T, max_cond=max_cond)
    corrected = (raw_t + phi_all @ coeffs.T).numpy()
    return corrected, coeffs.numpy(), info
