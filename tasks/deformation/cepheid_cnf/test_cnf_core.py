"""Offline deterministic CPU unit tests for tasks/deformation/cepheid_cnf."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MOD_DIR = Path(__file__).resolve().parent
for p in (str(MOD_DIR), str(ROOT / "experiments/learned_basis_hybrid_cnf/src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from cnf_core import (  # noqa: E402
    build_intrinsic_biharmonic_basis,
    evaluate_barycentric,
    gaussian_rbf_matrix,
    matern52_kernel_grad_x,
    matern52_kernel_matrix,
    project_barycentric_handles_batch,
    project_vertex_handles_batch,
    solve_value_and_jacobian_matern52,
)
from dt4d_prep import (  # noqa: E402
    main_connected_surface_vertices,
    unique_edges_from_faces,
)
from metrics import evaluate_arm_metrics, paired_bootstrap_ci  # noqa: E402


def _make_grid_mesh(nx: int = 8, ny: int = 8) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-0.5, 0.5, nx)
    ys = np.linspace(-0.5, 0.5, ny)
    verts = []
    for y in ys:
        for x in xs:
            verts.append([x, y, 0.05 * np.sin(3.0 * x) * np.cos(3.0 * y)])
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v00 = j * nx + i
            v10 = v00 + 1
            v01 = v00 + nx
            v11 = v01 + 1
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


class TestCepheidCnfCore(unittest.TestCase):
    def test_vertex_handle_projection_exact_for_all_three_bases(self) -> None:
        verts, faces = _make_grid_mesh(8, 8)
        edges = unique_edges_from_faces(faces)
        h_idx = np.array([0, 7, 27, 36, 56, 63], dtype=np.int64)
        rng = np.random.default_rng(42)
        raw = rng.normal(scale=0.05, size=(3, len(verts), 3))
        tgt = rng.normal(scale=0.1, size=(len(h_idx), 3))

        for name, basis in [
            ("gaussian", gaussian_rbf_matrix(verts, verts[h_idx], 0.25)),
            ("matern52", matern52_kernel_matrix(verts, verts[h_idx], 0.25)),
            ("biharmonic", build_intrinsic_biharmonic_basis(len(verts), edges, h_idx, alpha=4.0)),
        ]:
            corr, info = project_vertex_handles_batch(basis, raw, h_idx, tgt)
            self.assertTrue(info["ok"], msg=name)
            err = np.linalg.norm(corr[:, h_idx, :] - tgt[None], axis=-1).max()
            self.assertLess(err, 1e-12, msg=f"{name} err={err}")
            # Different samples must remain distinct off-handles
            pair_diff = np.linalg.norm(corr[0] - corr[1], axis=-1).mean()
            self.assertGreater(pair_diff, 1e-3, msg=name)

    def test_barycentric_off_vertex_handles_exact(self) -> None:
        verts, faces = _make_grid_mesh(8, 8)
        edges = unique_edges_from_faces(faces)
        rng = np.random.default_rng(7)
        raw = rng.normal(scale=0.04, size=(2, len(verts), 3))
        f_idx = np.array([2, 15, 40, 75], dtype=np.int64)
        bary = np.array(
            [[0.5, 0.3, 0.2], [0.25, 0.5, 0.25], [0.33, 0.33, 0.34], [0.6, 0.2, 0.2]],
            dtype=np.float64,
        )
        tgt = rng.normal(scale=0.08, size=(len(f_idx), 3))

        # 1) Euclidean C^2 Matérn-5/2
        corr_m, info_m = project_barycentric_handles_batch(
            verts, faces, raw, f_idx, bary, tgt, kernel="matern52", ell=0.25
        )
        self.assertTrue(info_m["ok"])
        pred_m = evaluate_barycentric(corr_m, faces, f_idx, bary)
        self.assertLess(np.linalg.norm(pred_m - tgt[None], axis=-1).max(), 1e-12)

        # 2) Intrinsic biharmonic basis centered on incident vertices of target triangles
        anchor_verts = np.unique(faces[f_idx].ravel())
        phi_biharm = build_intrinsic_biharmonic_basis(len(verts), edges, anchor_verts, alpha=4.0)
        corr_b, info = project_barycentric_handles_batch(
            verts, faces, raw, f_idx, bary, tgt, basis_all_override=phi_biharm
        )
        self.assertTrue(info["ok"])
        pred_at_pts = evaluate_barycentric(corr_b, faces, f_idx, bary)
        err = np.linalg.norm(pred_at_pts - tgt[None], axis=-1).max()
        self.assertLess(err, 1e-12)

    def test_matern52_analytic_grad_and_jacobian_constraint(self) -> None:
        rng = np.random.default_rng(123)
        pts = rng.normal(scale=0.3, size=(5, 3))
        ctrs = rng.normal(scale=0.3, size=(12, 3))
        ell = 0.25
        gamma_lin = 0.1
        g_analytic = matern52_kernel_grad_x(pts, ctrs, ell, gamma_lin=gamma_lin).numpy()

        eps = 1e-6
        g_fd = np.zeros_like(g_analytic)
        for d in range(3):
            dp = np.zeros((1, 3))
            dp[0, d] = eps
            kp = matern52_kernel_matrix(pts + dp, ctrs, ell, gamma_lin=gamma_lin).numpy()
            km = matern52_kernel_matrix(pts - dp, ctrs, ell, gamma_lin=gamma_lin).numpy()
            g_fd[:, d, :] = (kp - km) / (2.0 * eps)
        self.assertLess(np.max(np.abs(g_analytic - g_fd)), 1e-7)

        # Joint value + directional Jacobian solve
        verts, _ = _make_grid_mesh(6, 6)
        h_idx = np.array([0, 5, 14, 30, 35], dtype=np.int64)
        centers = verts[::2]  # 18 centers >= 5 + 3 constraints
        raw = rng.normal(scale=0.02, size=(len(verts), 3))
        tgt_val = rng.normal(scale=0.05, size=(len(h_idx), 3))
        jac_pts = verts[h_idx[:3]]
        jac_dirs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]) / np.array(
            [[1.0], [1.0], [np.sqrt(2.0)]]
        )
        raw_jac = np.zeros((3, 3))
        tgt_jac = np.array([[0.1, 0.0, 0.0], [0.0, -0.05, 0.0], [0.02, 0.03, 0.0]])

        corr, coeffs, info = solve_value_and_jacobian_matern52(
            verts,
            raw,
            h_idx,
            tgt_val,
            jac_pts,
            jac_dirs,
            raw_jac,
            tgt_jac,
            basis_centers=centers,
            ell=0.3,
        )
        self.assertTrue(info["ok"])
        val_err = np.linalg.norm(corr[h_idx] - tgt_val, axis=-1).max()
        self.assertLess(val_err, 1e-12)
        # Verify directional derivative of correction term matches target - raw
        grad_q = matern52_kernel_grad_x(jac_pts, centers, 0.3).numpy()  # [3, 3, D]
        pred_jac = np.einsum("jd,jdk,ck->jc", jac_dirs, grad_q, coeffs)
        jac_err = np.linalg.norm(pred_jac - (tgt_jac - raw_jac), axis=-1).max()
        self.assertLess(jac_err, 1e-12)

    def test_main_connected_component_excludes_orphan_and_island(self) -> None:
        verts, faces = _make_grid_mesh(5, 5)
        # Add 1 isolated vertex + 1 small 3-vertex island triangle
        extra_v = np.array(
            [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.1, 0.0, 0.0], [3.0, 0.1, 0.0]],
            dtype=np.float64,
        )
        all_v = np.vstack([verts, extra_v])
        island_f = np.array([[26, 27, 28]], dtype=np.int64)
        all_f = np.vstack([faces, island_f])
        main_v, info = main_connected_surface_vertices(all_v, all_f)
        self.assertEqual(len(main_v), 25)
        self.assertEqual(info["isolated_vertices"], 1)
        self.assertEqual(info["secondary_component_sizes"], [3])
        self.assertNotIn(25, main_v)
        self.assertNotIn(26, main_v)

    def test_metrics_and_bootstrap(self) -> None:
        verts, faces = _make_grid_mesh(6, 6)
        edges = unique_edges_from_faces(faces)
        h_idx = np.array([0, 5, 30, 35], dtype=np.int64)
        gt = 0.05 * verts
        pred = np.stack([gt + 0.002 * np.ones_like(gt), gt - 0.002 * np.ones_like(gt)], axis=0)
        pred[:, h_idx, :] = gt[h_idx]
        m = evaluate_arm_metrics(
            verts, faces, edges, h_idx, gt[h_idx], gt, pred, compute_crossings=False
        )
        self.assertLess(m["handle_max_err"], 1e-15)
        self.assertEqual(m["handle_pass_count"], 2)
        self.assertEqual(m["valid_pair_count"], 1)
        self.assertGreater(m["valid_pair_rmse_med"], 0.0)
        ci = paired_bootstrap_ci(np.array([1.0, 2.0, 3.0]), np.array([2.0, 3.0, 4.0]))
        self.assertAlmostEqual(ci["mean_diff"], -1.0)
        self.assertEqual(ci["wins_a_lower"], 3)


if __name__ == "__main__":
    unittest.main()
