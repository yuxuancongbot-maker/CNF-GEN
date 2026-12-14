"""Generate the even-indexed half of the paired frozen-chair study."""

import json
import os
import time
from pathlib import Path

import numpy as np
from hy3d_field import HunyuanFieldEvaluator
from scipy.spatial import cKDTree
from warp_core import (
    CANONICAL_GRID_BOUND,
    DEFAULT_REG_STAGE1_RETRY,
    GRID_RES,
    N_SURFACE,
    align_visible_upright_sym,
    camera_from_npz,
    chamfer_symmetric,
    classify_visible,
    compute_vertex_normals,
    extract_surface,
    folding_audit,
    grid_points,
    load_json,
    sample_surface,
    solve_normal_matern_warp,
)


def oriented_mesh(volume, field, tokens, alignment, low=-1.0):
    # The archived extractor uses a span of 2 even for the canonical grid at -1.01.
    vertices, faces = extract_surface(volume, low, low + 2.0, GRID_RES)
    normals = compute_vertex_normals(vertices, faces)
    subset = np.linspace(0, len(vertices) - 1, min(64, len(vertices))).astype(int)
    _, gradients = field.eval_f0_grad_fp64(vertices[subset], tokens, alignment)
    if np.median(np.einsum("ij,ij->i", normals[subset], gradients)) < 0:
        normals = -normals
    return vertices, faces, normals


def draw(field, grid, source, images, entry, idx, seed):
    oid = entry["object_id"]
    with np.load(source / entry["path"]) as data:
        anchors = data["anchors"].astype(float)
        normals = data["normals"].astype(float)
        camera = camera_from_npz(data)
        depth = data["view_depth"].astype(float)
        hits = data["view_hit"].astype(bool)
        target = data["target_sdf"]
    with np.load(images / f"{oid}.visible.npz") as data:
        visible = data["points"].astype(float)

    tokens, timing = field.generate_tokens(images / f"{oid}.rgba.png", seed)
    tokens = tokens.half().float().clone()
    tokens64 = tokens.double()
    start = time.perf_counter()
    sdf, _ = field.canonical_sdf_grid(tokens, chunk=8192)
    identity = {"scale": 1.0, "rotation": np.eye(3), "translation": np.zeros(3)}
    verts, _, vertex_normals = oriented_mesh(sdf, field, tokens64, identity, -CANONICAL_GRID_BOUND)
    timing["canonical_s"] = time.perf_counter() - start

    start = time.perf_counter()
    alignment = align_visible_upright_sym(verts, vertex_normals, visible, anchors, normals)
    timing["alignment_s"] = time.perf_counter() - start

    start = time.perf_counter()
    volume = field.eval_grid_fp32(grid, tokens, alignment).reshape((GRID_RES,) * 3)
    raw, faces, raw_normals = oriented_mesh(volume, field, tokens64, alignment)
    timing["grid_eval_raw_s"] = time.perf_counter() - start

    def gradient(points):
        return field.eval_f0_grad_fp64(points, tokens64, alignment)

    start = time.perf_counter()
    args = (gradient, anchors, normals, raw, raw_normals)
    weights, residual, _ = solve_normal_matern_warp(*args)
    det = folding_audit(weights, anchors, raw)["surface_min_detJ"]
    retry = residual > 1e-11 or det <= 0.0
    if retry:
        alt, alt_residual, _ = solve_normal_matern_warp(*args, reg_s1=DEFAULT_REG_STAGE1_RETRY)
        alt_det = folding_audit(alt, anchors, raw)["surface_min_detJ"]
        if alt_residual < 1e-11 and (residual >= 1e-11 or alt_det > det):
            weights, residual, det = alt, alt_residual, alt_det
    timing["normal_warp_solve_s"] = time.perf_counter() - start

    start = time.perf_counter()
    warped = field.eval_grid_fp32(grid, tokens, alignment, anchors, weights)
    warped_mesh = extract_surface(warped.reshape((GRID_RES,) * 3))
    timing["grid_eval_normal_warp_s"] = time.perf_counter() - start

    gt = sample_surface(*extract_surface(target, -1.0, 1.0, 64), N_SURFACE, 7919 + idx)
    truth = gt[~classify_visible(gt, camera, depth, hits)]
    record = dict(
        seed=seed, oid=oid, retry=retry, residual=residual, det=det, timing=json.dumps(timing)
    )
    for arm, mesh in [("raw", (raw, faces)), ("warp", warped_mesh)]:
        pts = sample_surface(*mesh, N_SURFACE, idx + 10000)
        hidden = pts[~classify_visible(pts, camera, depth, hits)]
        record[arm] = hidden
        record[arm + "_cd"] = chamfer_symmetric(hidden, truth)
        record[arm + "_gap"] = float(cKDTree(pts).query(anchors)[0].max())
    return record


def main(parity):
    archive = os.environ.get(
        "GCNF_ARCHIVE_ROOT", Path(__file__).resolve().parents[4] / "datasets/cvpr2027"
    )
    tools = Path(archive).expanduser() / ".tools"
    base = tools / "hunyuan3d-cnf-20261125"
    images = tools / "hunyuan3d-cnf-v2-20261125/artifacts/inputs"
    source = tools / "sdfusion-pretrain/overnight-20261118/data"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("HF_HOME", str(Path.cwd() / ".hf-home"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    field = HunyuanFieldEvaluator(
        base / "resources/Hunyuan3D-2", base / "weights", steps=30, guidance=5.0
    )
    grid, _ = grid_points(GRID_RES, -1.0, 1.0, dtype=np.float32)
    for idx, entry in enumerate(load_json(source / "test.json")):
        if idx % 2 != parity:
            continue
        for rep in (0, 1):
            output = Path(f"chair_{idx}_{rep}.npz")
            if output.exists():
                continue
            seed = 20001 + idx + 1000 * rep
            record = draw(field, grid, source, images, entry, idx, seed)
            np.savez(output, **record)
            print(idx, rep, seed, record["residual"], record["det"], record["warp_cd"], flush=True)


if __name__ == "__main__":
    main(0)
