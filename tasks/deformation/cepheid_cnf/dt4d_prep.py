"""DeformingThings4D (.anime) reader and main-connected-surface FPS preprocessing."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_anime_header(path: Path) -> tuple[int, int, int]:
    with path.open("rb") as f:
        nf, nv, nfa = struct.unpack("<iii", f.read(12))
    return int(nf), int(nv), int(nfa)


def load_anime_mesh_and_frames(
    path: Path,
    frame_numbers: list[int] | None = None,
    *,
    require_finite: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Read source vertices [V, 3], faces [F, 3], and requested frame offsets {f: [V, 3]}."""
    with path.open("rb") as stream:
        nf, nv, nfa = struct.unpack("<iii", stream.read(12))
        if nf < 2 or nv <= 0 or nfa <= 0:
            raise ValueError(f"Invalid .anime header in {path}: {(nf, nv, nfa)}")
        verts = np.fromfile(stream, dtype="<f4", count=nv * 3).reshape(nv, 3).astype(np.float64)
        faces = np.fromfile(stream, dtype="<i4", count=nfa * 3).reshape(nfa, 3).astype(np.int64)
        block_start = stream.tell()
        block_size = nv * 12
        if path.stat().st_size != block_start + (nf - 1) * block_size:
            raise ValueError(f"Truncated .anime file: {path}")

        req = list(range(1, nf)) if frame_numbers is None else sorted(set(frame_numbers))
        offsets: dict[int, np.ndarray] = {}
        for f_idx in req:
            if not (1 <= f_idx < nf):
                raise ValueError(f"Frame {f_idx} out of range [1, {nf - 1}] for {path}")
            stream.seek(block_start + (f_idx - 1) * block_size)
            arr = np.fromfile(stream, dtype="<f4", count=nv * 3).reshape(nv, 3).astype(np.float64)
            if require_finite and not np.isfinite(arr).all():
                raise ValueError(f"Non-finite offsets in {path.name} frame {f_idx}")
            offsets[f_idx] = arr
    return verts, faces, offsets


def deterministic_fps(points: np.ndarray, k: int, *, seed: int = 0) -> np.ndarray:
    """Deterministic farthest-point sampling on [M, 3] float64 coordinates."""
    pts = np.asarray(points, dtype=np.float64)
    n = pts.shape[0]
    if k <= 0 or k > n:
        raise ValueError(f"Invalid FPS count k={k} for n={n}")
    rng = np.random.default_rng(seed)
    start = int(rng.integers(0, n))
    selected = np.empty(k, dtype=np.int64)
    selected[0] = start
    min_sq = np.sum((pts - pts[start]) ** 2, axis=1)
    for i in range(1, k):
        nxt = int(np.argmax(min_sq))
        selected[i] = nxt
        sq = np.sum((pts - pts[nxt]) ** 2, axis=1)
        min_sq = np.minimum(min_sq, sq)
    return selected


def unique_edges_from_faces(faces: np.ndarray) -> np.ndarray:
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    edges = np.sort(np.vstack([e01, e12, e20]), axis=1)
    return np.unique(edges, axis=0)


def main_connected_surface_vertices(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    area_eps: float = 1e-12,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return sorted vertex indices belonging to the largest connected surface component
    with at least one non-degenerate incident face."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    valid_faces = faces[areas > area_eps]
    if len(valid_faces) == 0:
        raise ValueError("Mesh has no non-degenerate faces")

    edges = unique_edges_from_faces(valid_faces)
    n = len(verts)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    adj = sp.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    n_comp, labels = connected_components(adj, directed=False)

    # Count only vertices that actually appear in valid_faces
    in_surface = np.zeros(n, dtype=bool)
    in_surface[valid_faces.ravel()] = True
    best_comp = -1
    best_size = -1
    surface_comp_sizes = []
    for c in range(n_comp):
        sz = int((in_surface & (labels == c)).sum())
        if sz > 0:
            surface_comp_sizes.append(sz)
            if sz > best_size:
                best_size = sz
                best_comp = c

    main_verts = np.flatnonzero(in_surface & (labels == best_comp))
    info = {
        "total_vertices": n,
        "surface_vertices": int(in_surface.sum()),
        "isolated_vertices": int((~in_surface).sum()),
        "surface_component_count": len(surface_comp_sizes),
        "main_component_vertices": int(len(main_verts)),
        "secondary_component_sizes": sorted(surface_comp_sizes, reverse=True)[1:],
    }
    return main_verts, info


def contract_mesh_and_select_handles(
    raw_verts: np.ndarray,
    raw_faces: np.ndarray,
    *,
    n_keep: int = 3000,
    n_handles: int = 15,
    seed: int = 0,
) -> dict[str, Any]:
    """Contract a high-res DT4D mesh to n_keep vertices (Cepheid's 3k training density)
    and select n_handles strictly on the main connected surface component."""
    kept_idx = deterministic_fps(raw_verts, n_keep, seed=seed)
    kept_idx = np.sort(kept_idx)
    kept_verts = raw_verts[kept_idx]

    # Map every raw vertex to nearest kept vertex
    tree = cKDTree(kept_verts)
    _, nearest = tree.query(raw_verts, workers=-1)
    remapped = nearest[raw_faces]

    # Keep non-collapsed triangles with unique canonical vertex triples
    non_collapsed = (
        (remapped[:, 0] != remapped[:, 1])
        & (remapped[:, 1] != remapped[:, 2])
        & (remapped[:, 2] != remapped[:, 0])
    )
    cand = remapped[non_collapsed]
    canon = np.sort(cand, axis=1)
    _, first_unique = np.unique(canon, axis=0, return_index=True)
    faces = cand[np.sort(first_unique)].astype(np.int64)
    edges = unique_edges_from_faces(faces)

    # Center source coordinates (keep original scale; Cepheid normalizes internally)
    centroid = kept_verts.mean(axis=0)
    source_centered = kept_verts - centroid
    bbox_diag = float(np.linalg.norm(source_centered.max(0) - source_centered.min(0)))
    source_norm = source_centered / bbox_diag

    # Select handles on the largest connected non-degenerate surface component
    main_verts, comp_info = main_connected_surface_vertices(source_norm, faces)
    local_sel = deterministic_fps(source_norm[main_verts], n_handles, seed=seed)
    handle_idx = np.sort(main_verts[local_sel])

    return {
        "source": source_centered,
        "source_norm": source_norm,
        "bbox_diag": bbox_diag,
        "faces": faces,
        "edges": edges,
        "kept_indices": kept_idx,
        "handle_indices": handle_idx,
        "handle_original_indices": kept_idx[handle_idx],
        "main_component_vertices": main_verts,
        "component_info": comp_info,
    }


def select_moderate_and_large_frames(
    anime_path: Path,
    kept_indices: np.ndarray,
    bbox_diag: float,
) -> tuple[int, int, dict[str, Any]]:
    """Deterministically pick the 50th-percentile (moderate) and 90th-percentile (large)
    motion frames among all strictly finite frames in the clip."""
    _, _, all_offsets = load_anime_mesh_and_frames(
        anime_path, frame_numbers=None, require_finite=False
    )
    valid_rms: list[tuple[int, float]] = []
    nonfinite_frames: list[int] = []
    for f_idx, arr in sorted(all_offsets.items()):
        if not np.isfinite(arr).all():
            nonfinite_frames.append(f_idx)
            continue
        disp = arr[kept_indices] / bbox_diag
        rms = float(np.sqrt(np.mean(np.sum(disp * disp, axis=-1))))
        if rms > 1e-4:
            valid_rms.append((f_idx, rms))
    if len(valid_rms) < 2:
        raise ValueError(f"Not enough finite moving frames in {anime_path.name}")

    rms_vals = np.array([r for _, r in valid_rms], dtype=np.float64)
    p50_target = float(np.percentile(rms_vals, 50))
    p90_target = float(np.percentile(rms_vals, 90))

    mod_idx = int(np.argmin(np.abs(rms_vals - p50_target)))
    lrg_idx = int(np.argmin(np.abs(rms_vals - p90_target)))
    if lrg_idx == mod_idx:
        lrg_idx = int(np.argmax(rms_vals))

    f_mod, r_mod = valid_rms[mod_idx]
    f_lrg, r_lrg = valid_rms[lrg_idx]
    return (
        f_mod,
        f_lrg,
        {
            "valid_moving_frames": len(valid_rms),
            "nonfinite_frames": len(nonfinite_frames),
            "moderate_frame": f_mod,
            "moderate_rms": r_mod,
            "large_frame": f_lrg,
            "large_rms": r_lrg,
        },
    )
