"""MuJoCo showcase for full EE FK protocol.

Owns only this script and figures outputs. Uses actual official scene/FK,
actual physics condition table q0/draw indices, and actual evaluation outputs
when present. CPU OSMesa only.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

OSMESA_LIB = "/home/gcp-vm-new/workspace/cvpr2027/.tools/hardflow-d3il-20261201/render/lib/usr/lib/x86_64-linux-gnu"
os.environ["MUJOCO_GL"] = "osmesa"
os.environ["PYOPENGL_PLATFORM"] = "osmesa"
if OSMESA_LIB and OSMESA_LIB not in os.environ.get("LD_LIBRARY_PATH", ""):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = OSMESA_LIB + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    os.execvpe(sys.executable, [sys.executable] + sys.argv, env)

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "motion_field_fk_cnf_20261203"
SIM = HERE.parent / "motion_field_icml_20261202" / "sim"
for p in (str(HERE), str(OLD), str(SIM)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_common import (  # noqa: E402
    DT, DURATION, POS, fk_full, load_pose_dataset, load_scene,
    physical_joint_limits, query_trajectory, rotation_error,
)
from mujoco_eval import rollout as raw_rollout  # noqa: E402

PLAN_POS_TOL_M = 1e-6
PLAN_ROT_TOL_RAD = 1e-6
NONIDENTICAL_EE_RMS_MM = 1e-3  # paths with pairwise EE RMS below this are treated as identical
ELBOW_SEP_THRESHOLD_MM = 5.0    # disclosed "useful anchor-elbow separation" threshold
SMOOTH_CANDIDATES = ["smooth_seed211", "smooth_seed212", "smooth_seed213"]
EUCLIDEAN_CANDIDATES = ["euclidean_seed211", "zero_prior_seed211"]
CONTINUOUS_CANDIDATES = ["continuous_ik_seed211"]

COLORS = {
    "smooth": [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b",
    ],
    "euclidean": "#d62728",
    "continuous_ik": "#17becf",
    "gt": "#222222",
    "waypoint": "#c62828",
}


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def discover_prediction(pred_dir: Path, candidates: list[str]) -> tuple[str, Path] | None:
    for name in candidates:
        p = pred_dir / f"{name}.npz"
        if p.exists():
            return name, p
    return None


def load_eval_outputs(results_dir: Path) -> dict:
    out = {"per_method": {}, "summary": None}
    summary = results_dir / "metrics_summary.json"
    if summary.exists():
        try:
            out["summary"] = json.loads(summary.read_text())
        except Exception:
            out["summary"] = None
    for p in sorted(results_dir.glob("*_plan_summary.json")):
        name = p.name.replace("_plan_summary.json", "")
        try:
            out["per_method"][name] = json.loads(p.read_text())
        except Exception:
            pass
    return out


def draw_ids_for(traj: dict, max_draws: int | None = None) -> list[int]:
    n = int(traj["q"].shape[1]) if "q" in traj else 0
    if max_draws is not None:
        n = min(n, max_draws)
    return list(range(n))


def ee_elbow_for_draw(traj: dict, clip: int, draw: int, model, site, link4):
    t = np.arange(65) * DT
    q, mode, anomaly = query_trajectory(traj, int(clip), int(draw), t)
    q = np.asarray(q, dtype=np.float64)
    pos, rot, elbow = fk_full(q, model, site, link4)
    return {
        "q": q, "ee": np.asarray(pos, dtype=np.float64),
        "rot": np.asarray(rot, dtype=np.float64),
        "elbow": np.asarray(elbow, dtype=np.float64),
        "mode": mode, "anomaly": anomaly,
    }


def plan_ok_for_draw(q: np.ndarray, rot: np.ndarray, model) -> bool:
    if not np.isfinite(q).all():
        return False
    limits = physical_joint_limits(model)
    if np.any(q < limits[:, 0] - 1e-9) or np.any(q > limits[:, 1] + 1e-9):
        return False
    # anchor geometric check against itself is not enough; caller checks against targets
    return True


def evaluate_draw_against_targets(q, ee, rot, p_tgt, R_tgt, limits):
    if not np.isfinite(q).all() or not np.isfinite(ee).all() or not np.isfinite(rot).all():
        return False, {"finite": False}
    if np.any(q < limits[:, 0] - 1e-9) or np.any(q > limits[:, 1] + 1e-9):
        return False, {"joint_limit_violation": True}
    pos_err = np.linalg.norm(ee[POS] - p_tgt[POS], axis=-1)
    rot_err = np.array([rotation_error(rot[f], R_tgt[f]) for f in POS], dtype=np.float64)
    ok = bool(np.max(pos_err) <= PLAN_POS_TOL_M and np.max(rot_err) <= PLAN_ROT_TOL_RAD)
    return ok, {
        "finite": True,
        "joint_limit_violation": False,
        "max_pos_err_m": float(np.max(pos_err)),
        "max_rot_err_rad": float(np.max(rot_err)),
        "max_pos_err_mm": float(np.max(pos_err) * 1000),
        "max_rot_err_deg": float(np.rad2deg(np.max(rot_err))),
    }


def pairwise_ee_rms_mm(path_a, path_b):
    return float(np.sqrt(np.mean(np.square((path_a - path_b) * 1000.0))))


def pairwise_anchor_elbow_mm(elbow_a, elbow_b):
    d = np.linalg.norm(elbow_a[POS] - elbow_b[POS], axis=-1)
    return float(np.mean(d) * 1000.0)


def select_case(data, smooth_traj, model, site, link4):
    phys = np.asarray(data["physics_test_indices"], dtype=int)
    limits = physical_joint_limits(model)
    selection = {
        "rule": (
            "earliest physics test condition with at least 3 feasible "
            "nonidentical successful geometric paths and useful anchor-elbow separation"
        ),
        "physics_test_indices_order": phys.tolist(),
        "plan_pos_tol_m": PLAN_POS_TOL_M,
        "plan_rot_tol_rad": PLAN_ROT_TOL_RAD,
        "nonidentical_pairwise_ee_rms_mm_threshold": NONIDENTICAL_EE_RMS_MM,
        "useful_anchor_elbow_separation_threshold_mm": ELBOW_SEP_THRESHOLD_MM,
        "separation_definition": (
            "mean pairwise Euclidean distance of panda_link4 at anchor frames "
            "[16,32,48,64] over selected smooth draws, in mm"
        ),
        "feasible_definition": (
            "finite draw, within physical joint limits, and all anchor pos/rot errors "
            "within 1e-6 m/rad vs dataset pose targets"
        ),
        "nonidentical_definition": (
            "pairwise full 65-frame EE path RMS >= nonidentical threshold"
        ),
        "evaluated": [],
        "selected": None,
    }

    for clip in phys.tolist():
        p_tgt = np.asarray(data["p_test"][clip], dtype=np.float64)
        R_tgt = np.asarray(data["R_test"][clip], dtype=np.float64)
        draw_ids = draw_ids_for(smooth_traj)
        per_draw = []
        paths = {}
        for d in draw_ids:
            info = ee_elbow_for_draw(smooth_traj, clip, d, model, site, link4)
            ok, metrics = evaluate_draw_against_targets(info["q"], info["ee"], info["rot"], p_tgt, R_tgt, limits)
            per_draw.append({"draw": int(d), "plan_ok": bool(ok), **metrics, "query_mode": info["mode"], "anomaly": info["anomaly"]})
            paths[d] = info

        feasible = [d["draw"] for d in per_draw if d["plan_ok"]]
        # nonidentical among feasible: keep draws that are nonidentical to selected set
        feasible_nonident = []
        for d in feasible:
            if all(pairwise_ee_rms_mm(paths[d]["ee"], paths[k]["ee"]) >= NONIDENTICAL_EE_RMS_MM for k in feasible_nonident):
                feasible_nonident.append(d)

        # choose up to 5 with useful separation
        chosen = []
        chosen_sep = None
        if len(feasible_nonident) >= 3:
            # deterministic greedy: seed with pair having max anchor-elbow separation, then add best
            best_pair = None
            best_pair_sep = -1.0
            for i, di in enumerate(feasible_nonident):
                for dj in feasible_nonident[i + 1:]:
                    sep = pairwise_anchor_elbow_mm(paths[di]["elbow"], paths[dj]["elbow"])
                    if sep > best_pair_sep:
                        best_pair_sep = sep
                        best_pair = (di, dj)
            if best_pair is not None:
                chosen = [best_pair[0], best_pair[1]]
                remaining = [d for d in feasible_nonident if d not in chosen]
                while remaining and len(chosen) < 5:
                    # pick draw with max min-separation to chosen
                    best_d, best_score = None, -1.0
                    for d in remaining:
                        score = min(pairwise_anchor_elbow_mm(paths[d]["elbow"], paths[c]["elbow"]) for c in chosen)
                        if score > best_score:
                            best_d, best_score = d, score
                    chosen.append(best_d)
                    remaining.remove(best_d)
                # ensure >=3 and separation threshold on selected set
                if len(chosen) >= 3:
                    pair_seps = []
                    for i, di in enumerate(chosen):
                        for dj in chosen[i + 1:]:
                            pair_seps.append(pairwise_anchor_elbow_mm(paths[di]["elbow"], paths[dj]["elbow"]))
                    chosen_sep = float(np.mean(pair_seps)) if pair_seps else 0.0

        qualifies = bool(len(chosen) >= 3 and chosen_sep is not None and chosen_sep >= ELBOW_SEP_THRESHOLD_MM)
        eval_row = {
            "clip": int(clip),
            "episode_id": int(data["episode_test"][clip]),
            "start_frame": int(data["start_test"][clip]),
            "n_draws": len(draw_ids),
            "n_plan_ok": len(feasible),
            "n_feasible_nonidentical": len(feasible_nonident),
            "candidate_draws": chosen,
            "candidate_mean_anchor_elbow_separation_mm": chosen_sep,
            "qualifies": qualifies,
        }
        selection["evaluated"].append(eval_row)
        if qualifies and selection["selected"] is None:
            selection["selected"] = {
                **eval_row,
                "selected_draws": chosen[:5],
                "selected_draws_q0": np.asarray(data["q_test"][clip, 0], dtype=np.float64).tolist(),
                "per_draw": per_draw,
            }
            # keep paths for selected draw? caller will recompute; just store indices
    if selection["selected"] is None:
        raise RuntimeError(
            "No physics test condition satisfied the pre-specified showcase selection rule; "
            f"threshold={ELBOW_SEP_THRESHOLD_MM}mm. Evaluated {len(selection['evaluated'])} conditions."
        )
    return selection


def add_sphere(scene, pos, radius, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0, 0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3).reshape(-1),
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def add_capsule(scene, p0, p1, radius, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    if not np.isfinite(p0).all() or not np.isfinite(p1).all():
        return
    if np.linalg.norm(p1 - p0) < 1e-9:
        add_sphere(scene, p0, radius, rgba)
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
        np.eye(3).reshape(-1), np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, float(radius), p0, p1)
    scene.ngeom += 1


def add_path(scene, pts, rgba, radius=0.0035, stride=2):
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 2:
        return
    pts = pts[::max(1, int(stride))]
    for a, b in zip(pts[:-1], pts[1:]):
        add_capsule(scene, a, b, radius, rgba)


def add_axis_triad(scene, origin, rot, axis_len=0.035, radius=0.0022, alpha=0.95):
    """Draw small RGB axis triad for a desired pose frame."""
    origin = np.asarray(origin, dtype=np.float64)
    rot = np.asarray(rot, dtype=np.float64)
    colors = [
        [0.85, 0.15, 0.15, alpha],
        [0.15, 0.65, 0.20, alpha],
        [0.20, 0.35, 0.85, alpha],
    ]
    for i in range(3):
        end = origin + rot[:, i] * axis_len
        add_capsule(scene, origin, end, radius, np.array(colors[i], dtype=np.float32))


def _camera_lookat_distance(model, data, targets, ee_paths, elbow_paths):
    pts = [np.asarray(targets, dtype=np.float64)]
    for p in ee_paths:
        p = np.asarray(p, dtype=np.float64)
        if p.size:
            pts.append(p[::4])
    for p in elbow_paths:
        p = np.asarray(p, dtype=np.float64)
        if p.size:
            pts.append(p[::4])
    # Include actual robot bodies so the full arm/gripper are framed.
    body_ids = []
    for name in [
        "panda_link0", "panda_link1", "panda_link2", "panda_link3",
        "panda_link4", "panda_link5", "panda_link6", "panda_link7",
        "panda_hand", "panda_leftfinger", "panda_rightfinger",
    ]:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            body_ids.append(bid)
    if body_ids:
        pts.append(np.asarray(data.xpos[body_ids], dtype=np.float64))
    P = np.concatenate([p.reshape(-1, 3) for p in pts if p.size], axis=0)
    P = P[np.isfinite(P).all(axis=1)]
    lo, hi = P.min(axis=0), P.max(axis=0)
    extent = hi - lo
    # Aim at midpoint of robot + anchor/path extent so the full arm and
    # trajectory overlays stay in frame.
    look = (lo + hi) / 2.0
    # Distance from extent with margin for full arm, gripper, and overlays.
    span = float(np.max(extent))
    distance = max(1.20, min(1.80, 2.15 * span + 0.15))
    return look, distance


def render_condition(model, q_pose, targets, ee_paths, elbow_paths, labels, colors,
                     target_rots=None, size=(1280, 960)):
    data = mujoco.MjData(model)
    data.qpos[:7] = np.asarray(q_pose, dtype=np.float64)
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    look, distance = _camera_lookat_distance(model, data, targets, ee_paths, elbow_paths)
    look[2] += 0.06
    lookat = camera.lookat
    if lookat.strides == (0,):
        # The installed MuJoCo binding exposes the fixed mjtNum[3] as a
        # zero-stride view. The native camera struct stores these contiguously.
        lookat = np.lib.stride_tricks.as_strided(
            lookat, shape=(3,), strides=(lookat.itemsize,)
        )
    lookat[:] = look
    camera.distance = float(distance) + 0.08
    camera.azimuth = 132.0
    camera.elevation = -20.0

    # MuJoCo renderer requires offscreen framebuffer >= requested image size.
    # This only adjusts visual offscreen buffer, not physical scene geometry/dynamics.
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), int(size[0]))
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), int(size[1]))
    renderer = mujoco.Renderer(model, height=size[1], width=size[0])
    try:
        renderer.update_scene(data, camera=camera)
        sc = renderer.scene
        # draw elbow paths first (thinner)
        for lbl, ee, elbow, color in zip(labels, ee_paths, elbow_paths, colors):
            c = np.asarray(mcolors.to_rgba(color), dtype=np.float32)
            elbow_c = c.copy()
            elbow_c[3] = 0.55
            add_path(sc, elbow, elbow_c, radius=0.0020, stride=2)
        # EE paths on top
        for lbl, ee, elbow, color in zip(labels, ee_paths, elbow_paths, colors):
            c = np.asarray(mcolors.to_rgba(color), dtype=np.float32)
            add_path(sc, ee, c, radius=0.0036, stride=2)
        # Desired pose anchors and small axis triads (main framing has priority).
        for i, t in enumerate(np.asarray(targets, dtype=np.float64)):
            add_sphere(sc, t, 0.016, np.array([0.78, 0.16, 0.16, 1.0], dtype=np.float32))
            if target_rots is not None and i < len(target_rots):
                add_axis_triad(sc, t, target_rots[i], axis_len=0.030, radius=0.0018, alpha=0.9)
        img = renderer.render().copy()
    finally:
        del renderer
    return img


def method_label(name: str) -> str:
    mapping = {
        "continuous_ik_seed211": "Continuous IK",
        "euclidean_seed211": "Euclidean",
        "zero_prior_seed211": "Zero-prior Euclidean",
    }
    if name in mapping:
        return mapping[name]
    if name.startswith("smooth_seed"):
        return f"Smooth ({name.split('_seed')[-1]})"
    return name


def load_method_eval(results_dir: Path, method_name: str) -> dict | None:
    p = results_dir / f"{method_name}_plan_summary.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=OLD / "data" / "pose_dataset_eval.npz")
    ap.add_argument("--predictions", type=Path, default=HERE / "predictions")
    ap.add_argument("--results", type=Path, default=HERE / "results")
    ap.add_argument("--out", type=Path, default=HERE / "figures")
    ap.add_argument("--max-smooth-draws", type=int, default=5)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    data = load_pose_dataset(args.dataset)
    model, site, link4 = load_scene()

    smooth_found = discover_prediction(args.predictions, SMOOTH_CANDIDATES)
    eucl_found = discover_prediction(args.predictions, EUCLIDEAN_CANDIDATES)
    cont_found = discover_prediction(args.predictions, CONTINUOUS_CANDIDATES)

    missing = []
    if smooth_found is None:
        missing.append(f"smooth one of {SMOOTH_CANDIDATES}")
    if eucl_found is None:
        missing.append(f"euclidean one of {EUCLIDEAN_CANDIDATES}")
    if cont_found is None:
        missing.append(f"continuous IK one of {CONTINUOUS_CANDIDATES}")
    if missing:
        manifest = {
            "status": "waiting_for_predictions",
            "missing": missing,
            "selection_rule": "earliest physics test condition with at least 3 feasible nonidentical successful geometric paths and useful anchor-elbow separation",
            "note": "No figure generated; required actual predictions not yet available.",
        }
        (args.out / "fig_mujoco_showcase_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print("WAITING:", "; ".join(missing))
        return 2

    smooth_name, smooth_path = smooth_found
    eucl_name, eucl_path = eucl_found
    cont_name, cont_path = cont_found
    smooth_traj = load_npz(smooth_path)
    eucl_traj = load_npz(eucl_path)
    cont_traj = load_npz(cont_path)

    selection = select_case(data, smooth_traj, model, site, link4)
    sel = selection["selected"]
    clip = int(sel["clip"])
    q0 = np.asarray(data["q_test"][clip, 0], dtype=np.float64)
    gt_q = np.asarray(data["q_test"][clip], dtype=np.float64)
    gt_ee, gt_rot, gt_elbow = fk_full(gt_q, model, site, link4)
    targets = gt_ee[POS]

    smooth_draws = sel["selected_draws"][: max(3, min(args.max_smooth_draws, 5))]
    if len(smooth_draws) < 3:
        raise RuntimeError(f"selected only {len(smooth_draws)} smooth draws; need 3-5")

    # Collect paths for plotting
    entries = []  # (label, color, ee, elbow, kind, draw)
    for i, d in enumerate(smooth_draws):
        info = ee_elbow_for_draw(smooth_traj, clip, d, model, site, link4)
        entries.append({
            "label": f"Smooth draw {d}", "color": COLORS["smooth"][i % len(COLORS["smooth"])],
            "ee": info["ee"], "elbow": info["elbow"], "kind": "smooth",
            "method": smooth_name, "draw": int(d), "query_mode": info["mode"], "anomaly": info["anomaly"],
        })

    for name, traj, color, label in [
        (eucl_name, eucl_traj, COLORS["euclidean"], method_label(eucl_name)),
        (cont_name, cont_traj, COLORS["continuous_ik"], method_label(cont_name)),
    ]:
        info = ee_elbow_for_draw(traj, clip, 0, model, site, link4)
        entries.append({
            "label": f"{label} draw 0", "color": color,
            "ee": info["ee"], "elbow": info["elbow"], "kind": label.lower(),
            "method": name, "draw": 0, "query_mode": info["mode"], "anomaly": info["anomaly"],
        })

    img = render_condition(
        model, q0, targets,
        [e["ee"] for e in entries],
        [e["elbow"] for e in entries],
        [e["label"] for e in entries],
        [e["color"] for e in entries],
        target_rots=gt_rot[POS],
        size=(1280, 960),
    )

    t = np.arange(65) * DT
    fig = plt.figure(figsize=(13.5, 7.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.45, 1.0])

    ax_img = fig.add_subplot(gs[0, :3])
    ax_img.imshow(img)
    ax_img.set_axis_off()

    ax_leg = fig.add_subplot(gs[0, 3])
    ax_leg.axis("off")
    y = 0.98
    for e in entries:
        ax_leg.plot([0.02, 0.18], [y, y], color=e["color"], lw=2.6, transform=ax_leg.transAxes)
        ax_leg.text(0.22, y, e["label"], fontsize=7.5, va="center", transform=ax_leg.transAxes)
        y -= 0.065
    ax_leg.plot([0.02, 0.18], [y, y], color=COLORS["gt"], lw=1.6, ls="--", transform=ax_leg.transAxes)
    ax_leg.text(0.22, y, "Ground truth", fontsize=7.5, va="center", transform=ax_leg.transAxes)
    y -= 0.065
    ax_leg.scatter([0.10], [y], color=COLORS["waypoint"], s=28, transform=ax_leg.transAxes)
    ax_leg.text(0.22, y, "Anchor pose (t=16,32,48,64)", fontsize=7.0, va="center", transform=ax_leg.transAxes)
    y -= 0.085
    ax_leg.text(
        0.0, y,
        "Thick: EE path\nThin: panda_link4 elbow\nRGB triads: desired pose",
        fontsize=7.0, va="top", linespacing=1.4, transform=ax_leg.transAxes,
    )

    # Bottom-left: EE distance from start
    ax_ee = fig.add_subplot(gs[1, 0:2])
    gt_dist = np.linalg.norm(gt_ee - gt_ee[0], axis=-1) * 1000
    ax_ee.plot(t, gt_dist, color=COLORS["gt"], ls="--", lw=1.6, label="Ground truth")
    for e in entries:
        d = np.linalg.norm(e["ee"] - e["ee"][0], axis=-1) * 1000
        lw = 1.5 if e["kind"] == "smooth" else 1.8
        ax_ee.plot(t, d, color=e["color"], lw=lw, alpha=0.95)
    for j, f in enumerate(POS):
        ax_ee.axvline(f * DT, color="0.75", lw=0.7, alpha=0.7)
        ypos = ax_ee.get_ylim()[1] if ax_ee.get_ylim()[1] > ax_ee.get_ylim()[0] else 1.0
    # annotate anchor timesteps after limits settle
    ax_ee.set_xlabel("Time (s)")
    ax_ee.set_ylabel("EE distance from start (mm)")
    ax_ee.set_title("End-effector path magnitude", fontsize=9)
    ax_ee.grid(alpha=0.22)
    ymin, ymax = ax_ee.get_ylim()
    for f in POS:
        ax_ee.text(f * DT, ymax - 0.02 * (ymax - ymin), f"t={f}", fontsize=5.5,
                   ha="center", va="top", color="0.35", rotation=90)

    # Bottom-right: elbow x-z
    ax_el = fig.add_subplot(gs[1, 2:4])
    ax_el.plot(gt_elbow[:, 0], gt_elbow[:, 2], color=COLORS["gt"], ls="--", lw=1.6)
    for e in entries:
        ax_el.plot(e["elbow"][:, 0], e["elbow"][:, 2], color=e["color"], lw=1.4, alpha=0.95)
    for j, f in enumerate(POS):
        ax_el.scatter([gt_elbow[f, 0]], [gt_elbow[f, 2]], color=COLORS["waypoint"], s=14, zorder=3)
        ax_el.annotate(f"t={f}", (gt_elbow[f, 0], gt_elbow[f, 2]), textcoords="offset points",
                       xytext=(3, 3), fontsize=5.5, color="0.3")
    ax_el.set_xlabel("panda_link4 x (m)")
    ax_el.set_ylabel("panda_link4 z (m)")
    ax_el.set_title("Elbow trajectory at same anchors", fontsize=9)
    ax_el.grid(alpha=0.22)

    fig.suptitle("6D end-effector constraints preserve diverse arm motions", fontsize=12)

    png = args.out / "fig_mujoco_showcase.png"
    pdf = args.out / "fig_mujoco_showcase.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    eval_outputs = load_eval_outputs(args.results)
    method_eval = {}
    for e in entries:
        m = e["method"]
        if m not in method_eval:
            method_eval[m] = {
                "plan_summary_path": str(args.results / f"{m}_plan_summary.json"),
                "plan_summary_exists": (args.results / f"{m}_plan_summary.json").exists(),
                "physics_summary_exists": (args.results / f"{m}_physics_summary.json").exists(),
                "plan_summary": load_method_eval(args.results, m),
            }

    manifest = {
        "status": "ok",
        "figure": {
            "png": str(png),
            "pdf": str(pdf),
            "dpi": 300,
        },
        "actual_inputs": {
            "dataset": str(args.dataset),
            "predictions_dir": str(args.predictions),
            "results_dir": str(args.results),
            "official_scene_loader": "eval_common.load_scene/make_model (motion_field_icml_20261202/sim)",
            "fk": "eval_common.fk_full (independent MuJoCo FK)",
            "renderer": "mujoco.Renderer with MUJOCO_GL=osmesa",
        },
        "camera": {
            "type": "MjvCamera free camera",
            "lookat": "midpoint of robot and paths plus 0.06 m vertical offset",
            "distance": "computed from extent plus 0.08 m margin",
            "azimuth_deg": 132.0,
            "elevation_deg": -20.0,
        },
        "selection": selection,
        "illustrated_condition": {
            "clip": clip,
            "episode_id": int(data["episode_test"][clip]),
            "start_frame": int(data["start_test"][clip]),
            "physics_test_index": int(list(np.asarray(data["physics_test_indices"], dtype=int)).index(clip)),
            "q0": q0.tolist(),
            "q0_draw_indices_note": "q0 is the actual initial joint state from q_test[clip,0]; draw indices are prediction draw slots.",
            "smooth_draw_indices": smooth_draws,
            "euclidean_method": eucl_name,
            "euclidean_draw": 0,
            "continuous_ik_method": cont_name,
            "continuous_ik_draw": 0,
        },
        "methods": [
            {
                "label": e["label"], "method": e["method"], "draw": e["draw"],
                "kind": e["kind"], "query_mode": e["query_mode"], "anomaly": e["anomaly"],
            }
            for e in entries
        ],
        "evaluation_outputs": {
            "metrics_summary_exists": (args.results / "metrics_summary.json").exists(),
            "metrics_summary_path": str(args.results / "metrics_summary.json"),
            "per_method": method_eval,
        },
        "transparency": {
            "no_draw_changes": True,
            "no_prediction_files_modified": True,
            "selection_pre_specified": True,
            "selection_thresholds_disclosed": True,
            "only_actual_data": True,
        },
    }
    manifest_path = args.out / "fig_mujoco_showcase_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"WROTE {png}")
    print(f"WROTE {pdf}")
    print(f"WROTE {manifest_path}")
    print(f"SELECTED clip={clip} episode={int(data['episode_test'][clip])} smooth_draws={smooth_draws}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
