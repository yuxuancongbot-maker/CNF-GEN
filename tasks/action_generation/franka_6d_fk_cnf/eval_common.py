"""Shared, independent evaluation utilities for the EE-FK experiment.

Owned by the evaluation agent.  Deliberately depends only on MuJoCo / numpy /
scipy and reuses the original scene runtime *read-only*; it never imports the
kinematics agent's differentiable FK.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline, CubicHermiteSpline, CubicSpline
from scipy.spatial.transform import Rotation, Slerp

from franka_paths import SIM, scene_xml

ROOT = Path(__file__).resolve().parent
if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))

from mujoco_eval import (  # noqa: E402  (read-only reuse of original scene)
    CTRL as JOINT_LIMITS,
    FORCE as TORQUE_LIMITS,
    fk as raw_fk,
    rollout as raw_rollout,
)

DT = 1.0 / 15.0
DURATION = 64.0 / 15.0
POS = np.array([16, 32, 48, 64], dtype=int)
ANCHOR_NODES = np.array([0, 16, 32, 48, 64], dtype=float) * DT
KNOTS = np.concatenate([np.zeros(4), np.arange(1, 21) / 21.0, np.ones(4)])
SPLINE_DEGREE = 3
N_COEFF = 24


# --------------------------------------------------------------------------- #
# Scene / independent FK
# --------------------------------------------------------------------------- #
def make_model():
    import mujoco

    # The original make_model() uses an absolute mesh path from the export host.
    # Keep its checks when parsing the relocated scene in memory.
    model = mujoco.MjModel.from_xml_string(scene_xml())
    if model.opt.timestep != 0.002 or model.nu != 7:
        raise ValueError("Expected the seven-actuator Franka scene at 500 Hz")
    np.testing.assert_array_equal(model.actuator_ctrlrange, JOINT_LIMITS)
    np.testing.assert_array_equal(model.actuator_forcerange, TORQUE_LIMITS)
    if not (np.all(model.actuator_ctrllimited) and np.all(model.actuator_forcelimited)):
        raise ValueError("Missing Franka actuator limits")
    for i in range(7):
        joint = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        if joint != f'panda_joint{i+1}' or model.actuator_trnid[i, 0] != i:
            raise ValueError(f"Unexpected joint or actuator at index {i}")
    return model


def load_scene():
    model = make_model()
    site = int(mujoco_name2id(model, 'site', 'ee_site'))
    link4 = int(mujoco_name2id(model, 'body', 'panda_link4'))
    return model, site, link4


def mujoco_name2id(model, kind, name):
    import mujoco
    obj = {'site': mujoco.mjtObj.mjOBJ_SITE, 'body': mujoco.mjtObj.mjOBJ_BODY}[kind]
    return mujoco.mj_name2id(model, obj, name)


def fk_full(q, model=None, site=None, link4=None):
    """Independent FK: return (pos, rot, elbow) for (...,7) joint angles.

    Reads site_xpos / site_xmat and panda_link4 body xpos directly from MuJoCo.
    """
    import mujoco
    if model is None:
        model, site, link4 = load_scene()
    arr = np.asarray(q, dtype=np.float64)
    if arr.shape[-1] != 7:
        raise ValueError('q must end in seven joints')
    flat = arr.reshape(-1, 7)
    data = mujoco.MjData(model)
    pos = np.empty((flat.shape[0], 3))
    rot = np.empty((flat.shape[0], 3, 3))
    elbow = np.empty((flat.shape[0], 3))
    for i, pose in enumerate(flat):
        data.qpos[:7] = pose
        mujoco.mj_kinematics(model, data)
        pos[i] = data.site_xpos[site]
        rot[i] = data.site_xmat[site].reshape(3, 3)
        elbow[i] = data.xpos[link4]
    shape = arr.shape[:-1]
    return (pos.reshape(shape + (3,)), rot.reshape(shape + (3, 3)),
            elbow.reshape(shape + (3,)))


def rotation_error(rq, ri):
    """Geodesic angle (rad) between rotation matrices, shortest arc."""
    rq = np.asarray(rq)
    ri = np.asarray(ri)
    if rq.ndim == 2:
        return float(Rotation.from_matrix(ri @ rq.T).magnitude())
    return Rotation.from_matrix(ri @ np.swapaxes(rq, -1, -2)).magnitude()


def physical_joint_limits(model=None):
    """MuJoCo joint range (physical limits), distinct from actuator ctrl range."""
    if model is None:
        model, _, _ = load_scene()
    return np.asarray(model.jnt_range[:7], dtype=np.float64)


def model_hash(path=None):
    path = path or (SIM / 'franka_tabletop_free.xml')
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# Dataset loading (canonical file or independent fallback)
# --------------------------------------------------------------------------- #
def _get(d, *names):
    for name in names:
        if name in d.files:
            return d[name]
    return None


def load_pose_dataset(path, build_if_missing=True):
    """Load pose labels with flexible keys; build independent fallback if absent."""
    path = Path(path)
    if not path.exists():
        if not build_if_missing:
            raise FileNotFoundError(path)
        path = build_pose_dataset(ROOT / 'data' / 'pose_dataset_eval.npz')
    with np.load(path, allow_pickle=False) as d:
        keys = set(d.files)
        out = {k: d[k] for k in keys}
    q_test = out.get('q_test')
    if q_test is None:
        raise ValueError('dataset missing q_test')
    for split, n in (('train', None), ('val', None), ('test', len(q_test))):
        qk = f'q_{split}'
        if qk not in out:
            continue
        n = len(out[qk])
        # p / R / elbow: support p_train / p_val / p_test and p_all style.
        for base, shape in (('p', (n, 65, 3)), ('R', (n, 65, 3, 3)),
                            ('elbow', (n, 65, 3))):
            k = f'{base}_{split}'
            if k not in out:
                alt = _find_all(out, base, shape, n)
                if alt is not None:
                    out[k] = out[alt]
            if k in out and out[k].shape[0] != n:
                raise ValueError(f'{k}: first dim {out[k].shape[0]} != {n}')
    ci = out.get('constraint_indices', np.array([16, 32, 48, 64]))
    if not np.array_equal(np.asarray(ci, dtype=int), POS):
        raise ValueError(f'constraint_indices must be [16,32,48,64], got {ci}')
    out['constraint_indices'] = np.asarray(ci, dtype=int)
    out['_path'] = str(path)
    return out


def _find_all(out, base, shape, n):
    for k in (f'{base}_all', base, f'{base}_split'):
        if k in out and np.asarray(out[k]).shape == shape:
            return k
    return None


def build_pose_dataset(out_path):
    """Independent construction of pose labels from the original audited dataset."""
    src = SIM.parent / 'data' / 'droid_t65_dataset.npz'
    if not src.exists():
        raise FileNotFoundError(src)
    model, site, link4 = load_scene()
    with np.load(src, allow_pickle=False) as d:
        data = {k: d[k] for k in d.files}
    out = dict(data)
    for split in ('train', 'val', 'test'):
        q = data[f'q_{split}']
        p, R, elbow = fk_full(q.reshape(-1, 7), model, site, link4)
        n = len(q)
        out[f'p_{split}'] = p.reshape(n, 65, 3)
        out[f'R_{split}'] = R.reshape(n, 65, 3, 3)
        out[f'elbow_{split}'] = elbow.reshape(n, 65, 3)
    out['constraint_indices'] = POS.copy()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **out)
    return out_path


# --------------------------------------------------------------------------- #
# Trajectory representation / querying
# --------------------------------------------------------------------------- #
def fit_spline_controls(q_grid, anchor_weight=1e8, q0=None):
    """Fit 24 clamped cubic B-spline coefficients through a 65-frame grid.

    Anchors and the first coefficient are hard-clamped (large LS weight / exact
    substitution) so the saved controls reproduce them to numerical precision.
    """
    q_grid = np.asarray(q_grid, dtype=np.float64)          # (65,7)
    x = np.arange(65) / 64.0
    A = BSpline.design_matrix(x, KNOTS, SPLINE_DEGREE).toarray()   # (65,24)
    w = np.ones(65)
    w[POS] = anchor_weight
    c0 = q_grid[0] if q0 is None else np.asarray(q0, dtype=np.float64)
    rhs = q_grid - A[:, [0]] * c0[None, :]
    Aw = A * w[:, None]
    rw = rhs * w[:, None]
    free, *_ = np.linalg.lstsq(Aw[:, 1:], rw, rcond=None)
    c = np.empty((N_COEFF, q_grid.shape[1]))
    c[0] = c0
    c[1:] = free
    return c


def spline_value(coeff, seconds):
    """Exact continuous query of 24-coeff controls at physical seconds."""
    u = np.asarray(seconds, dtype=np.float64) / DURATION
    return BSpline(KNOTS, np.asarray(coeff, dtype=np.float64), SPLINE_DEGREE)(u)


def spline_derivative(coeff, seconds):
    """Time derivative (rad/s) of the exact spline at physical seconds."""
    u = np.asarray(seconds, dtype=np.float64) / DURATION
    return BSpline(KNOTS, np.asarray(coeff, dtype=np.float64), SPLINE_DEGREE).derivative()(u) / DURATION


def explicit_interp(q, qdot, seconds):
    """Fallback continuous query on the 65-frame grid (Hermite if qdot given)."""
    x = np.arange(65) * DT
    t = np.asarray(seconds, dtype=np.float64)
    out = np.empty(t.shape + (q.shape[-1],))
    for j in range(q.shape[-1]):
        if qdot is None:
            s = CubicSpline(x, q[..., j])
        else:
            s = CubicHermiteSpline(x, q[..., j], qdot[..., j])
        out[..., j] = s(t)
    return out


def query_trajectory(traj, clip, draw, seconds, validate_anchors=True):
    """Unified query: exact spline if controls exist, else explicit interpolation.

    traj is a dict-like loaded NPZ.  Returns (q_at_seconds, mode, anomaly).
    """
    seconds = np.asarray(seconds, dtype=np.float64)
    ctrl = traj.get('controls')
    anomaly = None
    if ctrl is not None:
        coeff = ctrl[clip, draw]
        q = spline_value(coeff, seconds)
        mode = 'exact_spline'
        if validate_anchors:
            grid_q = spline_value(coeff, np.arange(65) * DT)
            stored = traj['q'][clip, draw]
            dev = float(np.max(np.abs(grid_q[POS] - stored[POS])))
            if not np.isfinite(dev) or dev > 1e-6:
                anomaly = f'controls_vs_q_anchor_dev={dev:.3e}'
                q = explicit_interp(stored, traj.get('qdot')[clip, draw] if traj.get('qdot') is not None else None, seconds)
                mode = 'explicit_fallback'
    else:
        qd = traj.get('qdot')
        q = explicit_interp(traj['q'][clip, draw], None if qd is None else qd[clip, draw], seconds)
        mode = 'hermite' if qd is not None else 'cubic'
    return q, mode, anomaly


def rotation_from_R(R):
    return Rotation.from_matrix(R)


def slerp_reference(R_nodes, seconds):
    """SLERP through rotation matrices at ANCHOR_NODES."""
    rots = Rotation.from_matrix(np.asarray(R_nodes))
    s = Slerp(ANCHOR_NODES, rots)
    return s(np.asarray(seconds)).as_matrix()


def position_reference(p_nodes, seconds):
    s = CubicSpline(ANCHOR_NODES, np.asarray(p_nodes), axis=0)
    return s(np.asarray(seconds))
