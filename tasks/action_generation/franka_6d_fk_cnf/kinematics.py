"""Batched FP64 Panda forward kinematics derived from the original scene.

The chain constants below are read directly from the unmodified
``motion_field_icml_20261202/sim/franka_tabletop_free.xml`` (no generic robot
library is used).  Every fixed body pose and every revolute joint rotation is
applied with a batched torch Rodrigues / matrix product, so ``fk`` is fully
differentiable and can be vmapped/jacrev'd inside the FP64 projection layer.

Reference frames: base world; rotation columns are TCP-local axes expressed in
base coordinates; positions in metres, angles in radians.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

SCENE = Path(
    '/home/gcp-vm-new/workspace/cvpr2027/experiments/'
    'motion_field_icml_20261202/sim/franka_tabletop_free.xml'
)
ANCHOR_FRAMES = (16, 32, 48, 64)
N_COEFF = 24
N_FREE = 23
JOINT_AXIS = (0.0, 0.0, 1.0)  # every one of the seven panda joints, per scene

# Body fixed (translation in parent frame, quaternion (w,x,y,z), joint index).
# link8 has no joint; panda_hand carries ee_site at (0,0,0.105) with identity
# site quaternion, hence the site orientation equals the hand-frame orientation.
C = 0.707107  # sqrt(1/2) as written in the scene
CHAIN = (
    ((0.0, 0.0, 0.333), (1.0, 0.0, 0.0, 0.0), 0),
    ((0.0, 0.0, 0.0), (C, -C, 0.0, 0.0), 1),
    ((0.0, -0.316, 0.0), (C, C, 0.0, 0.0), 2),
    ((0.0825, 0.0, 0.0), (C, C, 0.0, 0.0), 3),
    ((-0.0825, 0.384, 0.0), (C, -C, 0.0, 0.0), 4),
    ((0.0, 0.0, 0.0), (C, C, 0.0, 0.0), 5),
    ((0.088, 0.0, 0.0), (C, C, 0.0, 0.0), 6),
    ((0.0, 0.0, 0.107), (1.0, 0.0, 0.0, 0.0), None),
    ((0.0, 0.0, 0.0), (0.92388, 0.0, 0.0, -0.382683), None),
)
LINK4_BODY_INDEX = 3  # panda_link4 body origin (before joint 4 rotation)
SITE_OFFSET = (0.0, 0.0, 0.105)


def scene_sha256() -> str:
    return hashlib.sha256(SCENE.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# Torch primitives
# --------------------------------------------------------------------------- #
def as_tensor(x, dtype=None):
    if torch.is_tensor(x):
        return x if dtype is None else x.to(dtype)
    return torch.as_tensor(x, dtype=torch.float64 if dtype is None else dtype)


def quat_to_matrix(q):
    """(...,4) unit quaternion (w,x,y,z) -> (...,3,3) rotation matrix."""
    q = as_tensor(q)
    w, x, y, z = q.unbind(-1)
    n = (w * w + x * x + y * y + z * z).clamp_min(1e-30).sqrt()
    w, x, y, z = w / n, x / n, y / n, z / n
    return torch.stack(
        (
            torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)), -1),
            torch.stack((2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)), -1),
            torch.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1),
        ),
        dim=-2,
    )


def rodrigues(axis, angle):
    """Batched Rodrigues rotation R = I + sin(a) K + (1-cos(a)) K^2.

    ``axis`` is (...,3) or broadcastable to ``angle`` (...,); ``angle`` is a
    tensor of rotation magnitudes.  No scipy / quaternion composition is used
    for the joint transforms.
    """
    angle = as_tensor(angle)
    axis = as_tensor(axis, dtype=angle.dtype).to(angle.device)
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    x, y, z = axis.unbind(-1)
    shape = angle.shape + (3, 3)
    k = torch.zeros(shape, dtype=angle.dtype, device=angle.device)
    k[..., 0, 1] = -z
    k[..., 0, 2] = y
    k[..., 1, 0] = z
    k[..., 1, 2] = -x
    k[..., 2, 0] = -y
    k[..., 2, 1] = x
    eye = torch.eye(3, dtype=angle.dtype, device=angle.device)
    return eye + angle.sin()[..., None, None] * k + (1 - angle.cos())[..., None, None] * (k @ k)


def _apply(R, v):
    """R (...,3,3) acting on v (...,3) or (3,)."""
    return torch.einsum('...ij,j->...i', R, v)


def fk(q):
    """Forward kinematics of the ee_site for q of shape (...,7).

    Returns ``(p, R, link4)`` with shapes ``(...,3), (...,3,3), (...,3)``.
    The link4 point is the panda_link4 body origin (elbow landmark).
    """
    q = as_tensor(q)
    if q.shape[-1] != 7:
        raise ValueError('q must have seven trailing joints')
    lead = q.shape[:-1]
    pos = torch.zeros(lead + (3,), dtype=q.dtype, device=q.device)
    rot = torch.eye(3, dtype=q.dtype, device=q.device).expand(lead + (3, 3)).clone()
    axis = torch.as_tensor(JOINT_AXIS, dtype=q.dtype, device=q.device)
    link4 = None
    for i, (dp, dq, joint) in enumerate(CHAIN):
        pos = pos + _apply(rot, torch.as_tensor(dp, dtype=q.dtype, device=q.device))
        rot = rot @ quat_to_matrix(torch.as_tensor(dq, dtype=q.dtype, device=q.device))
        if joint is not None:
            rot = rot @ rodrigues(axis, q[..., joint])
        if i == LINK4_BODY_INDEX:
            link4 = pos
    site = torch.as_tensor(SITE_OFFSET, dtype=q.dtype, device=q.device)
    p = pos + _apply(rot, site)  # site quaternion is identity in the scene
    return p, rot, link4


def fk_dict(q):
    """Compatibility helper: same FK as a named mapping."""
    p, R, link4 = fk(q)
    return {'pos': p, 'rot': R, 'link4': link4}


def so3_log(R, eps=1e-8):
    """SO(3) matrix logarithm -> rotation vector (...,3), radians.

    Small angles use the half-angle series; the pi branch uses the diagonal
    axis (the axis is non-unique at pi, which the solver records as a branch
    event).  ``R`` need not be exactly orthonormal; FP64 roundoff is fine.
    """
    R = as_tensor(R)
    diag = torch.diagonal(R, dim1=-2, dim2=-1)
    c = ((diag.sum(-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
    v = torch.stack(
        (R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]),
        dim=-1,
    )
    s = 0.5 * v.norm(dim=-1)
    theta = torch.atan2(s, c)
    axis = v / (2.0 * s).clamp_min(1e-12)[..., None]
    axis_pi = torch.sqrt(((diag + 1.0) * 0.5).clamp_min(0.0))
    sgn = torch.sign((axis_pi * v).sum(-1, keepdim=True))
    axis_pi = axis_pi * torch.where(sgn == 0, torch.ones_like(sgn), sgn)
    near_pi = c < (-1.0 + 1e-6)
    axis = torch.where(near_pi[..., None], axis_pi, axis)
    out = theta[..., None] * axis
    small = theta < eps
    return torch.where(small[..., None], (0.5 + theta[..., None] ** 2 / 12.0) * v, out)


def rotation_log(R, eps=1e-8):
    """Backwards-compatible alias of :func:`so3_log`."""
    return so3_log(R, eps=eps)


def pose_residual(p_fk, R_fk, p_target, R_target):
    """Six-vector residual [p(q)-p_target, Log(R_target^T R(q))^vee]."""
    p_target, R_target = as_tensor(p_target, dtype=p_fk.dtype), as_tensor(R_target, dtype=R_fk.dtype)
    return torch.cat((p_fk - p_target, so3_log(R_target.transpose(-1, -2) @ R_fk)), dim=-1)


def residual(q, p_target, R_target):
    """Per-pose 6D residual; computes FK internally from joint angles ``q``."""
    p, R, _ = fk(q)
    return pose_residual(p, R, p_target, R_target)


# --------------------------------------------------------------------------- #
# Clamped cubic B-spline anchor operator (same convention as train.py)
# --------------------------------------------------------------------------- #
def knots(n_control: int = N_COEFF, degree: int = 3, dtype=torch.float64):
    """Clamped uniform knot vector [0]*4, 1/21..20/21, [1]*4 (length 28)."""
    interior = n_control - degree - 1  # 20 knots at 1/21 .. 20/21
    return torch.cat(
        (
            torch.zeros(degree + 1, dtype=dtype),
            torch.arange(1, interior + 1, dtype=dtype) / float(interior + 1),
            torch.ones(degree + 1, dtype=dtype),
        )
    )


def bspline_basis(frames=(16, 32, 48, 64), n_control: int = N_COEFF, degree: int = 3,
                  total_frames: int = 65, dtype=torch.float64, device=None):
    """Design matrix (K,24) mapping clamped controls to frames ``frames``."""
    u = torch.as_tensor(frames, dtype=dtype, device=device) / float(total_frames - 1)
    u = torch.where(u == 1, u - 1e-14, u)
    t = knots(n_control, degree, dtype).to(u.device)
    y = ((u[:, None] >= t[:-1]) & (u[:, None] < t[1:])).to(dtype)
    for p in range(1, degree + 1):
        n = len(t) - 1 - p
        d1 = t[p:p + n] - t[:n]
        d2 = t[p + 1:p + 1 + n] - t[1:1 + n]
        left = torch.where(d1 != 0, (u[:, None] - t[:n]) / d1.clamp_min(1e-30), torch.zeros((), dtype=dtype, device=u.device))
        right = torch.where(d2 != 0, (t[p + 1:p + 1 + n] - u[:, None]) / d2.clamp_min(1e-30), torch.zeros((), dtype=dtype, device=u.device))
        y = left * y[:, :n] + right * y[:, 1:n + 1]
    return y


ANCHOR_BASIS = bspline_basis(ANCHOR_FRAMES)  # (4,24) at frames 16/32/48/64
