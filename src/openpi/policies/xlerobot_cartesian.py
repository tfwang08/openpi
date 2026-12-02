"""Bimanual tabletop XLeRobot action codec. Joint order is left, then right."""

import numpy as np
from scipy.spatial.transform import Rotation

# Serial chains from xlerobot-tabletop.urdf, arm_base_joint through Fixed_Jaw_tip_joint.
# Both mounts have identical orientation. Their constant translations cancel in relative targets.
_MOUNT = Rotation.from_euler("z", 1.5708).as_matrix()
_ORIGIN = np.array([[0, -.0452, .0165], [0, .1025, .0306], [0, .11257, .028],
                    [0, .0052, .1349], [0, -.0601, 0]])
_FIXED = Rotation.from_euler("xyz", [[1.5708, 0, 0], [1.5708, 0, 0], [-1.5708, 0, 0],
                                    [-1.5708, 0, 0], [0, 1.5708, 0]]).as_matrix()
_AXES = np.array([[0, -1, 0], [-1, 0, 0], [1, 0, 0], [1, 0, 0], [0, -1, 0]])
_TIP = np.array([.01, -.097, 0])
_LO = np.array([-2.1, -.1, -.2, -1.8, -3.14159])
_HI = np.array([2.1, 3.45, 3.14159, 1.8, 3.14159])
_ROT_WEIGHT = .08  # metres per radian for the underactuated pose fit


def _fk(q):
    """Batched mount-relative TCP positions, base-aligned rotations, and joint axes."""
    rot = np.broadcast_to(_MOUNT, (len(q), 3, 3))
    pos = np.zeros((len(q), 3))
    origins, axes = [], []
    for i, axis in enumerate(_AXES):
        pos = pos + rot @ _ORIGIN[i]
        rot = rot @ _FIXED[i]
        origins.append(pos)
        axes.append(rot @ axis)
        rot = rot @ Rotation.from_rotvec(q[:, i, None] * axis).as_matrix()
    return pos + rot @ _TIP, rot, np.stack(origins, axis=1), np.stack(axes, axis=1)


def encode(state, commands):
    """Map absolute joint commands to anchor-relative metre / rotation-6D / jaw targets."""
    base_p, base_r, _, _ = _fk(state[:12].reshape(2, 6))
    joints = commands.reshape(-1, 6)
    pos, rot, _, _ = _fk(joints)
    delta = rot.reshape(-1, 2, 3, 3) @ base_r.transpose(0, 2, 1)
    cols = delta[..., :2].swapaxes(-1, -2).reshape(-1, 2, 6)
    xyz = pos.reshape(-1, 2, 3) - base_p
    return np.concatenate((xyz, cols, joints[:, 5].reshape(-1, 2, 1)), axis=-1).reshape(-1, 20).astype(np.float32)


def _unit(v):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(norm < 1e-7):
        raise ValueError("Degenerate XLeRobot 6D rotation")
    return v / norm


def decode(state, actions):
    """Project model poses onto bounded five-joint arms for the existing joint controller."""
    if not np.isfinite(actions).all():
        raise ValueError("Nonfinite Cartesian targets")
    targets = actions[:, :20].reshape(-1, 10)
    base = state[:12].reshape(2, 6)
    base_p, base_r, _, _ = _fk(base)
    x = _unit(targets[:, 3:6])
    y = targets[:, 6:9]
    y = _unit(y - (x * y).sum(axis=-1, keepdims=True) * x)
    delta = np.stack((x, y, np.cross(x, y)), axis=-1)
    goal_r = (delta.reshape(-1, 2, 3, 3) @ base_r).reshape(-1, 3, 3)
    goal_p = (targets[:, :3].reshape(-1, 2, 3) + base_p).reshape(-1, 3)
    q = np.tile(np.clip(base[:, :5], _LO, _HI), (len(actions), 1))
    for _ in range(35):
        p, r, origins, axes = _fk(q)
        angular = Rotation.from_matrix(goal_r @ r.transpose(0, 2, 1)).as_rotvec()
        error = np.concatenate((goal_p - p, _ROT_WEIGHT * angular), axis=1)
        if np.abs(error).max() < 1e-6:
            break
        linear = np.cross(axes, p[:, None, :] - origins)
        jt = np.concatenate((linear, _ROT_WEIGHT * axes), axis=2)
        normal = jt @ jt.transpose(0, 2, 1) + 1e-5 * np.eye(5)
        step = np.linalg.solve(normal, jt @ error[..., None])[..., 0]
        q = np.clip(q + np.clip(step, -.2, .2), _LO, _HI)
    jaw = np.clip(targets[:, 9:10], 0, 1.7)
    return np.concatenate((q, jaw), axis=1).reshape(-1, 12).astype(np.float32)
