"""Engine-agnostic pure-NumPy forward kinematics for 3D Ghost-Arm visualization.

Zero dependency on MuJoCo, Isaac Sim, URDF loaders, or ROS. Provides exact analytic
forward kinematics for registered robots (e.g. ``seeed_b601_rs``) and graceful TCP-only
fallback for arbitrary unknown ``robot_id`` traces.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def quat_wxyz_to_rotmat(quat_wxyz: np.ndarray | tuple[float, float, float, float]) -> np.ndarray:
    """Convert a ``[qw, qx, qy, qz]`` quaternion into a ``(3, 3)`` rotation matrix."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def axis_angle_to_rotmat(axis_xyz: np.ndarray | tuple[float, float, float], angle_rad: float) -> np.ndarray:
    """Rodrigues rotation matrix for rotation by ``angle_rad`` around ``axis_xyz``."""
    axis = np.asarray(axis_xyz, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12 or abs(angle_rad) < 1e-15:
        return np.eye(3, dtype=np.float64)
    ax, ay, az = axis / norm
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    one_c = 1.0 - c
    return np.array(
        [
            [c + ax * ax * one_c, ax * ay * one_c - az * s, ax * az * one_c + ay * s],
            [ay * ax * one_c + az * s, c + ay * ay * one_c, ay * az * one_c - ax * s],
            [az * ax * one_c - ay * s, az * ay * one_c + ax * s, c + az * az * one_c],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    """Convert a ``(3, 3)`` rotation matrix into a unit ``[qw, qx, qy, qz]`` quaternion."""
    m = np.asarray(rot, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = np.array(
            [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s],
            dtype=np.float64,
        )
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = np.array(
            [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s],
            dtype=np.float64,
        )
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = np.array(
            [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s],
            dtype=np.float64,
        )
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = np.array(
            [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s],
            dtype=np.float64,
        )
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q /= norm
    return q if q[0] >= 0.0 else -q


@dataclass(frozen=True)
class KinematicLinkSpec:
    """Single rigid link transform with optional revolute joint axis in local frame."""

    name: str
    parent_pos_xyz: tuple[float, float, float]
    parent_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    joint_axis_xyz: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class KinematicChain:
    """Serial manipulator kinematic chain in Robot Base coordinates."""

    robot_id: str
    links: tuple[KinematicLinkSpec, ...]
    base_pos_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gripper_palm_x_m: float = -0.042
    gripper_tip_x_m: float = 0.008
    gripper_max_half_open_m: float = 0.05
    gripper_min_half_gap_m: float = 0.006

    @property
    def num_dof(self) -> int:
        return sum(1 for link in self.links if link.joint_axis_xyz is not None)

    @property
    def frame_names(self) -> tuple[str, ...]:
        return ("base_link", *(link.name for link in self.links))

    def forward_kinematics(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute 3D positions ``(N, 3)`` and rotations ``(N, 3, 3)`` for all chain frames."""
        q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
        if len(q_arr) < self.num_dof:
            raise ValueError(
                f"KinematicChain '{self.robot_id}' requires at least {self.num_dof} joint "
                f"angles, got {len(q_arr)}."
            )

        n_frames = 1 + len(self.links)
        positions = np.zeros((n_frames, 3), dtype=np.float64)
        rotmats = np.zeros((n_frames, 3, 3), dtype=np.float64)

        cur_pos = np.asarray(self.base_pos_xyz, dtype=np.float64)
        cur_rot = np.eye(3, dtype=np.float64)
        positions[0] = cur_pos
        rotmats[0] = cur_rot

        q_idx = 0
        for i, link in enumerate(self.links, start=1):
            offset = np.asarray(link.parent_pos_xyz, dtype=np.float64)
            fixed_rot = quat_wxyz_to_rotmat(link.parent_quat_wxyz)
            cur_pos = cur_pos + cur_rot @ offset
            cur_rot = cur_rot @ fixed_rot
            if link.joint_axis_xyz is not None:
                cur_rot = cur_rot @ axis_angle_to_rotmat(link.joint_axis_xyz, float(q_arr[q_idx]))
                q_idx += 1
            positions[i] = cur_pos
            rotmats[i] = cur_rot

        return positions, rotmats

    def forward_kinematics_batch(self, q_traj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Batch FK over ``(T, dof)`` joint trajectory -> ``(T, N, 3)``, ``(T, N, 3, 3)``."""
        q_2d = np.asarray(q_traj, dtype=np.float64)
        if q_2d.ndim != 2:
            raise ValueError(f"Expected 2D joint trajectory (T, dof), got shape {q_2d.shape}.")
        n_steps = q_2d.shape[0]
        n_frames = 1 + len(self.links)
        positions = np.zeros((n_steps, n_frames, 3), dtype=np.float64)
        rotmats = np.zeros((n_steps, n_frames, 3, 3), dtype=np.float64)
        for t in range(n_steps):
            positions[t], rotmats[t] = self.forward_kinematics(q_2d[t])
        return positions, rotmats

    def gripper_jaw_polyline(
        self,
        tcp_pos: np.ndarray,
        tcp_rot: np.ndarray,
        gripper_obs: float,
    ) -> np.ndarray:
        """Return a 4-point U-shaped parallel-jaw polyline ``(4, 3)`` in Base coordinates."""
        return gripper_jaw_polyline_from_frame(
            tcp_pos,
            tcp_rot,
            gripper_obs,
            palm_x_m=self.gripper_palm_x_m,
            tip_x_m=self.gripper_tip_x_m,
            max_half_open_m=self.gripper_max_half_open_m,
            min_half_gap_m=self.gripper_min_half_gap_m,
        )


def gripper_jaw_polyline_from_frame(
    tcp_pos: np.ndarray,
    tcp_rot: np.ndarray,
    gripper_obs: float,
    *,
    palm_x_m: float = -0.042,
    tip_x_m: float = 0.008,
    max_half_open_m: float = 0.05,
    min_half_gap_m: float = 0.006,
) -> np.ndarray:
    """Build a 4-vertex parallel-jaw gripper polyline ``[left_tip, left_palm, right_palm, right_tip]``."""
    g = float(np.clip(gripper_obs, 0.0, 1.0)) if np.isfinite(gripper_obs) else 0.5
    half_y = min_half_gap_m + g * max_half_open_m
    local_pts = np.array(
        [
            [tip_x_m, -half_y, 0.0],
            [palm_x_m, -half_y, 0.0],
            [palm_x_m, +half_y, 0.0],
            [tip_x_m, +half_y, 0.0],
        ],
        dtype=np.float64,
    )
    pos = np.asarray(tcp_pos, dtype=np.float64).reshape(3)
    rot = np.asarray(tcp_rot, dtype=np.float64).reshape(3, 3)
    return (rot @ local_pts.T).T + pos


def gripper_jaw_polyline_from_ee_pose(ee_pose_7: np.ndarray, gripper_obs: float) -> np.ndarray:
    """Build a parallel-jaw polyline directly from ``ee_pose = [x, y, z, qw, qx, qy, qz]``."""
    pose = np.asarray(ee_pose_7, dtype=np.float64).reshape(7)
    return gripper_jaw_polyline_from_frame(
        pose[:3],
        quat_wxyz_to_rotmat(pose[3:7]),
        gripper_obs,
    )


# Exact link transforms for Seeed B601-RS (matching rs_arm.xml to sub-0.01 mm without MuJoCo).
SEEED_B601_RS_CHAIN = KinematicChain(
    robot_id="seeed_b601_rs",
    links=(
        KinematicLinkSpec(
            name="link1",
            parent_pos_xyz=(-0.0003428, -0.0009868, 0.075),
            joint_axis_xyz=(0.0, 0.0, -1.0),
        ),
        KinematicLinkSpec(
            name="link2",
            parent_pos_xyz=(0.020343, 0.027237, 0.07),
            parent_quat_wxyz=(0.7071055, -0.7071081, 0.0, 0.0),
            joint_axis_xyz=(0.0, 0.0, 1.0),
        ),
        KinematicLinkSpec(
            name="link3",
            parent_pos_xyz=(-0.236, 0.0, 0.0),
            joint_axis_xyz=(0.0, 0.0, -1.0),
        ),
        KinematicLinkSpec(
            name="link4",
            parent_pos_xyz=(0.228, -0.072746, 0.0045),
            joint_axis_xyz=(0.0, 0.0, -1.0),
        ),
        KinematicLinkSpec(
            name="link5",
            parent_pos_xyz=(0.087, -0.048, -0.03075),
            parent_quat_wxyz=(0.7071055, -0.7071081, 0.0, 0.0),
            joint_axis_xyz=(0.0, 0.0, -1.0),
        ),
        KinematicLinkSpec(
            name="link6",
            parent_pos_xyz=(0.0365, 0.0, 0.048),
            parent_quat_wxyz=(0.7071055, 0.0, 0.7071081, 0.0),
            joint_axis_xyz=(0.0, 0.0, -1.0),
        ),
        KinematicLinkSpec(
            name="tcp",
            parent_pos_xyz=(0.0, 0.0, 0.16621),
            parent_quat_wxyz=(-0.0000026, 0.7071055, 0.0000026, 0.7071081),
            joint_axis_xyz=None,
        ),
    ),
)

ROBOT_KINEMATICS_REGISTRY: dict[str, KinematicChain] = {
    "seeed_b601_rs": SEEED_B601_RS_CHAIN,
    "b601_rs": SEEED_B601_RS_CHAIN,
    "b601rs": SEEED_B601_RS_CHAIN,
}


def get_kinematic_chain(robot_id: str) -> KinematicChain | None:
    """Look up a pure-NumPy kinematic chain by ``robot_id`` (returns ``None`` if unknown)."""
    key = robot_id.strip().lower().replace("-", "_")
    return ROBOT_KINEMATICS_REGISTRY.get(key)
