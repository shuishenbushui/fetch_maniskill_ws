"""Map robot_agent_ws / arm_robot wire protocol <-> ManiSkill Fetch internals.

Agent wire protocol (6-DOF Realman + lift mm + gripper 0..1):
  arm J1..J6 in degrees
  lift travel metres via hw_mm = travel_mm + 380, command Int32 = 100 + hw_mm
  gripper 0=closed .. 1=open

Fetch (ManiSkill built-in):
  7 arm joints; we expose the first 6 and hold wrist_roll at the rest keyframe
  torso_lift_joint for "lift"
  dual-finger gripper (mimic); action normalized to [-1, 1]
  cameras: fetch_head / fetch_hand (official: 128x128, fov=2)

Rest / ready pose
-----------------
[ManiSkill Fetch](https://github.com/haosulab/ManiSkill) defines
``Fetch.keyframes["rest"].qpos`` in ``fetch.py``, but that array is awkward
(wrist_flex≈2.077 rad) and does not match SAPIEN active-joint order when applied
raw (ReplicaCAD still calls ``agent.reset(rest.qpos)``).

For a natural starting pose we use the same qpos as ManiSkill's
``TableSceneBuilder`` Fetch init (written for **active_joints** order): torso up,
head facing forward, arm tucked ready. See ``DEFAULT_REST_BY_NAME``.
"""
from __future__ import annotations

import numpy as np

# Agent-facing 6 joints <-> Fetch arm joints (wrist_roll held fixed).
AGENT_ARM_JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "upperarm_roll_joint",
    "elbow_flex_joint",
    "forearm_roll_joint",
    "wrist_flex_joint",
]
WRIST_ROLL_JOINT = "wrist_roll_joint"
TORSO_JOINT = "torso_lift_joint"
HEAD_PAN_JOINT = "head_pan_joint"
HEAD_TILT_JOINT = "head_tilt_joint"
GRIPPER_JOINT = "l_gripper_finger_joint"  # mimic driver

# Fetch torso joint limits (from URDF / ManiSkill).
TORSO_MIN_M = 0.0
TORSO_MAX_M = 0.3862

# Same lift wire scale as sim_ws SimRosBridge / robot_agent_ws sim_bridge.
LIFT_HW_MIN_MM = 385.0
LIFT_HW_MAX_MM = 780.0
LIFT_HW_OFFSET_MM = 380.0
LIFT_SIM_MIN_M = 0.0
LIFT_SIM_MAX_M = TORSO_MAX_M

# Gripper finger joint approx range used for status; controller maps [-1,1]
# onto [-0.01, 0.05].
GRIPPER_CLOSED_M = 0.0
GRIPPER_OPEN_M = 0.05

# Sensor uid in ManiSkill obs["sensor_data"] -> ROS topic role.
# Official Fetch CameraConfig: width=128, height=128, fov=2.
HEAD_CAMERA_KEY = "fetch_head"
WRIST_CAMERA_KEY = "fetch_hand"
OFFICIAL_CAM_W = 128
OFFICIAL_CAM_H = 128

# Flat pd_joint_pos action layout (CombinedController order).
ARM_DIM = 7
GRIP_DIM = 1
BODY_DIM = 3  # head_pan, head_tilt, torso (delta, normalized)
BASE_DIM = 2  # forward vel, yaw rate (normalized)
ACTION_DIM = ARM_DIM + GRIP_DIM + BODY_DIM + BASE_DIM  # 13

SL_ARM = slice(0, ARM_DIM)
SL_GRIP = slice(ARM_DIM, ARM_DIM + GRIP_DIM)
SL_BODY = slice(ARM_DIM + GRIP_DIM, ARM_DIM + GRIP_DIM + BODY_DIM)
SL_BASE = slice(ARM_DIM + GRIP_DIM + BODY_DIM, ACTION_DIM)

# Body / base controller normalized action maps to these physical ranges.
BODY_DELTA_MAX = 0.1          # rad or m per control step
BASE_VX_MAX = 1.0             # m/s
BASE_YAW_MAX = 3.14           # rad/s

# Fetch.keyframes["rest"].qpos from fetch.py (semantic intent; wrist very bent).
# Kept for reference only — not used as GUI default.
KEYFRAME_REST_QPOS = np.array(
    [0, 0, 0, 0.386, 0, -0.370, 0.562, -1.032, 0.695, 0.955, -0.1, 2.077, 0, 0.015, 0.015],
    dtype=np.float64,
)

# Default ready pose = ManiSkill TableSceneBuilder Fetch init (active_joints order).
# Looks like a normal tucked-ready arm; head looking forward.
DEFAULT_REST_BY_NAME = {
    "root_x_axis_joint": 0.0,
    "root_y_axis_joint": 0.0,
    "root_z_rotation_joint": 0.0,
    "torso_lift_joint": 0.386,
    "head_pan_joint": 0.0,
    "head_tilt_joint": 0.0,
    "shoulder_pan_joint": 0.0,
    "shoulder_lift_joint": -np.pi / 4,
    "upperarm_roll_joint": 0.0,
    "elbow_flex_joint": np.pi / 4,
    "forearm_roll_joint": 0.0,
    "wrist_flex_joint": np.pi / 3,
    "wrist_roll_joint": 0.0,
    "l_gripper_finger_joint": 0.015,
    "r_gripper_finger_joint": 0.015,
}

# ReplicaCADSceneBuilder.robot_initial_pose / initialize() spawn.
REPLICA_CAD_SPAWN_P = np.array([-1.0, 0.0, 0.02], dtype=np.float64)

# Head joint limits (Fetch URDF typical).
HEAD_PAN_LIMITS = (-1.57, 1.57)
HEAD_TILT_LIMITS = (-0.76, 1.45)

REST_ARM7 = np.array(
    [
        DEFAULT_REST_BY_NAME["shoulder_pan_joint"],
        DEFAULT_REST_BY_NAME["shoulder_lift_joint"],
        DEFAULT_REST_BY_NAME["upperarm_roll_joint"],
        DEFAULT_REST_BY_NAME["elbow_flex_joint"],
        DEFAULT_REST_BY_NAME["forearm_roll_joint"],
        DEFAULT_REST_BY_NAME["wrist_flex_joint"],
        DEFAULT_REST_BY_NAME["wrist_roll_joint"],
    ],
    dtype=np.float64,
)
REST_TORSO_M = DEFAULT_REST_BY_NAME["torso_lift_joint"]
REST_HEAD_PAN = DEFAULT_REST_BY_NAME["head_pan_joint"]
REST_HEAD_TILT = DEFAULT_REST_BY_NAME["head_tilt_joint"]
REST_GRIP_OPENING = (
    DEFAULT_REST_BY_NAME["l_gripper_finger_joint"] - GRIPPER_CLOSED_M
) / (GRIPPER_OPEN_M - GRIPPER_CLOSED_M)


def to_np(x):
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def sim_m_to_hw_mm(h_m: float) -> float:
    return min(max(h_m * 1000.0 + LIFT_HW_OFFSET_MM, LIFT_HW_MIN_MM), LIFT_HW_MAX_MM)


def hw_mm_to_sim_m(hw_mm: float) -> float:
    hw = min(max(float(hw_mm), LIFT_HW_MIN_MM), LIFT_HW_MAX_MM)
    return min(max((hw - LIFT_HW_OFFSET_MM) / 1000.0, LIFT_SIM_MIN_M), LIFT_SIM_MAX_M)


def clamp_torso(h_m: float) -> float:
    return float(min(max(h_m, TORSO_MIN_M), TORSO_MAX_M))


def opening_to_grip_action(opening: float) -> float:
    """Map 0=closed..1=open to normalized gripper action [-1, 1]."""
    u = float(min(max(opening, 0.0), 1.0))
    return 2.0 * u - 1.0


def finger_to_opening(finger_m: float) -> float:
    span = GRIPPER_OPEN_M - GRIPPER_CLOSED_M
    if span <= 1e-9:
        return 0.0
    return float(min(max((finger_m - GRIPPER_CLOSED_M) / span, 0.0), 1.0))


def resolve_joint_index(robot) -> dict:
    try:
        joints = robot.active_joints
    except AttributeError:
        joints = robot.get_active_joints()
    return {j.name: i for i, j in enumerate(joints)}


def read_qpos(robot) -> np.ndarray:
    return to_np(robot.get_qpos()[0]).ravel()


def rest_qpos_for_robot(robot) -> np.ndarray:
    """Build ready/rest qpos in SAPIEN active-joint order (TableSceneBuilder)."""
    idx = resolve_joint_index(robot)
    q = np.zeros(len(idx), dtype=np.float64)
    for name, i in idx.items():
        if name in DEFAULT_REST_BY_NAME:
            q[i] = DEFAULT_REST_BY_NAME[name]
    return q


def arm6_from_qpos(qpos: np.ndarray, idx: dict) -> np.ndarray:
    return np.array([float(qpos[idx[n]]) for n in AGENT_ARM_JOINT_NAMES], dtype=np.float64)


def arm7_from_arm6(arm6_rad, wrist_roll: float | None = None) -> np.ndarray:
    a = np.zeros(7, dtype=np.float64)
    a[:6] = np.asarray(arm6_rad, dtype=np.float64).ravel()[:6]
    a[6] = REST_ARM7[6] if wrist_roll is None else float(wrist_roll)
    return a


def rest_arm6() -> np.ndarray:
    return REST_ARM7[:6].copy()


def body_delta_action(target_pan, target_tilt, target_torso, qpos, idx) -> np.ndarray:
    """Normalized [-1,1] body action driving toward absolute targets."""
    cur_pan = float(qpos[idx[HEAD_PAN_JOINT]])
    cur_tilt = float(qpos[idx[HEAD_TILT_JOINT]])
    cur_torso = float(qpos[idx[TORSO_JOINT]])
    d_pan = np.clip(target_pan - cur_pan, -BODY_DELTA_MAX, BODY_DELTA_MAX)
    d_tilt = np.clip(target_tilt - cur_tilt, -BODY_DELTA_MAX, BODY_DELTA_MAX)
    d_torso = np.clip(
        clamp_torso(target_torso) - cur_torso, -BODY_DELTA_MAX, BODY_DELTA_MAX
    )
    return np.array(
        [d_pan / BODY_DELTA_MAX, d_tilt / BODY_DELTA_MAX, d_torso / BODY_DELTA_MAX],
        dtype=np.float32,
    )


def base_action(vx: float, yaw_rate: float) -> np.ndarray:
    """Normalized base action from physical cmd_vel (vy ignored by Fetch)."""
    return np.array(
        [
            float(np.clip(vx / BASE_VX_MAX, -1.0, 1.0)),
            float(np.clip(yaw_rate / BASE_YAW_MAX, -1.0, 1.0)),
        ],
        dtype=np.float32,
    )


def build_action(
    arm6_rad,
    grip_opening: float,
    torso_m: float,
    base_vx: float,
    base_yaw: float,
    qpos: np.ndarray,
    idx: dict,
    head_pan: float = REST_HEAD_PAN,
    head_tilt: float = REST_HEAD_TILT,
    wrist_roll: float | None = None,
) -> np.ndarray:
    """Build 13-D pd_joint_pos action for Fetch."""
    a = np.zeros(ACTION_DIM, dtype=np.float32)
    a[SL_ARM] = arm7_from_arm6(arm6_rad, wrist_roll=wrist_roll).astype(np.float32)
    a[SL_GRIP] = opening_to_grip_action(grip_opening)
    a[SL_BODY] = body_delta_action(head_pan, head_tilt, torso_m, qpos, idx)
    a[SL_BASE] = base_action(base_vx, base_yaw)
    return a


def apply_rest_keyframe(env_unwrapped, spawn_pose=None):
    """Teleport Fetch to ready pose (+ spawn) and reset controllers."""
    import sapien

    agent = env_unwrapped.agent
    q = rest_qpos_for_robot(agent.robot)
    agent.robot.set_qpos(q)
    agent.robot.set_qvel(np.zeros_like(q))
    if spawn_pose is not None:
        agent.robot.set_pose(spawn_pose)
    else:
        agent.robot.set_pose(sapien.Pose(REPLICA_CAD_SPAWN_P))
    agent.controller.reset()
