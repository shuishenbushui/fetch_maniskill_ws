"""Bidirectional ROS 2 <-> ManiSkill Fetch bridge (robot_agent_ws compatible).

Topic names and wire semantics match arm_robot SimRosBridge / robot_agent_ws
``configs/default.yaml``, plus Fetch head pan/tilt.

  PUBLISH (sim -> agent)
    /robot/hardware_status/arm_joint_angles  sensor_msgs/JointState
        position = J1..J6 DEGREES (mapped from Fetch's first 6 arm joints)
    /robot/hardware_status/head              sensor_msgs/JointState
        name = [head_pan, head_tilt], position = DEGREES
    /robot/hardware_status/gripper           robot_drivers_msgs/GripperStatus
        position = opening, 0 = closed .. 1 = open
    /robot/hardware_status/lift              robot_drivers_msgs/LiftStatus
        current_height_mm in [385, 780] (torso travel via offset 380)
    /robot/hardware_status/chassis_status    robot_drivers_msgs/ChassisStatus
    /robot/hardware_status/chassis_connected std_msgs/Bool
    /camera_ee/color/image_raw               sensor_msgs/Image (wrist / fetch_hand)
    /camera/camera/color/image_raw           sensor_msgs/Image (head / fetch_head)

  SUBSCRIBE (agent -> sim)
    /robot/arm_joint_command   Float64MultiArray  data[0:6] = J1..J6 deg
    /robot/head_command        Float64MultiArray  data[0:2] = pan_deg, tilt_deg
    /robot/gripper_command     Float64MultiArray  data[0] = 0..1 (closed..open)
    /robot/lift_command        Int32  (>=100 => hw_mm = data-100)
    /robot/arm_stop_command    Empty  (zero base velocity)
    /cmd_vel                   Twist  linear.x + angular.z

Requires ROS 2 + robot_drivers_msgs sourced. Degrades gracefully if missing.
"""
from __future__ import annotations

import array
import json
import threading
import time

import numpy as np

from fetch_mapping import (
    AGENT_ARM_JOINT_NAMES,
    GRIPPER_JOINT,
    HEAD_CAMERA_KEY,
    HEAD_PAN_JOINT,
    HEAD_PAN_LIMITS,
    HEAD_TILT_JOINT,
    HEAD_TILT_LIMITS,
    TORSO_JOINT,
    WRIST_CAMERA_KEY,
    finger_to_opening,
    hw_mm_to_sim_m,
    read_qpos,
    resolve_joint_index,
    sim_m_to_hw_mm,
    to_np,
)

try:
    import rclpy
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import Bool, Empty, Float64MultiArray, Int32

    _ROS_OK = True
except ImportError:
    _ROS_OK = False

try:
    from robot_drivers_msgs.msg import ChassisStatus, GripperStatus, LiftStatus

    _MSGS_OK = True
except ImportError:
    _MSGS_OK = False

_CMD_VEL_EPS = 1e-4


class SimRosBridge:
    """ROS 2 bridge driven once per sim step by the GUI real-time loop."""

    def __init__(
        self,
        arm_cmd_topic="/robot/arm_joint_command",
        head_cmd_topic="/robot/head_command",
        gripper_cmd_topic="/robot/gripper_command",
        lift_cmd_topic="/robot/lift_command",
        arm_stop_topic="/robot/arm_stop_command",
        cmd_vel_topic="/cmd_vel",
        arm_state_topic="/robot/hardware_status/arm_joint_angles",
        head_state_topic="/robot/hardware_status/head",
        gripper_state_topic="/robot/hardware_status/gripper",
        lift_state_topic="/robot/hardware_status/lift",
        chassis_status_topic="/robot/hardware_status/chassis_status",
        chassis_connected_topic="/robot/hardware_status/chassis_connected",
        head_image_topic="/camera/camera/color/image_raw",
        wrist_image_topic="/camera_ee/color/image_raw",
        gripper_invert=False,
    ):
        self.ok = False
        self.msgs_ok = _MSGS_OK
        self.gripper_invert = gripper_invert

        self._lock = threading.Lock()
        self._arm = None  # 6 rad
        self._arm_t = 0.0
        self._head = None  # [pan_rad, tilt_rad]
        self._head_t = 0.0
        self._grip = None  # 0..1 opening
        self._grip_t = 0.0
        self._lift = None  # torso height metres
        self._lift_t = 0.0
        self._base = None  # [vx, vy, yaw_rate]
        self._base_t = 0.0
        self._base_seen = False
        self._stop = False

        self._node = None
        self._pubs = {}
        self._joint_idx = None

        if not _ROS_OK:
            return
        try:
            if not rclpy.ok():
                rclpy.init()
            self._node = rclpy.create_node("fetch_maniskill_sim_bridge")

            self._pubs["arm"] = self._node.create_publisher(
                JointState, arm_state_topic, 10
            )
            self._pubs["head"] = self._node.create_publisher(
                JointState, head_state_topic, 10
            )
            if _MSGS_OK:
                self._pubs["gripper"] = self._node.create_publisher(
                    GripperStatus, gripper_state_topic, 10
                )
                self._pubs["lift"] = self._node.create_publisher(
                    LiftStatus, lift_state_topic, 10
                )
                self._pubs["chassis"] = self._node.create_publisher(
                    ChassisStatus, chassis_status_topic, 10
                )
            else:
                print(
                    "[sim_ros_bridge] robot_drivers_msgs missing: "
                    "gripper/lift/chassis status will NOT be published"
                )
            self._pubs["chassis_connected"] = self._node.create_publisher(
                Bool, chassis_connected_topic, 10
            )
            # Topic names follow hardware: camera_ee = end-effector (wrist),
            # /camera/camera = head. Args keep semantic head/wrist roles.
            self._pubs["head_img"] = self._node.create_publisher(
                Image, head_image_topic, 10
            )
            self._pubs["wrist_img"] = self._node.create_publisher(
                Image, wrist_image_topic, 10
            )

            self._node.create_subscription(
                Float64MultiArray, arm_cmd_topic, self._on_arm, 10
            )
            self._node.create_subscription(
                Float64MultiArray, head_cmd_topic, self._on_head, 10
            )
            self._node.create_subscription(
                Float64MultiArray, gripper_cmd_topic, self._on_grip, 10
            )
            self._node.create_subscription(Int32, lift_cmd_topic, self._on_lift, 10)
            self._node.create_subscription(Twist, cmd_vel_topic, self._on_cmd_vel, 10)
            self._node.create_subscription(Empty, arm_stop_topic, self._on_stop, 10)

            def _spin(node):
                try:
                    rclpy.spin(node)
                except Exception:
                    pass

            threading.Thread(
                target=_spin, args=(self._node,), daemon=True
            ).start()
            self.ok = True
        except Exception as e:
            print(f"[sim_ros_bridge] disabled: {e}")

    def _on_arm(self, msg):
        if len(msg.data) >= 6:
            arm = np.deg2rad(np.asarray(msg.data[:6], dtype=np.float64))
            with self._lock:
                self._arm = arm
                self._arm_t = time.time()
                self._stop = False

    def _on_head(self, msg):
        """Command: data[0]=pan_deg, data[1]=tilt_deg (same degree wire as arm)."""
        if len(msg.data) >= 2:
            pan = float(np.clip(np.deg2rad(msg.data[0]), *HEAD_PAN_LIMITS))
            tilt = float(np.clip(np.deg2rad(msg.data[1]), *HEAD_TILT_LIMITS))
            with self._lock:
                self._head = [pan, tilt]
                self._head_t = time.time()

    def _on_grip(self, msg):
        if len(msg.data) >= 1:
            g = min(max(float(msg.data[0]), 0.0), 1.0)
            if self.gripper_invert:
                g = 1.0 - g
            with self._lock:
                self._grip = g
                self._grip_t = time.time()

    def _on_lift(self, msg):
        v = int(msg.data)
        if v >= 100:
            h = hw_mm_to_sim_m(float(v - 100))
            with self._lock:
                self._lift = h
                self._lift_t = time.time()

    def _on_cmd_vel(self, msg):
        vx = float(msg.linear.x)
        wz = float(msg.angular.z)
        with self._lock:
            self._base = [vx, 0.0, wz]
            self._base_t = time.time()
            self._base_seen = True
            self._stop = False

    def _on_stop(self, _msg):
        with self._lock:
            self._base = [0.0, 0.0, 0.0]
            self._base_t = time.time()
            self._base_seen = True
            self._stop = True

    def get(self, timeout=1.0):
        now = time.time()
        with self._lock:
            arm = self._arm if (now - self._arm_t) < timeout else None
            grip = self._grip if (now - self._grip_t) < timeout else None
        return arm, grip

    def get_lift(self, timeout=1.0):
        now = time.time()
        with self._lock:
            return self._lift if (now - self._lift_t) < timeout else None

    def get_head(self, timeout=1.0):
        """Return [pan_rad, tilt_rad] if fresh; else None."""
        now = time.time()
        with self._lock:
            if self._head is None or (now - self._head_t) >= timeout:
                return None
            return list(self._head)

    def get_base(self, timeout=0.5):
        now = time.time()
        with self._lock:
            if self._stop:
                return [0.0, 0.0, 0.0]
            if self._base is None or (now - self._base_t) >= timeout:
                return None
            return list(self._base)

    def base_seen(self):
        with self._lock:
            return self._base_seen

    def rate(self):
        with self._lock:
            return (time.time() - self._arm_t) if self._arm is not None else None

    def _resolve_joints(self, robot):
        if self._joint_idx is None:
            self._joint_idx = resolve_joint_index(robot)
        return self._joint_idx

    def _publish(self, key, msg):
        try:
            self._pubs[key].publish(msg)
        except Exception:
            self.ok = False

    def publish_state(self, env, obs):
        if not self.ok or not rclpy.ok():
            self.ok = False
            return
        agent = env.unwrapped.agent
        robot = agent.robot
        idx = self._resolve_joints(robot)
        qpos = read_qpos(robot)

        stamp = self._node.get_clock().now().to_msg()
        now_s = time.time()

        arm_q = [float(qpos[idx[n]]) for n in AGENT_ARM_JOINT_NAMES]
        js = JointState()
        js.header.stamp = stamp
        js.header.frame_id = "arm_base"
        js.name = [f"joint{i}" for i in range(1, 7)]
        js.position = np.rad2deg(np.asarray(arm_q)).tolist()
        self._publish("arm", js)

        # Head pan/tilt status (degrees), always published (std JointState).
        head_q = [
            float(qpos[idx[HEAD_PAN_JOINT]]),
            float(qpos[idx[HEAD_TILT_JOINT]]),
        ]
        hs = JointState()
        hs.header.stamp = stamp
        hs.header.frame_id = "head"
        hs.name = ["head_pan", "head_tilt"]
        hs.position = np.rad2deg(np.asarray(head_q)).tolist()
        self._publish("head", hs)

        if self.msgs_ok:
            u = finger_to_opening(float(qpos[idx[GRIPPER_JOINT]]))
            gs = GripperStatus()
            gs.header.stamp = stamp
            gs.position = u
            self._publish("gripper", gs)

            h_m = float(qpos[idx[TORSO_JOINT]])
            ls = LiftStatus()
            ls.header.stamp = stamp
            ls.current_height_mm = sim_m_to_hw_mm(h_m)
            self._publish("lift", ls)

            with self._lock:
                base = self._base
                base_fresh = base is not None and (now_s - self._base_t) < 0.5
            moving = False
            if base_fresh and base is not None:
                moving = abs(base[0]) > _CMD_VEL_EPS or abs(base[2]) > _CMD_VEL_EPS
            cs = ChassisStatus()
            cs.header.stamp = stamp
            cs.header.frame_id = "chassis"
            cs.json = json.dumps(
                {
                    "timestamp": now_s,
                    "move_status": "running" if moving else "idle",
                }
            )
            self._publish("chassis", cs)

        conn = Bool()
        conn.data = True
        self._publish("chassis_connected", conn)

        sensors = obs.get("sensor_data", {}) if obs else {}
        for key, frame_id, pub_key in (
            (HEAD_CAMERA_KEY, "head_camera_link", "head_img"),
            (WRIST_CAMERA_KEY, "gripper_link", "wrist_img"),
        ):
            cam = sensors.get(key)
            if not cam:
                continue
            img = to_np(cam["rgb"][0])
            if img.ndim != 3:
                continue
            h, w = img.shape[:2]
            msg = Image()
            msg.header.stamp = stamp
            msg.header.frame_id = frame_id
            msg.height = h
            msg.width = w
            msg.encoding = "rgb8"
            msg.is_bigendian = False
            msg.step = w * 3
            msg._data = array.array(
                "B", np.ascontiguousarray(img, dtype=np.uint8).tobytes()
            )
            self._publish(pub_key, msg)

    def close(self):
        if self._node is not None:
            try:
                rclpy.shutdown()
            except Exception:
                pass
            try:
                self._node.destroy_node()
            except Exception:
                pass
            self._node = None
            self.ok = False
