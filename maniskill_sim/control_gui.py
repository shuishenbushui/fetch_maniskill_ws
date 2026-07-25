"""Single-window control panel for ManiSkill Fetch in ReplicaCAD (apartment).

Mirrors the arm_robot Gazebo/ManiSkill GUI, but drives the built-in Fetch.
ROS topic names match robot_agent_ws so the Agent can connect unchanged.

Controls:
  * BASE     : cmd_vel style forward / yaw
  * LIFT     : torso_lift_joint 0..~0.386 m (wire-compatible with lift mm)
  * ARM      : 6 sliders (Fetch first 6 arm joints; wrist_roll held at rest)
  * GRIPPER  : 0=closed .. 1=open
  * RESET    : GUI + HTTP ``/reset`` (env) and ``/reset_robot`` (pose only)

HTTP (default port 8766)::

  curl -X POST http://127.0.0.1:8766/reset
  curl -X POST http://127.0.0.1:8766/reset_robot

  conda activate fetch_maniskill
  python control_gui.py
"""
from __future__ import annotations

import json
import math
import os
import signal
import threading
import time
import tkinter as tk
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

if not os.path.exists("/dev/nvidia0") and "VK_ICD_FILENAMES" not in os.environ:
    _lvp = "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
    if os.path.exists(_lvp):
        os.environ["VK_ICD_FILENAMES"] = _lvp

import gymnasium as gym
import mani_skill.envs  # noqa: F401
import numpy as np
import sapien
from PIL import Image, ImageTk

import fetch_gui_env  # noqa: F401  registers ReplicaCADFetchGUI-v0
from fetch_mapping import (
    AGENT_ARM_JOINT_NAMES,
    HEAD_CAMERA_KEY,
    HEAD_PAN_LIMITS,
    HEAD_TILT_LIMITS,
    OFFICIAL_CAM_H,
    OFFICIAL_CAM_W,
    REPLICA_CAD_SPAWN_P,
    REST_GRIP_OPENING,
    REST_HEAD_PAN,
    REST_HEAD_TILT,
    REST_TORSO_M,
    TORSO_MAX_M,
    WRIST_CAMERA_KEY,
    apply_rest_keyframe,
    build_action,
    clamp_torso,
    read_qpos,
    resolve_joint_index,
    rest_arm6,
    to_np,
)
from sim_ros_bridge import SimRosBridge

# Approximate joint limits for GUI sliders (rad).
ARM_LIMITS = {
    "shoulder_pan_joint": (-1.61, 1.61),
    "shoulder_lift_joint": (-1.22, 1.52),
    "upperarm_roll_joint": (-3.14, 3.14),
    "elbow_flex_joint": (-2.25, 2.25),
    "forearm_roll_joint": (-3.14, 3.14),
    "wrist_flex_joint": (-2.16, 2.16),
}
ARM_LABELS = ["J1", "J2", "J3", "J4", "J5", "J6"]
LIFT_MAX = TORSO_MAX_M
DEFAULT_HTTP_PORT = 8766
DEFAULT_ENV = "ReplicaCADFetchGUI-v0"


class ControlGUI:
    # Onboard cams: ManiSkill Fetch official 128x128; display 2x, keep square.
    CAM_W = OFFICIAL_CAM_W * 2
    CAM_H = OFFICIAL_CAM_H * 2
    OVERVIEW_W = 512

    def __init__(
        self,
        env_id=DEFAULT_ENV,
        build_config=0,
        scale=1.0,
        shader="rt-fast",
        teleop=False,
        gripper_invert=False,
        http_port=DEFAULT_HTTP_PORT,
    ):
        self.OVERVIEW_W = int(self.OVERVIEW_W * scale)
        self.CAM_W = int(self.CAM_W * scale)
        self.CAM_H = int(self.CAM_H * scale)
        self.env_id = env_id
        self._reset_seed = 0
        self.http_port = int(http_port) if http_port else 0
        self._http_server = None
        self._spawn_pose = None
        self._joint_idx = None

        make_kw = dict(
            num_envs=1,
            obs_mode="rgb",
            control_mode="pd_joint_pos",
            render_mode="rgb_array",
            sim_backend="physx_cpu",
            robot_uids="fetch",
            scene_builder_cls="ReplicaCAD",
            build_config_idxs=[build_config],
            # Do not override sensor width/height/fov — keep Fetch official 128/fov=2.
            human_render_camera_configs=dict(shader_pack=shader),
        )
        self.env = gym.make(env_id, **make_kw)
        self.obs, _ = self.env.reset(seed=0)
        # ReplicaCAD initialize() applies raw keyframe (active-joint mismatch);
        # re-apply official rest by joint name + apartment spawn.
        self._spawn_pose = sapien.Pose(REPLICA_CAD_SPAWN_P)
        apply_rest_keyframe(self.env.unwrapped, spawn_pose=self._spawn_pose)
        self.nact = self.env.action_space.shape[0]
        self.dt = 1.0 / float(getattr(self.env.unwrapped, "control_freq", 15))
        self._joint_idx = resolve_joint_index(self.env.unwrapped.agent.robot)

        u = self.env.unwrapped
        self._overview_cam = (
            u.scene.human_render_cameras["render_camera"].camera._render_cameras[0]
        )
        self._base_link = next(
            l for l in u.agent.robot.get_links() if l.name == "base_link"
        )

        self.bridge = SimRosBridge(gripper_invert=gripper_invert)
        self._teleop_init = bool(teleop) and self.bridge.ok
        self.base = [0.0, 0.0, 0.0]  # vx, vy, yaw (vy unused)

        self.root = tk.Tk()
        self.root.title(f"Fetch — {env_id} (ReplicaCAD)")
        self.running = True
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        signal.signal(signal.SIGTERM, lambda *_: self._close())
        signal.signal(signal.SIGINT, lambda *_: self._close())
        self._build_ui()
        self._sync_ui_from_rest()
        self._start_http_server()
        self.root.after(50, self._loop)

    def _sync_ui_from_rest(self):
        arm6 = rest_arm6()
        for i, name in enumerate(AGENT_ARM_JOINT_NAMES):
            lo, hi = ARM_LIMITS[name]
            self.arm_vars[name].set(float(np.clip(arm6[i], lo, hi)))
        self.lift_var.set(clamp_torso(REST_TORSO_M))
        self.grip_var.set(REST_GRIP_OPENING)
        self.head_pan_var.set(REST_HEAD_PAN)
        self.head_tilt_var.set(REST_HEAD_TILT)
        self.base = [0.0, 0.0, 0.0]

    def _build_ui(self):
        main = tk.Frame(self.root)
        main.pack(fill="both", expand=True)

        views = tk.Frame(main)
        views.pack(side="left", padx=6, pady=6, anchor="n")
        self.view_labels = {}

        cams = tk.Frame(views)
        cams.pack(fill="x")
        for col, (key, title) in enumerate(
            [
                (
                    HEAD_CAMERA_KEY,
                    f"头部 fetch_head ({OFFICIAL_CAM_W}x{OFFICIAL_CAM_H})",
                ),
                (
                    WRIST_CAMERA_KEY,
                    f"手腕 fetch_hand ({OFFICIAL_CAM_W}x{OFFICIAL_CAM_H})",
                ),
            ]
        ):
            cell = tk.Frame(cams)
            cell.grid(row=0, column=col, padx=2, sticky="n")
            tk.Label(cell, text=title, font=("", 11, "bold")).pack(anchor="w")
            lbl = tk.Label(cell)
            lbl.pack(padx=2, pady=2)
            self.view_labels[key] = lbl

        tk.Label(
            views,
            text="概览 Overview（以机器人为中心，受 VIEW 滑条控制）",
            font=("", 11, "bold"),
        ).pack(anchor="w")
        lbl = tk.Label(views)
        lbl.pack(padx=2, pady=2)
        self.view_labels["overview"] = lbl

        right = tk.Frame(main)
        right.pack(side="left", fill="y", padx=6, pady=6)
        self._build_controls(right)

    def _build_controls(self, right):
        col1 = tk.Frame(right)
        col1.pack(side="left", fill="y", anchor="n", padx=2)
        col2 = tk.Frame(right)
        col2.pack(side="left", fill="y", anchor="n", padx=2)

        base = tk.LabelFrame(col1, text="底盘 BASE (/cmd_vel)", font=("", 11, "bold"))
        base.pack(fill="x", pady=2)
        self.lin_var = tk.DoubleVar(value=0.4)
        self.ang_var = tk.DoubleVar(value=0.8)
        tk.Scale(
            base,
            from_=0,
            to=1.0,
            resolution=0.05,
            orient="horizontal",
            label="线速度 m/s",
            variable=self.lin_var,
            length=340,
        ).grid(row=0, column=0, columnspan=3)
        tk.Scale(
            base,
            from_=0,
            to=1.5,
            resolution=0.05,
            orient="horizontal",
            label="角速度 rad/s",
            variable=self.ang_var,
            length=340,
        ).grid(row=1, column=0, columnspan=3)
        g = tk.Frame(base)
        g.grid(row=2, column=0, columnspan=3, pady=2)

        def mk(txt, r, c, lx=0.0, az=0.0):
            tk.Button(
                g,
                text=txt,
                width=8,
                height=2,
                command=lambda: self._set_base(lx, az),
            ).grid(row=r, column=c, padx=2, pady=2)

        mk("↑前", 0, 1, lx=1)
        mk("↺左转", 1, 0, az=1)
        tk.Button(
            g,
            text="■停",
            width=8,
            height=2,
            bg="#e88",
            command=lambda: self._set_base(0, 0),
        ).grid(row=1, column=1, padx=2, pady=2)
        mk("↻右转", 1, 2, az=-1)
        mk("↓后", 2, 1, lx=-1)

        lift = tk.LabelFrame(
            col1, text=f"升降 LIFT / torso (0..{LIFT_MAX:.2f} m)", font=("", 11, "bold")
        )
        lift.pack(fill="x", pady=2)
        self.lift_var = tk.DoubleVar(value=REST_TORSO_M)
        tk.Scale(
            lift,
            from_=0,
            to=LIFT_MAX,
            resolution=0.01,
            orient="horizontal",
            label="躯干高度 m",
            variable=self.lift_var,
            length=340,
        ).pack(fill="x")

        head = tk.LabelFrame(
            col1, text="头部云台 HEAD (pan / tilt, rad)", font=("", 11, "bold")
        )
        head.pack(fill="x", pady=2)
        self.head_pan_var = tk.DoubleVar(value=REST_HEAD_PAN)
        self.head_tilt_var = tk.DoubleVar(value=REST_HEAD_TILT)
        tk.Scale(
            head,
            from_=HEAD_PAN_LIMITS[0],
            to=HEAD_PAN_LIMITS[1],
            resolution=0.01,
            orient="horizontal",
            label="head_pan 左右",
            variable=self.head_pan_var,
            length=340,
        ).pack(fill="x")
        tk.Scale(
            head,
            from_=HEAD_TILT_LIMITS[0],
            to=HEAD_TILT_LIMITS[1],
            resolution=0.01,
            orient="horizontal",
            label="head_tilt 俯仰",
            variable=self.head_tilt_var,
            length=340,
        ).pack(fill="x")
        tk.Button(
            head,
            text="头部复位 Forward",
            command=lambda: (
                self.head_pan_var.set(REST_HEAD_PAN),
                self.head_tilt_var.set(REST_HEAD_TILT),
            ),
        ).pack(pady=2)

        arm = tk.LabelFrame(
            col2, text="机械臂 ARM J1..J6 (Fetch, rad)", font=("", 11, "bold")
        )
        arm.pack(fill="x", pady=2)
        self.arm_vars = {}
        for i, name in enumerate(AGENT_ARM_JOINT_NAMES):
            lo, hi = ARM_LIMITS[name]
            v = tk.DoubleVar(value=0.0)
            self.arm_vars[name] = v
            tk.Scale(
                arm,
                from_=lo,
                to=hi,
                resolution=0.01,
                orient="horizontal",
                label=f"{ARM_LABELS[i]} ({name})",
                variable=v,
                length=340,
            ).pack(fill="x")
        tk.Button(arm, text="机械臂复位 Home", command=self._arm_home).pack(pady=2)

        view = tk.LabelFrame(
            col2, text="概览视角 VIEW (机器人为中心)", font=("", 11, "bold")
        )
        view.pack(fill="x", pady=2)
        self.azim_var = tk.DoubleVar(value=-35.0)
        self.elev_var = tk.DoubleVar(value=30.0)
        self.dist_var = tk.DoubleVar(value=3.0)
        tk.Scale(
            view,
            from_=-180,
            to=180,
            resolution=1,
            orient="horizontal",
            label="方位角 azimuth (°)",
            variable=self.azim_var,
            length=340,
        ).pack(fill="x")
        tk.Scale(
            view,
            from_=5,
            to=85,
            resolution=1,
            orient="horizontal",
            label="俯仰角 elevation (°)",
            variable=self.elev_var,
            length=340,
        ).pack(fill="x")
        tk.Scale(
            view,
            from_=0.8,
            to=8.0,
            resolution=0.1,
            orient="horizontal",
            label="距离 distance (m)",
            variable=self.dist_var,
            length=340,
        ).pack(fill="x")

        tel = tk.LabelFrame(
            col1, text="ROS TELEOP (/robot/*_command)", font=("", 11, "bold")
        )
        tel.pack(fill="x", pady=2)
        self.teleop_on = tk.BooleanVar(value=self._teleop_init)
        cb = tk.Checkbutton(
            tel,
            text="跟随 ROS 指令 (臂/爪/升降/底盘)",
            variable=self.teleop_on,
        )
        cb.pack(anchor="w", padx=4, pady=2)
        if not self.bridge.ok:
            cb.config(state="disabled")
        self.teleop_status = tk.Label(
            tel,
            fg="#555",
            text=(
                "ROS 未连接 (启动前先 source /opt/ros/humble/setup.bash)"
                if not self.bridge.ok
                else "等待 /robot/arm_joint_command ..."
            ),
        )
        self.teleop_status.pack(anchor="w", padx=4)

        grip = tk.LabelFrame(
            col1, text="夹爪 GRIPPER (0=合 .. 1=开)", font=("", 11, "bold")
        )
        grip.pack(fill="x", pady=2)
        self.grip_var = tk.DoubleVar(value=REST_GRIP_OPENING)
        tk.Scale(
            grip,
            from_=0.0,
            to=1.0,
            resolution=0.02,
            orient="horizontal",
            label="开度 opening",
            variable=self.grip_var,
            length=340,
        ).pack(fill="x")
        gb = tk.Frame(grip)
        gb.pack(pady=2)
        tk.Button(
            gb, text="闭合 Close", width=11, command=lambda: self.grip_var.set(0.0)
        ).pack(side="left", padx=3)
        tk.Button(
            gb, text="张开 Open", width=11, command=lambda: self.grip_var.set(1.0)
        ).pack(side="left", padx=3)

        rst = tk.LabelFrame(col1, text="实验重置 RESET (HTTP)", font=("", 11, "bold"))
        rst.pack(fill="x", pady=2)
        tk.Button(
            rst,
            text="重置环境 + 机器人",
            width=24,
            height=2,
            bg="#8cf",
            command=self._reset_episode,
        ).pack(padx=4, pady=2)
        tk.Button(
            rst,
            text="仅重置机器人位姿",
            width=24,
            height=2,
            bg="#cf8",
            command=self._reset_robot,
        ).pack(padx=4, pady=2)
        if self.http_port:
            http_hint = (
                f"curl -X POST http://127.0.0.1:{self.http_port}/reset\n"
                f"curl -X POST http://127.0.0.1:{self.http_port}/reset_robot"
            )
        else:
            http_hint = "HTTP 已关闭 (--http-port 0)"
        self.reset_status = tk.Label(
            rst, fg="#555", text=http_hint, wraplength=320, justify="left"
        )
        self.reset_status.pack(anchor="w", padx=4)

    def _set_base(self, lx, az):
        self.base = [
            lx * self.lin_var.get(),
            0.0,
            az * self.ang_var.get(),
        ]

    def _arm_home(self):
        arm6 = rest_arm6()
        for i, name in enumerate(AGENT_ARM_JOINT_NAMES):
            lo, hi = ARM_LIMITS[name]
            self.arm_vars[name].set(float(np.clip(arm6[i], lo, hi)))

    def _reset_episode(self, seed=None):
        if seed is None:
            self._reset_seed += 1
            seed = self._reset_seed
        else:
            self._reset_seed = int(seed)
            seed = self._reset_seed
        self.obs, _info = self.env.reset(seed=seed)
        self._spawn_pose = sapien.Pose(REPLICA_CAD_SPAWN_P)
        apply_rest_keyframe(self.env.unwrapped, spawn_pose=self._spawn_pose)
        self._sync_ui_from_rest()
        self.reset_status.config(text=f"env reset #{seed} ok")
        return {"ok": True, "env": self.env_id, "seed": seed, "kind": "env"}

    def _reset_robot(self):
        """Reset Fetch to rest pose at spawn without env.reset()."""
        if self._spawn_pose is None:
            self._spawn_pose = sapien.Pose(REPLICA_CAD_SPAWN_P)
        apply_rest_keyframe(self.env.unwrapped, spawn_pose=self._spawn_pose)
        self._sync_ui_from_rest()
        try:
            self.obs = self.env.unwrapped.get_obs()
        except Exception:
            pass
        self.reset_status.config(text="robot pose reset ok")
        return {"ok": True, "env": self.env_id, "kind": "robot"}

    def _call_on_main(self, fn, timeout=60.0):
        box = {}
        done = threading.Event()

        def _do():
            try:
                box["result"] = fn()
            except Exception as e:
                box["result"] = {"ok": False, "error": str(e)}
            finally:
                done.set()

        try:
            self.root.after(0, _do)
        except Exception as e:
            return {"ok": False, "error": f"schedule failed: {e}"}
        if not done.wait(timeout=timeout):
            return {"ok": False, "error": "timed out"}
        return box.get("result", {"ok": False, "error": "no result"})

    def _reset_from_http(self, seed=None):
        return self._call_on_main(lambda: self._reset_episode(seed=seed))

    def _reset_robot_from_http(self):
        return self._call_on_main(self._reset_robot)

    def _start_http_server(self):
        if not self.http_port:
            return
        gui = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _send_json(self, code, payload):
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _parse_seed(self):
                seed = None
                qs = parse_qs(urlparse(self.path).query)
                if "seed" in qs:
                    try:
                        seed = int(qs["seed"][0])
                    except ValueError:
                        return None, "bad seed"
                length = int(self.headers.get("Content-Length", 0) or 0)
                if length > 0:
                    try:
                        data = json.loads(
                            self.rfile.read(length).decode("utf-8") or "{}"
                        )
                        if isinstance(data, dict) and "seed" in data:
                            seed = int(data["seed"])
                    except Exception:
                        return None, "bad JSON body"
                return seed, None

            def _handle_reset(self):
                seed, err = self._parse_seed()
                if err:
                    return self._send_json(400, {"ok": False, "error": err})
                result = gui._reset_from_http(seed=seed)
                self._send_json(200 if result.get("ok") else 500, result)

            def _handle_reset_robot(self):
                # consume body if any
                length = int(self.headers.get("Content-Length", 0) or 0)
                if length > 0:
                    self.rfile.read(length)
                result = gui._reset_robot_from_http()
                self._send_json(200 if result.get("ok") else 500, result)

            def _handle_status(self):
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "running": gui.running,
                        "env": gui.env_id,
                        "robot": "fetch",
                        "http_port": gui.http_port,
                        "endpoints": [
                            "/reset",
                            "/reset_robot",
                            "/status",
                        ],
                    },
                )

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path in ("/reset", "/sim/reset"):
                    return self._handle_reset()
                if path in ("/reset_robot", "/sim/reset_robot"):
                    return self._handle_reset_robot()
                if path in ("/", "/status", "/health"):
                    return self._handle_status()
                self._send_json(
                    404,
                    {
                        "ok": False,
                        "error": "not found",
                        "endpoints": ["/reset", "/reset_robot", "/status"],
                    },
                )

            def do_POST(self):
                path = self.path.split("?", 1)[0]
                if path in ("/reset", "/sim/reset"):
                    return self._handle_reset()
                if path in ("/reset_robot", "/sim/reset_robot"):
                    return self._handle_reset_robot()
                self._send_json(
                    404,
                    {
                        "ok": False,
                        "error": "not found",
                        "endpoints": ["POST /reset", "POST /reset_robot"],
                    },
                )

        try:
            self._http_server = ThreadingHTTPServer(
                ("0.0.0.0", self.http_port), Handler
            )
        except OSError as e:
            self.reset_status.config(text=f"HTTP 启动失败: {e}")
            self._http_server = None
            return
        t = threading.Thread(
            target=self._http_server.serve_forever,
            daemon=True,
            name="fetch-sim-reset-http",
        )
        t.start()
        print(f"[HTTP] http://127.0.0.1:{self.http_port}/reset")
        print(f"[HTTP] http://127.0.0.1:{self.http_port}/reset_robot")

    def _apply_teleop(self):
        if not (self.teleop_on.get() and self.bridge.ok):
            return
        arm, grip = self.bridge.get()
        if arm is not None:
            for i, name in enumerate(AGENT_ARM_JOINT_NAMES):
                lo, hi = ARM_LIMITS[name]
                self.arm_vars[name].set(float(np.clip(arm[i], lo, hi)))
        if grip is not None:
            self.grip_var.set(round(grip, 3))
        h = self.bridge.get_lift()
        if h is not None:
            self.lift_var.set(clamp_torso(h))
        head = self.bridge.get_head()
        if head is not None:
            self.head_pan_var.set(
                float(np.clip(head[0], HEAD_PAN_LIMITS[0], HEAD_PAN_LIMITS[1]))
            )
            self.head_tilt_var.set(
                float(np.clip(head[1], HEAD_TILT_LIMITS[0], HEAD_TILT_LIMITS[1]))
            )
        base = self.bridge.get_base(timeout=0.5)
        if base is not None:
            self.base = base
        elif self.bridge.base_seen():
            self.base = [0.0, 0.0, 0.0]
        age = self.bridge.rate()
        self.teleop_status.config(
            text=(
                "跟随中 (指令 %.1fs 前)" % age
                if age is not None and age < 1.0
                else "等待 /robot/arm_joint_command ..."
            )
        )

    def _action(self):
        qpos = read_qpos(self.env.unwrapped.agent.robot)
        arm6 = [self.arm_vars[n].get() for n in AGENT_ARM_JOINT_NAMES]
        return build_action(
            arm6_rad=arm6,
            grip_opening=self.grip_var.get(),
            torso_m=self.lift_var.get(),
            base_vx=self.base[0],
            base_yaw=self.base[2],
            qpos=qpos,
            idx=self._joint_idx,
            head_pan=self.head_pan_var.get(),
            head_tilt=self.head_tilt_var.get(),
        )

    def _show(self, key, img, w, h=None):
        if not self.running:
            return
        try:
            pil = Image.fromarray(img)
            if h is None:
                if pil.width != w:
                    pil = pil.resize((w, int(pil.height * w / pil.width)))
            elif pil.size != (w, h):
                pil = pil.resize((w, h))
            photo = ImageTk.PhotoImage(pil)
            self.view_labels[key].configure(image=photo)
            self.view_labels[key].image = photo
        except Exception:
            pass

    def _update_overview_camera(self):
        """Re-aim the single free render_camera around the robot base."""
        from mani_skill.utils import sapien_utils

        base = to_np(self._base_link.pose.p[0]).astype(float)
        target = [float(base[0]), float(base[1]), float(base[2]) + 0.6]
        az = math.radians(self.azim_var.get())
        el = math.radians(self.elev_var.get())
        d = self.dist_var.get()
        eye = [
            target[0] + d * math.cos(el) * math.cos(az),
            target[1] + d * math.cos(el) * math.sin(az),
            target[2] + d * math.sin(el),
        ]
        self._overview_cam.set_local_pose(sapien_utils.look_at(eye, target).sp)

    def _render_overview(self) -> np.ndarray:
        # Only the free orbit camera (ReplicaCADFetchGUI-v0 has no tiled room cam).
        img = self.env.unwrapped.render_rgb_array(camera_name="render_camera")
        if img is None:
            img = self.env.render()
        return to_np(img[0]).astype(np.uint8)

    def _loop(self):
        if not self.running:
            return
        t0 = time.perf_counter()
        self._apply_teleop()
        self.obs, *_ = self.env.step(self._action())
        self.bridge.publish_state(self.env, self.obs)
        self._update_overview_camera()
        cams = self.obs["sensor_data"]
        self._show("overview", self._render_overview(), self.OVERVIEW_W)
        for key in (HEAD_CAMERA_KEY, WRIST_CAMERA_KEY):
            img = to_np(cams[key]["rgb"][0]).astype(np.uint8)
            self._show(key, img, self.CAM_W, self.CAM_H)
        delay_ms = max(1, int((self.dt - (time.perf_counter() - t0)) * 1000))
        self.root.after(delay_ms, self._loop)

    def _close(self):
        self.running = False
        if self._http_server is not None:
            try:
                self._http_server.shutdown()
            except Exception:
                pass
            self._http_server = None
        self.bridge.close()
        try:
            self.env.close()
        finally:
            try:
                self.root.destroy()
            except Exception:
                pass

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Fetch ManiSkill control GUI")
    ap.add_argument(
        "--env",
        default=DEFAULT_ENV,
        help="gym env id (default ReplicaCADFetchGUI-v0: single orbit overview)",
    )
    ap.add_argument(
        "--build-config",
        type=int,
        default=0,
        help="ReplicaCAD apartment layout index",
    )
    ap.add_argument("--scale", type=float, default=1.0, help="UI scale")
    ap.add_argument(
        "--shader",
        default="rt-fast",
        choices=["minimal", "default", "rt-fast", "rt-med", "rt"],
    )
    ap.add_argument(
        "--teleop",
        action="store_true",
        help="start with ROS teleop follow enabled",
    )
    ap.add_argument(
        "--data-collection",
        action="store_true",
        help="enable teleop follow + publish status/cameras for Agent",
    )
    ap.add_argument(
        "--gripper-invert",
        action="store_true",
        help="invert gripper polarity on ROS command",
    )
    ap.add_argument(
        "--http-port",
        type=int,
        default=DEFAULT_HTTP_PORT,
        help=f"HTTP API port (default {DEFAULT_HTTP_PORT}; 0 disables)",
    )
    args = ap.parse_args()
    ControlGUI(
        env_id=args.env,
        build_config=args.build_config,
        scale=args.scale,
        shader=args.shader,
        teleop=args.teleop or args.data_collection,
        gripper_invert=args.gripper_invert,
        http_port=args.http_port,
    ).run()
