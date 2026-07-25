"""Headless / viewer smoke demo for Fetch in ReplicaCAD.

  conda activate fetch_maniskill
  cd maniskill_sim
  python demo.py                  # write frames/demo.mp4 (or PNGs)
  python demo.py --viewer         # interactive SAPIEN viewer
  python demo.py --resets 3       # multiple env.reset cycles
"""
from __future__ import annotations

import argparse
import os

if not os.path.exists("/dev/nvidia0") and "VK_ICD_FILENAMES" not in os.environ:
    _lvp = "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
    if os.path.exists(_lvp):
        os.environ["VK_ICD_FILENAMES"] = _lvp

import gymnasium as gym
import mani_skill.envs  # noqa: F401
import numpy as np

import fetch_gui_env  # noqa: F401
from fetch_mapping import (
    REST_HEAD_PAN,
    REST_HEAD_TILT,
    REST_TORSO_M,
    apply_rest_keyframe,
    build_action,
    read_qpos,
    resolve_joint_index,
    rest_arm6,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--build-config", type=int, default=0)
    ap.add_argument("--steps", type=int, default=90)
    ap.add_argument("--resets", type=int, default=1)
    ap.add_argument("--out", default="frames")
    ap.add_argument(
        "--shader",
        default="rt-med",
        choices=["minimal", "default", "rt-fast", "rt-med", "rt"],
    )
    args = ap.parse_args()

    render_mode = "human" if args.viewer else "rgb_array"
    env = gym.make(
        "ReplicaCADFetchGUI-v0",
        robot_uids="fetch",
        scene_builder_cls="ReplicaCAD",
        build_config_idxs=[args.build_config],
        num_envs=1,
        obs_mode="rgb" if not args.viewer else "none",
        control_mode="pd_joint_pos",
        render_mode=render_mode,
        sim_backend="physx_cpu",
        human_render_camera_configs=dict(shader_pack=args.shader),
    )
    print("env: ReplicaCADFetchGUI-v0 (Fetch + ReplicaCAD)")
    print("action space:", env.action_space.shape)

    os.makedirs(args.out, exist_ok=True)
    frames = []
    idx = None

    def step_phase(n, base=(0.0, 0.0), torso=None, grip=0.5, arm=None):
        nonlocal idx
        agent = env.unwrapped.agent
        if idx is None:
            idx = resolve_joint_index(agent.robot)
        arm6 = rest_arm6() if arm is None else np.asarray(arm, dtype=np.float64)
        h = REST_TORSO_M if torso is None else float(torso)
        for _ in range(n):
            qpos = read_qpos(agent.robot)
            act = build_action(
                arm6_rad=arm6,
                grip_opening=grip,
                torso_m=h,
                base_vx=base[0],
                base_yaw=base[1],
                qpos=qpos,
                idx=idx,
                head_pan=REST_HEAD_PAN,
                head_tilt=REST_HEAD_TILT,
            )
            env.step(act)
            if args.viewer:
                env.render()
            else:
                img = env.render()[0]
                img = img.cpu().numpy() if hasattr(img, "cpu") else np.asarray(img)
                frames.append(img.astype(np.uint8))

    for ep in range(args.resets):
        env.reset(seed=ep)
        apply_rest_keyframe(env.unwrapped)
        print(f"[reset {ep}] Fetch rest pose")
        n = max(1, args.steps // max(1, args.resets))
        step_phase(n // 3)
        step_phase(n // 3, base=(0.2, 0.0))
        step_phase(n - 2 * (n // 3), torso=0.2, grip=1.0)

    if not args.viewer and frames:
        try:
            import imageio

            path = os.path.join(args.out, "demo.mp4")
            imageio.mimsave(path, frames, fps=15)
            print("wrote", path, f"({len(frames)} frames)")
        except Exception as e:
            print("could not write video:", e)
            from PIL import Image

            for i, f in enumerate(frames[:: max(1, len(frames) // 8)]):
                Image.fromarray(f).save(os.path.join(args.out, f"frame_{i:03d}.png"))
            print("wrote PNG samples under", args.out)

    env.close()


if __name__ == "__main__":
    main()
