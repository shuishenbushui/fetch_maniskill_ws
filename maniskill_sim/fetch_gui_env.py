"""ReplicaCAD + Fetch env tailored for the Tk control GUI.

Differences from stock ``SceneManipulation-v1`` (Fetch):
  * single free ``render_camera`` for robot-centric orbit overview
    (drops the fixed room camera + torso-mounted ``robot_render_camera`` tile)
  * onboard sensors keep ManiSkill Fetch defaults (128x128, fov=2)
"""
from __future__ import annotations

from mani_skill.envs.scenes.base_env import SceneManipulationEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env


@register_env("ReplicaCADFetchGUI-v0", max_episode_steps=100000)
class ReplicaCADFetchGUIEnv(SceneManipulationEnv):
    """Fetch in ReplicaCAD with one orbitable human-render camera."""

    @property
    def _default_human_render_camera_configs(self):
        # Free (unmounted) camera — GUI re-aims it every frame around the robot.
        return CameraConfig(
            "render_camera",
            sapien_utils.look_at([2.0, -2.0, 2.0], [0.0, 0.0, 0.5]),
            512,
            512,
            1.0,
            0.01,
            100,
        )
