"""Run the PPO-3R motor checkpoint against a force pulse in ProjectAirSim.

The shared runner exports trajectory_epNNN.csv for visualize_results.py and
telemetry_epNNN.csv with per-step motor commands and applied force.
"""

import asyncio
from pathlib import Path

from drone_control.action_spaces.motor_residual.control_disturbance import PROJECT_ROOT, main
from drone_control.action_spaces.motor_residual.env import DroneMotorHoverEnv
from drone_control.action_spaces.motor_residual.reward import REWARD_VERSION_3R


DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "drone-control-using-reinforcement-learning" / "checkpoints_motor_transfer"
    / "pybullet_motor_3r_20261208_130813_088003" / "final_episode_001842_step_001000000.pth"
)


class DroneMotorHover3REnv(DroneMotorHoverEnv):
    """Use the position, attitude, and survival rewards of the trained 3R policy."""

    REWARD_VERSION = REWARD_VERSION_3R
    INCLUDE_APPROACH_REWARD = False


if __name__ == "__main__":
    asyncio.run(main(
        default_model_path=DEFAULT_MODEL_PATH,
        default_save_dir=Path("control_results") / "motor_disturbance_3r",
        environment_type=DroneMotorHover3REnv,
    ))
