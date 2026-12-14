import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, Mock, call

import numpy as np

from drone_control.action_spaces.motor_residual import control_disturbance as motor_test
from drone_control.action_spaces.motor_residual.control_disturbance_3r import DroneMotorHover3REnv


class MotorDisturbanceTests(unittest.IsolatedAsyncioTestCase):
    def test_3r_environment_scores_without_approach_reward(self):
        env = DroneMotorHover3REnv(connect=False)
        self.addCleanup(env.close)
        env.actor_pose = [0.0, 0.0, -1.85, 0.0, 0.0, 0.0]
        env._previous_position_error_m = 0.4

        reward, terms = env.calculate_reward(np.zeros(4), np.zeros(4))

        self.assertNotIn("approach", terms)
        self.assertAlmostEqual(reward, 0.8)
        self.assertEqual(reward, terms["total"])

    def test_pulse_uses_motor_control_frequency(self):
        self.assertEqual(motor_test.pulse_steps(4.5, 0.1), (225, 230))
        with self.assertRaises(ValueError):
            motor_test.pulse_steps(4.51, 0.1)
        with self.assertRaises(ValueError):
            motor_test.pulse_steps(14.98, 0.1)

    async def test_force_is_set_before_motor_step_and_cleared_on_termination(self):
        env = Mock()
        env.actor.set_external_force.return_value = True
        env.world.get_sim_time.side_effect = [0, 20_000_000, 40_000_000]
        observation = np.zeros(13)
        observation[:6] = [1.0, -0.5, -1.25, *np.radians([10, -20, 30])]
        reset_info = {"motor_signal": np.zeros(4), "motor_rpm": np.zeros(4)}
        env.reset.return_value = observation, reset_info
        observed_commands = []

        async def step(action):
            observed_commands.append(env.actor.set_external_force.call_args)
            terminated = len(observed_commands) == 2
            return observation, 1.0, terminated, False, {
                "normalized_action": action,
                "motor_signal": [0.64] * 4,
                "motor_rpm": [5120.0] * 4,
                "is_success": False,
                "termination_reason": "ground_touch" if terminated else None,
                "reward_terms": {"position_error_m": 1.5, "velocity_norm_mps": 0.0},
            }

        env.step = AsyncMock(side_effect=step)
        force = (0.0, 0.0, 8.86)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory_ep001.csv"
            result = await motor_test.run_episode(env, Mock(return_value=np.zeros(4)),
                                                  path, 42, force, 1, 3)
            with path.open(newline="", encoding="utf-8") as stream:
                trajectory = csv.DictReader(stream)
                self.assertEqual(trajectory.fieldnames, [
                    "time_s", "x_m", "y_m", "z_m", "roll_deg", "pitch_deg", "yaw_deg",
                ])
                samples = [list(map(float, row.values())) for row in trajectory]
            with (path.parent / result["telemetry_csv"]).open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))

        np.testing.assert_allclose(samples[-1], [0.04, 1.0, -0.5, 1.25, 10, -20, 30])
        self.assertEqual([row[0] for row in samples], [0.0, 0.02, 0.04])
        self.assertEqual(float(rows[-1]["z_m"]), -1.25)
        self.assertEqual(observed_commands, [None, call(list(force))])
        self.assertEqual(env.actor.set_external_force.call_args_list,
                         [call(list(force)), call([0.0] * 3)])
        self.assertEqual([float(row["force_down_n"]) for row in rows], [0.0, 0.0, 8.86])
        self.assertEqual([float(row["time_s"]) for row in rows], [0.0, 0.02, 0.04])
        self.assertEqual(float(rows[-1]["rpm_command_rr"]), 5120.0)
        self.assertEqual(result["disturbance_applied_steps"], 1)
        self.assertEqual(result["termination_reason"], "ground_touch")
