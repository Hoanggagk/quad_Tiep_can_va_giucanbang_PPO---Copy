from dataclasses import replace
import math
import unittest

import numpy as np

from drone_control.action_spaces.motor_residual.env import (
    DroneMotorHoverEnv,
    RewardConfig,
)


class TestMotorReward(unittest.TestCase):
    def setUp(self) -> None:
        self.env = DroneMotorHoverEnv(connect=False)
        self.hover_signal = np.full(4, self.env.hover_control_signal)
        self.set_state()

    def tearDown(self) -> None:
        self.env.close()

    def set_state(
        self,
        *,
        x: float = 0.0,
        y: float = 0.0,
        z: float = -2.0,
        roll: float = 0.0,
        pitch: float = 0.0,
        yaw: float = 0.0,
        velocity=(0.0, 0.0, 0.0),
        angular_rate=(0.0, 0.0, 0.0),
    ) -> None:
        self.env.actor_pose = [x, y, z, roll, pitch, yaw]
        self.env.linear_velocity = np.asarray(velocity, dtype=np.float64)
        self.env.angular_velocity = np.asarray(angular_rate, dtype=np.float64)
        self.env.done = False
        self.env.crashed = False
        self.env.ground_touch = False
        self.env.termination_reason = None

    def reward(self, current=None, previous=None):
        current = self.hover_signal if current is None else np.asarray(current)
        previous = self.hover_signal if previous is None else np.asarray(previous)
        return self.env.calculate_reward(current, previous)

    def test_stable_hover_earns_position_and_survival_reward(self) -> None:
        total, terms = self.reward()
        self.assertAlmostEqual(total, 1.10)
        self.assertEqual(terms["position"], 1.0)
        self.assertEqual(terms["survival"], 0.10)
        self.assertEqual(terms["approach"], 0.0)
        self.assertEqual(terms["attitude"], 0.0)

    def test_roll_pitch_and_yaw_contribute_to_attitude_penalty(self) -> None:
        hover_total, _ = self.reward()
        self.set_state(
            roll=math.radians(30.0), pitch=math.radians(-20.0), yaw=math.radians(-15.0)
        )
        tilted_total, terms = self.reward()
        self.assertAlmostEqual(terms["attitude"], -0.15 * math.radians(65.0))
        self.assertLess(tilted_total, hover_total)

    def test_yaw_penalty_uses_absolute_yaw_independently_of_target(self) -> None:
        self.env.task_contract = replace(
            self.env.task_contract, yaw_target_rad=math.radians(179.0)
        )
        self.set_state(yaw=math.radians(-179.0))
        _, terms = self.reward()
        self.assertAlmostEqual(terms["attitude"], -0.15 * math.radians(179.0))

    def test_velocity_and_angular_rate_do_not_affect_reward(self) -> None:
        hover_total, _ = self.reward()
        self.set_state(velocity=(1.0, 0.0, 0.0), angular_rate=(0.0, 1.0, 0.0))
        total, terms = self.reward()
        self.assertEqual(total, hover_total)
        self.assertAlmostEqual(terms["velocity_norm_mps"], 1.0)
        self.assertAlmostEqual(terms["angular_rate_norm_radps"], 1.0)

    def test_approach_to_goal_is_rewarded(self) -> None:
        self.env._previous_position_error_m = 1.0
        self.set_state(x=0.5)
        _, terms = self.reward()
        self.assertAlmostEqual(terms["approach"], 1.0)

    def test_position_reward_clips_at_radius_but_approach_remains_signed(self) -> None:
        self.env._previous_position_error_m = 0.25
        self.set_state(x=0.5)
        total, terms = self.reward()
        self.assertEqual(terms["position"], 0.0)
        self.assertEqual(terms["approach"], -0.5)
        self.assertAlmostEqual(total, -0.4)

        self.set_state(x=0.75)
        _, terms = self.reward()
        self.assertEqual(terms["position"], 0.0)

    def test_success_event_preserves_four_term_reward(self) -> None:
        for _ in range(self.env.success_tracker.required_steps):
            self.env._update_task_status()
        self.assertTrue(self.env.last_task_status.success_event)
        total, _ = self.reward()
        self.assertAlmostEqual(total, 1.10)

    def test_ground_touch_removes_survival_reward(self) -> None:
        self.set_state(z=-0.1)
        self.env._check_termination()
        total, terms = self.reward()
        self.assertTrue(self.env.crashed)
        self.assertEqual(self.env.termination_reason, "ground_touch")
        self.assertEqual(terms["survival"], 0.0)
        self.assertEqual(total, 0.0)

    def test_motor_saturation_is_logged_but_not_penalized(self) -> None:
        hover_total, _ = self.reward()
        saturated = np.ones(4)
        saturated_total, terms = self.reward(saturated, saturated)
        self.assertAlmostEqual(terms["saturation_fraction"], 1.0)
        self.assertEqual(saturated_total, hover_total)

    def test_reward_terms_contain_all_logged_components(self) -> None:
        _, terms = self.reward()
        expected = {
            "position",
            "approach",
            "survival",
            "attitude",
            "total",
            "position_error_m",
            "velocity_norm_mps",
            "angular_rate_norm_radps",
            "attitude_error_rad",
            "saturation_fraction",
        }
        self.assertEqual(set(terms), expected)

    def test_tilt_limit_is_70_degrees(self) -> None:
        self.set_state(roll=math.radians(69.0))
        self.env._check_termination()
        self.assertFalse(self.env.done)
        self.set_state(roll=math.radians(71.0))
        self.env._check_termination()
        self.assertTrue(self.env.done)
        self.assertEqual(self.env.termination_reason, "attitude_limit")

    def test_per_step_reward_does_not_scale_with_control_period(self) -> None:
        total_50hz, _ = self.reward()
        env_100hz = DroneMotorHoverEnv(connect=False, dt=0.01)
        try:
            env_100hz.actor_pose = list(self.env.actor_pose)
            env_100hz.linear_velocity = self.env.linear_velocity.copy()
            env_100hz.angular_velocity = self.env.angular_velocity.copy()
            signal = np.full(4, env_100hz.hover_control_signal)
            total_100hz, terms = env_100hz.calculate_reward(signal, signal)
            self.assertAlmostEqual(total_100hz, total_50hz)
            self.assertAlmostEqual(terms["survival"], 0.10)
        finally:
            env_100hz.close()

    def test_invalid_reward_config_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DroneMotorHoverEnv(
                connect=False,
                reward_config=RewardConfig(approach_weight=-1.0),
            )


if __name__ == "__main__":
    unittest.main()
