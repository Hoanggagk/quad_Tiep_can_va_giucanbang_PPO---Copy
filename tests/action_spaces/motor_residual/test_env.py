import asyncio
import math
import unittest
from unittest.mock import AsyncMock, Mock

import numpy as np

from drone_control.action_spaces.motor_residual.curriculum import MotorCurriculum
from drone_control.action_spaces.motor_residual.env import (
    ACTUATOR_ORDER,
    DroneMotorHoverEnv,
)


def make_pose(
    timestamp_ns: int,
    *,
    x: float = 0.0,
    y: float = 0.0,
    z: float = -2.0,
) -> dict:
    return {
        "time_stamp": timestamp_ns,
        "translation": {"x": x, "y": y, "z": z},
        "rotation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
    }


class TestMotorActionMapping(unittest.TestCase):
    def setUp(self) -> None:
        self.env = DroneMotorHoverEnv(connect=False)

    def tearDown(self) -> None:
        self.env.close()

    def test_spaces_have_expected_shapes_and_bounds(self) -> None:
        self.assertEqual(self.env.action_space.shape, (4,))
        self.assertEqual(self.env.observation_space.shape, (13,))
        np.testing.assert_allclose(self.env.action_space.low, -1.0)
        np.testing.assert_allclose(self.env.action_space.high, 1.0)

    def test_action_outside_normalized_bounds_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "không tự clip"):
            self.env.action_to_motor_command([2.0, -1.0, 0.0, 1.0])

    def test_zero_action_maps_to_hover_operating_point(self) -> None:
        command = self.env.action_to_motor_command(np.zeros(4))
        np.testing.assert_allclose(command.rpm, self.env.hover_rpm, rtol=1e-6)
        np.testing.assert_allclose(
            command.control_signal,
            self.env.hover_control_signal,
            rtol=1e-6,
        )

    def test_action_mapping_is_symmetric_around_hover(self) -> None:
        command = self.env.action_to_motor_command([-1.0, 0.0, 1.0, 0.5])
        scale = 0.05
        np.testing.assert_allclose(
            command.control_signal,
            [
                self.env.hover_control_signal - scale,
                self.env.hover_control_signal,
                self.env.hover_control_signal + scale,
                self.env.hover_control_signal + 0.5 * scale,
            ],
            rtol=1e-6,
            atol=1e-7,
        )

    def test_rpm_is_always_within_projectairsim_bounds(self) -> None:
        for action in (np.full(4, -1.0), np.zeros(4), np.full(4, 1.0)):
            rpm = self.env.action_to_motor_command(action).rpm
            self.assertTrue(np.all(rpm >= 0.0))
            self.assertTrue(np.all(rpm <= self.env.max_rpm))

    def test_rpm_to_control_signal_uses_square_relationship(self) -> None:
        command = self.env.action_to_motor_command([-1.0, -0.25, 0.25, 1.0])
        expected = np.square(command.rpm.astype(np.float64) / self.env.max_rpm)
        np.testing.assert_allclose(command.control_signal, expected, rtol=1e-6)

    def test_hover_bias_moves_neutral_point_and_keeps_symmetric_residual(self) -> None:
        self.env.hover_signal_bias = 0.03
        command = self.env.action_to_motor_command([-1.0, 0.0, 1.0, 0.0])
        hover = self.env.hover_control_signal + 0.03
        scale = 0.05
        np.testing.assert_allclose(
            command.control_signal,
            [hover - scale, hover, hover + scale, hover],
            rtol=1e-6,
            atol=1e-7,
        )

    def test_actuator_map_uses_fl_fr_rl_rr_order(self) -> None:
        command = self.env.action_to_motor_command([-1.0, -0.5, 0.5, 1.0])
        self.assertEqual(tuple(command.actuator_map), ACTUATOR_ORDER)
        for index, actuator_id in enumerate(ACTUATOR_ORDER):
            self.assertAlmostEqual(
                command.actuator_map[actuator_id],
                float(command.control_signal[index]),
                places=7,
            )

    def test_prev_action_and_motor_state_have_four_elements(self) -> None:
        self.assertEqual(self.env.prev_action.shape, (4,))
        self.assertEqual(self.env.prev_motor_rpm.shape, (4,))
        self.assertEqual(self.env.prev_motor_signal.shape, (4,))

    def test_invalid_action_shape_and_nonfinite_value_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.env.action_to_motor_command([0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            self.env.action_to_motor_command([0.0, math.nan, 0.0, 0.0])


class TestMotorObservation(unittest.TestCase):
    def setUp(self) -> None:
        self.env = DroneMotorHoverEnv(connect=False)

    def tearDown(self) -> None:
        self.env.close()

    def test_observation_uses_only_indices_zero_to_twelve(self) -> None:
        self.env.prev_motor_signal = np.array([0.1, 0.2, 0.3, 0.4])
        self.env.pose_callback("pose", make_pose(1_000_000_000))
        observation = self.env.get_observation()
        self.assertEqual(observation.shape, (13,))
        self.assertEqual(observation.dtype, np.float32)
        self.assertAlmostEqual(float(observation[12]), 0.0)

    def test_pose_callback_estimates_linear_velocity_from_sim_time(self) -> None:
        self.env.pose_callback("pose", make_pose(1_000_000_000, x=0.0))
        self.env.pose_callback("pose", make_pose(1_020_000_000, x=0.02))
        observation = self.env.get_observation()
        self.assertAlmostEqual(float(observation[6]), 1.0, places=6)

    def test_angular_velocity_uses_world_axes_for_a_tilted_drone(self) -> None:
        first = make_pose(1_000_000_000)
        second = make_pose(1_020_000_000)
        tilt = math.pi / 4
        half_turn = 0.01
        first["rotation"] = dict(w=math.cos(tilt), x=math.sin(tilt), y=0.0, z=0.0)
        second["rotation"] = dict(
            w=math.cos(half_turn) * math.cos(tilt),
            x=math.cos(half_turn) * math.sin(tilt),
            y=math.sin(half_turn) * math.cos(tilt),
            z=-math.sin(half_turn) * math.sin(tilt),
        )
        self.env.pose_callback("pose", first)
        self.env.pose_callback("pose", second)
        np.testing.assert_allclose(self.env.get_observation()[9:12], [0, 1, 0], atol=1e-6)

        second["time_stamp"] = 1_040_000_000
        second["rotation"] = {key: -value for key, value in second["rotation"].items()}
        self.env.pose_callback("pose", second)
        np.testing.assert_allclose(self.env.get_observation()[9:12], [0, 0, 0], atol=1e-6)

    def test_last_observation_element_is_distance_to_goal(self) -> None:
        self.env.goal_pose = np.array([1.0, -1.0, -3.0])
        self.env.pose_callback("pose", make_pose(1_000_000_000, x=0.25, y=-0.5, z=-2.0))
        observation = self.env.get_observation()
        self.assertAlmostEqual(float(observation[12]), math.sqrt(1.8125), places=6)

    def test_observation_requires_actual_pose(self) -> None:
        with self.assertRaises(RuntimeError):
            self.env.get_observation()


class TestMotorRuntimeSafety(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.env = DroneMotorHoverEnv(
            connect=False,
            pose_timeout_seconds=0.001,
            use_takeoff_curriculum_hold=True,
        )
        self.world = Mock()
        self.world.get_sim_time.return_value = 1_000_000_000
        self.client = Mock()
        self.actor = Mock()
        self.env.client = self.client
        self.env.world = self.world
        self.env.actor = self.actor
        self.env._connected = True
        self.env.pose_callback("pose", make_pose(1_000_000_000))

    def tearDown(self) -> None:
        self.env.close()

    async def test_rejected_motor_command_raises_and_stops_all_rotors(self) -> None:
        # Lần 1: command bị từ chối; lần 2: emergency stop; lần 3: teardown stop.
        self.actor.set_control_signals.side_effect = [False, True, True]

        with self.assertRaisesRegex(RuntimeError, "từ chối motor command"):
            await self.env.step(np.zeros(4))

        final_command = self.actor.set_control_signals.call_args_list[-1].args[0]
        self.assertEqual(final_command, {key: 0.0 for key in ACTUATOR_ORDER})

    async def test_pose_timeout_stops_all_rotors(self) -> None:
        self.actor.set_control_signals.return_value = True

        with self.assertRaises(TimeoutError):
            await self.env.step(np.zeros(4))

        final_command = self.actor.set_control_signals.call_args_list[-1].args[0]
        self.assertEqual(final_command, {key: 0.0 for key in ACTUATOR_ORDER})

    async def test_simulation_exception_stops_all_rotors(self) -> None:
        self.actor.set_control_signals.return_value = True
        self.world.continue_for_sim_time.side_effect = RuntimeError("sim failure")

        with self.assertRaisesRegex(RuntimeError, "sim failure"):
            await self.env.step(np.zeros(4))

        final_command = self.actor.set_control_signals.call_args_list[-1].args[0]
        self.assertEqual(final_command, {key: 0.0 for key in ACTUATOR_ORDER})

    async def test_successful_step_updates_previous_motor_state(self) -> None:
        self.actor.set_control_signals.return_value = True
        self.env._wait_for_pose_sync_async = AsyncMock(return_value=None)
        self.env._previous_position_error_m = 0.5

        observation, reward, terminated, truncated, info = await self.env.step(
            np.zeros(4)
        )

        self.assertEqual(observation.shape, (13,))
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertIn("reward_terms", info)
        self.assertIn("total", info["reward_terms"])
        self.assertAlmostEqual(reward, 2.10)
        self.assertEqual(self.env._previous_position_error_m, 0.0)
        np.testing.assert_allclose(
            self.env.prev_motor_signal,
            self.env.hover_control_signal,
            rtol=1e-6,
        )
        np.testing.assert_allclose(info["motor_rpm"], self.env.hover_rpm, rtol=1e-6)

    async def test_takeoff_counts_curriculum_success_on_official_timeout(self) -> None:
        self.actor.set_control_signals.return_value = True
        self.env._wait_for_pose_sync_async = AsyncMock()
        self.env.curriculum = MotorCurriculum(seed=1)
        self.env.episode_conditions = self.env.curriculum.sample_episode()
        self.env.actor_pose[5] = math.radians(20.0)
        self.env.linear_velocity[0] = 0.5
        self.env._step_count = self.env.MAX_STEPS_PER_EPISODE - 100

        for _ in range(100):
            _, _, terminated, truncated, info = await self.env.step(np.zeros(4))

        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["termination_reason"], "timeout")
        self.assertFalse(info["is_success"])
        self.assertEqual(info["curriculum_task"]["sustained_seconds"], 2.0)
        self.assertTrue(info["curriculum_result"]["success"])
        self.assertTrue(info["curriculum_result"]["survived"])
        self.assertEqual(info["curriculum_result"]["attitude_rmse_rad"], 0.0)

    async def test_close_stops_all_rotors(self) -> None:
        self.actor.set_control_signals.return_value = True
        self.env.close()
        final_command = self.actor.set_control_signals.call_args_list[-1].args[0]
        self.assertEqual(final_command, {key: 0.0 for key in ACTUATOR_ORDER})


if __name__ == "__main__":
    unittest.main()
