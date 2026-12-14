import csv
import json
import math
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from drone_control.action_spaces.motor_residual.curriculum import MotorCurriculum
from drone_control.action_spaces.motor_residual.env import (
    ACTUATOR_ORDER,
    DroneMotorHoverEnv,
)
from drone_control.action_spaces.motor_residual.train import (
    ACTION_STD_DECAY_FREQ_TIMESTEPS,
    ACTION_STD_DECAY_RATE,
    ACTION_STD_INIT,
    ACTION_CORRELATION,
    ACTION_DIM,
    CHECKPOINT_SCHEMA_VERSION,
    CHECKPOINT_ROOT,
    CONTROL_DT,
    CONTROL_FREQUENCY_HZ,
    EPS_CLIP,
    GAE_LAMBDA,
    GAMMA,
    K_EPOCHS,
    LOG_ROOT,
    LR_ACTOR,
    LR_CRITIC,
    MAX_TRAINING_TIMESTEPS,
    MIN_ACTION_STD,
    MOTOR_TASK_CONTRACT,
    OBSERVATION_LAYOUT,
    SAVE_MODEL_FREQ,
    STATE_DIM,
    STEPS_PER_EPISODE,
    TARGET_KL,
    UPDATE_TIMESTEP,
    build_checkpoint_metadata,
    make_run_id,
    make_training_curriculum,
    metadata_path_for,
    save_checkpoint_with_metadata,
    train,
    validate_resume_checkpoint,
)


class FakeAgent:
    def save(self, path: str) -> None:
        Path(path).write_bytes(b"fake motor checkpoint")


class TestMotorTrainingEntryPoint(unittest.TestCase):
    def test_training_stage_thresholds_match_reference_profile(self) -> None:
        stages = make_training_curriculum().stages
        for stage, position_limit in zip(stages, (1.10, 0.35, 0.35, 0.35), strict=True):
            self.assertEqual(stage.min_evaluation_episodes, 10)
            self.assertEqual(stage.min_survival_rate, 0.80)
            self.assertEqual(stage.min_success_rate, 0.70)
            self.assertEqual(stage.max_position_rmse_m, position_limit)
            self.assertEqual(stage.max_attitude_rmse_rad, math.radians(15.0))

    def setUp(self) -> None:
        self.curriculum = MotorCurriculum(seed=1)
        self.env = DroneMotorHoverEnv(
            dt=CONTROL_DT,
            connect=False,
            curriculum=self.curriculum,
            task_contract=MOTOR_TASK_CONTRACT,
        )

    def tearDown(self) -> None:
        self.env.close()

    def test_motor_dimensions_and_observation_layout(self) -> None:
        self.assertEqual(STATE_DIM, 13)
        self.assertEqual(ACTION_DIM, 4)
        self.assertEqual(CONTROL_FREQUENCY_HZ, 50.0)
        self.assertEqual(CONTROL_DT, 0.02)
        self.assertEqual(STEPS_PER_EPISODE, 750)
        self.assertEqual(self.env.MAX_STEPS_PER_EPISODE, STEPS_PER_EPISODE)
        self.assertEqual(self.env.success_tracker.required_steps, 100)
        self.assertEqual(STEPS_PER_EPISODE * CONTROL_DT, 15.0)
        self.assertEqual(len(OBSERVATION_LAYOUT), STATE_DIM)
        self.assertEqual(
            OBSERVATION_LAYOUT,
            (
                "x_m", "y_m", "z_m", "roll_rad", "pitch_rad", "yaw_rad",
                "vx_mps", "vy_mps", "vz_mps", "roll_rate_radps",
                "pitch_rate_radps", "yaw_rate_radps", "distance_to_goal_m",
            ),
        )

    def test_output_namespaces_are_separate_from_velocity_training(self) -> None:
        self.assertEqual(LOG_ROOT.as_posix(), "log_dir/hover_motor")
        self.assertEqual(CHECKPOINT_ROOT.as_posix(), "checkpoints_motor")

    def test_run_id_is_deterministic_for_timestamp_and_motor_prefixed(self) -> None:
        run_id = make_run_id(datetime(2026, 1, 2, 3, 4, 5, 6000))
        self.assertEqual(run_id, "motor_20260102_030405_006000")

    def test_metadata_contains_all_required_fields(self) -> None:
        metadata = build_checkpoint_metadata(
            self.env,
            self.curriculum,
            run_id="motor_test",
            episode=3,
            timestep=100,
        )
        required = {
            "schema_version",
            "state_dim",
            "action_dim",
            "action_mapping",
            "action_mapping_version",
            "policy_distribution",
            "projectairsim_signal_bounds",
            "actuator_order",
            "max_rpm",
            "hover_rpm",
            "hover_control_signal",
            "observation_layout",
            "observation_schema_version",
            "task_contract",
            "ppo_config",
            "reward_weights",
            "control_frequency_hz",
            "source_id",
        }
        self.assertTrue(required.issubset(metadata))
        self.assertEqual(metadata["actuator_order"], list(ACTUATOR_ORDER))
        self.assertEqual(metadata["state_dim"], 13)
        self.assertEqual(metadata["action_dim"], 4)
        self.assertEqual(metadata["control_frequency_hz"], 50.0)
        self.assertEqual(metadata["control_dt_seconds"], 0.02)
        self.assertEqual(metadata["task_contract"]["motor_episode_seconds"], 15.0)
        self.assertEqual(metadata["schema_version"], 9)
        self.assertEqual(metadata["reward_version"], 10)
        self.assertEqual(metadata["reward_weights"]["position_radius_m"], 0.5)
        self.assertEqual(metadata["observation_schema_version"], 3)
        self.assertEqual(metadata["action_mapping_version"], 5)
        self.assertEqual(metadata["policy_distribution"], "mean_tanh_gaussian")
        self.assertTrue(metadata["source_id"].startswith("sha256:"))

    def test_motor_exploration_profile_is_recorded_in_metadata(self) -> None:
        metadata = build_checkpoint_metadata(
            self.env, self.curriculum, run_id="motor_test", episode=0, timestep=0
        )
        self.assertEqual(CHECKPOINT_SCHEMA_VERSION, 9)
        self.assertEqual(ACTION_CORRELATION, 0.20)
        self.assertEqual(ACTION_STD_INIT, 0.6)
        self.assertEqual(ACTION_STD_DECAY_RATE, 0.10)
        self.assertEqual(ACTION_STD_DECAY_FREQ_TIMESTEPS, 250_000)
        self.assertEqual(MIN_ACTION_STD, 0.1)
        self.assertEqual(MAX_TRAINING_TIMESTEPS, 1_000_000)
        self.assertEqual(UPDATE_TIMESTEP, 2_000)
        self.assertEqual(SAVE_MODEL_FREQ, 100_000)
        self.assertEqual(K_EPOCHS, 80)
        self.assertEqual(EPS_CLIP, 0.2)
        self.assertEqual(GAMMA, 0.995)
        self.assertEqual(GAE_LAMBDA, 0.975)
        self.assertEqual(LR_ACTOR, 3e-4)
        self.assertEqual(LR_CRITIC, 3e-4)
        self.assertIsNone(TARGET_KL)
        self.assertEqual(metadata["ppo_config"]["action_std_decay_rate"], 0.10)
        self.assertEqual(metadata["ppo_config"]["lr_actor"], 3e-4)
        self.assertIsNone(metadata["ppo_config"]["target_kl"])
        self.assertEqual(
            metadata["ppo_config"]["action_std_init"], ACTION_STD_INIT
        )
        self.assertEqual(
            metadata["ppo_config"]["action_correlation"], ACTION_CORRELATION
        )
        self.assertEqual(
            metadata["ppo_config"]["min_action_std"], MIN_ACTION_STD
        )
        self.assertEqual(
            metadata["ppo_config"]["action_std_decay_freq_timesteps"],
            ACTION_STD_DECAY_FREQ_TIMESTEPS,
        )

    def test_checkpoint_and_sidecar_are_saved_without_overwrite(self) -> None:
        metadata = build_checkpoint_metadata(
            self.env, self.curriculum, run_id="motor_test", episode=0, timestep=0
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "checkpoint.pth"
            save_checkpoint_with_metadata(FakeAgent(), checkpoint, metadata)
            self.assertTrue(checkpoint.is_file())
            sidecar = metadata_path_for(checkpoint)
            self.assertTrue(sidecar.is_file())
            self.assertEqual(
                json.loads(sidecar.read_text(encoding="utf-8"))["policy_type"],
                "motor_level_ppo",
            )
            with self.assertRaises(FileExistsError):
                save_checkpoint_with_metadata(FakeAgent(), checkpoint, metadata)

    def test_resume_rejects_checkpoint_without_motor_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "velocity.pth"
            checkpoint.write_bytes(b"velocity checkpoint")
            with self.assertRaisesRegex(ValueError, "thiếu metadata"):
                validate_resume_checkpoint(checkpoint)

    def test_resume_rejects_wrong_dimensions(self) -> None:
        metadata = build_checkpoint_metadata(
            self.env, self.curriculum, run_id="motor_test", episode=0, timestep=0
        )
        metadata["action_dim"] = 3
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "wrong.pth"
            checkpoint.write_bytes(b"wrong checkpoint")
            metadata_path_for(checkpoint).write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "action_dim"):
                validate_resume_checkpoint(checkpoint)

    def test_resume_rejects_legacy_action_mapping(self) -> None:
        metadata = build_checkpoint_metadata(
            self.env, self.curriculum, run_id="motor_test", episode=0, timestep=0
        )
        metadata["action_mapping_version"] = 4
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "legacy.pth"
            checkpoint.write_bytes(b"legacy checkpoint")
            metadata_path_for(checkpoint).write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "action_mapping_version"):
                validate_resume_checkpoint(checkpoint)

    def test_resume_rejects_legacy_observation_schema(self) -> None:
        metadata = build_checkpoint_metadata(
            self.env, self.curriculum, run_id="motor_test", episode=0, timestep=0
        )
        metadata["observation_schema_version"] = 1
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "legacy_observation.pth"
            checkpoint.write_bytes(b"legacy observation checkpoint")
            metadata_path_for(checkpoint).write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "observation_schema_version"):
                validate_resume_checkpoint(checkpoint)

    def test_resume_rejects_legacy_state_twenty_checkpoint(self) -> None:
        metadata = build_checkpoint_metadata(
            self.env, self.curriculum, run_id="motor_test", episode=0, timestep=0
        )
        metadata["state_dim"] = 20
        metadata["observation_schema_version"] = 2
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "legacy_state_20.pth"
            checkpoint.write_bytes(b"legacy state 20 checkpoint")
            metadata_path_for(checkpoint).write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "state_dim"):
                validate_resume_checkpoint(checkpoint)


class TestMotorTrainingCSV(unittest.IsolatedAsyncioTestCase):
    async def test_first_episode_writes_hold_progress_and_termination(self) -> None:
        observation = [0.0] * STATE_DIM
        env = Mock()
        env.reset.return_value = (observation, {})
        env.step = AsyncMock(return_value=(observation, 0.0, False, True, {
            "termination_reason": "timeout",
            "curriculum_task": {"sustained_seconds": 1.0},
        }))
        agent = Mock(action_std=0.6)
        agent.select_action.return_value = [0.0] * ACTION_DIM
        module = "drone_control.action_spaces.motor_residual.train"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch(f"{module}.LOG_ROOT", root / "logs"),
                patch(f"{module}.CHECKPOINT_ROOT", root / "checkpoints"),
                patch(f"{module}.DroneMotorHoverEnv", return_value=env) as env_class,
                patch(f"{module}.build_checkpoint_metadata", return_value={}),
                patch(f"{module}.save_checkpoint_with_metadata"),
                patch("drone_control.algorithms.ppo.PPO", return_value=agent),
            ):
                env_class.TAKEOFF_CURRICULUM_HOLD_SECONDS = 2.0
                await train(max_timesteps=1, monitor_enabled=False)
            log_path, = (root / "logs").glob("*/training.csv")
            with log_path.open(newline="", encoding="utf-8") as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(row["hold_progress_percent"], "50")
            self.assertEqual(row["termination_reason"], "timeout")


if __name__ == "__main__":
    unittest.main()
