import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np

from drone_control.action_spaces.motor_residual.evaluate import (
    deterministic_action,
    evaluate,
    make_agent,
)


class MotorEvaluationTests(unittest.TestCase):
    def test_deterministic_action_is_finite_and_bounded(self):
        action = deterministic_action(make_agent(), np.zeros(13, dtype=np.float32))
        self.assertEqual(action.shape, (4,))
        self.assertTrue(np.all(np.isfinite(action)))
        self.assertTrue(np.all(action >= -1.0))
        self.assertTrue(np.all(action <= 1.0))


class TestMotorEvaluationStage(unittest.IsolatedAsyncioTestCase):
    async def test_evaluation_uses_checkpoint_stage_or_explicit_override(self):
        module = "drone_control.action_spaces.motor_residual.evaluate"
        metadata = {"curriculum": {"stage_name": "short_reaching"}}
        observation = np.zeros(13, dtype=np.float32)
        with (
            patch(f"{module}.validate_resume_checkpoint", return_value=metadata),
            patch(f"{module}.make_agent"),
            patch(f"{module}.deterministic_action", return_value=np.zeros(4)),
            patch(f"{module}.DroneMotorHoverEnv") as env_class,
        ):
            env = env_class.return_value
            env.reset.return_value = observation, {}
            env.step = AsyncMock(return_value=(observation, 0.0, False, True, {}))
            for override, expected in ((None, "short_reaching"), ("takeoff", "takeoff")):
                report = await evaluate(Path("test.pth"), stage=override)
                curriculum = env_class.call_args.kwargs["curriculum"]
                self.assertEqual([stage.name for stage in curriculum.stages], [expected])
                self.assertEqual(report["stage"], expected)


if __name__ == "__main__":
    unittest.main()
