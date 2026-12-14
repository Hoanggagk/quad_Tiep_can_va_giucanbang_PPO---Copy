"""PPO-4R reward shared by the motor training environments."""

from __future__ import annotations

from dataclasses import dataclass
import math


REWARD_VERSION = 10
REWARD_VERSION_3R = 11
LEGACY_REWARD_VERSIONS = {REWARD_VERSION: 8, REWARD_VERSION_3R: 9}


@dataclass(frozen=True)
class RewardConfig:
    position_radius_m: float = 0.5
    approach_weight: float = 2.0
    attitude_weight: float = 0.15
    survival_reward: float = 0.10
    saturation_margin: float = 0.02

    def validate(self) -> None:
        if not all(
            math.isfinite(value) and value >= 0.0
            for value in vars(self).values()
        ):
            raise ValueError("RewardConfig requires finite non-negative values")
        if self.position_radius_m <= 0.0 or self.approach_weight <= 0.0:
            raise ValueError("position_radius_m and approach_weight must be positive")
        if self.saturation_margin >= 0.5:
            raise ValueError("saturation_margin must be in [0, 0.5)")


def ppo_4r_terms(
    config: RewardConfig,
    *,
    position_error_m: float,
    previous_position_error_m: float | None,
    roll_rad: float,
    pitch_rad: float,
    yaw_rad: float,
    crashed: bool,
) -> dict[str, float]:
    previous_error = (
        position_error_m
        if previous_position_error_m is None
        else previous_position_error_m
    )
    return {
        "position": max(0.0, 1.0 - position_error_m / config.position_radius_m),
        "approach": config.approach_weight * (previous_error - position_error_m),
        "survival": 0.0 if crashed else config.survival_reward,
        "attitude": -config.attitude_weight * (
            abs(roll_rad) + abs(pitch_rad) + abs(yaw_rad)
        ),
    }
