"""Evaluate a compatible motor-level checkpoint in ProjectAirSim."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from drone_control.action_spaces.motor_residual.env import DroneMotorHoverEnv
from drone_control.action_spaces.motor_residual.curriculum import (
    MotorCurriculum,
    default_motor_curriculum,
)
from drone_control.action_spaces.motor_residual.train import (
    ACTION_DIM,
    ACTION_CORRELATION,
    ACTION_STD_INIT,
    CONTROL_DT,
    EPS_CLIP,
    GAE_LAMBDA,
    GAMMA,
    K_EPOCHS,
    LR_ACTOR,
    LR_CRITIC,
    MOTOR_TASK_CONTRACT,
    POLICY_DISTRIBUTION,
    STATE_DIM,
    STEPS_PER_EPISODE,
    TARGET_KL,
    validate_resume_checkpoint,
)
from drone_control.algorithms.ppo import PPO


def make_agent() -> PPO:
    return PPO(
        STATE_DIM,
        ACTION_DIM,
        LR_ACTOR,
        LR_CRITIC,
        GAMMA,
        K_EPOCHS,
        EPS_CLIP,
        ACTION_STD_INIT,
        action_low=-1.0,
        action_high=1.0,
        action_distribution=POLICY_DISTRIBUTION,
        gae_lambda=GAE_LAMBDA,
        target_kl=TARGET_KL,
        action_correlation=ACTION_CORRELATION,
    )


def deterministic_action(agent: PPO, observation: np.ndarray) -> np.ndarray:
    policy = agent.policy_old
    device = next(policy.parameters()).device
    state = torch.as_tensor(observation, dtype=torch.float32, device=device)
    result = policy.act_deterministic(state).cpu().numpy()
    if result.shape != (ACTION_DIM,) or not np.all(np.isfinite(result)):
        raise RuntimeError("Policy produced an invalid deterministic action")
    return result


async def evaluate(
    checkpoint_path: Path,
    *,
    episodes: int = 1,
    seed: int = 42,
    stage: str | None = None,
) -> dict[str, Any]:
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    metadata = validate_resume_checkpoint(checkpoint_path, allow_legacy_reward=True)
    checkpoint_stage = metadata.get("curriculum", {}).get("stage_name")
    stages = {item.name: item for item in default_motor_curriculum()}
    selected_stage = stage if stage is not None else checkpoint_stage
    if selected_stage not in stages:
        raise ValueError(f"Unknown curriculum stage {selected_stage!r}. Set --stage explicitly.")
    curriculum = MotorCurriculum(stages=(stages[selected_stage],), seed=seed)
    agent = make_agent()
    agent.load(str(checkpoint_path))
    env = DroneMotorHoverEnv(
        dt=CONTROL_DT, task_contract=MOTOR_TASK_CONTRACT, curriculum=curriculum
    )
    results: list[dict[str, Any]] = []
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode, reload_scene=True)
            total_reward = 0.0
            final_info: dict[str, Any] = {}
            terminated = truncated = False
            step_count = 0
            for step_count in range(1, STEPS_PER_EPISODE + 1):
                action = deterministic_action(agent, observation)
                observation, reward, terminated, truncated, final_info = await env.step(action)
                total_reward += float(reward)
                if terminated or truncated:
                    break
            results.append({
                "episode": episode,
                "seed": seed + episode,
                "steps": step_count,
                "reward": total_reward,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "success": bool(final_info.get("is_success", False)),
                "termination_reason": final_info.get("termination_reason"),
                "position_error_m": final_info.get("reward_terms", {}).get(
                    "position_error_m"
                ),
                "velocity_norm_mps": final_info.get("reward_terms", {}).get(
                    "velocity_norm_mps"
                ),
                "saturation_fraction": final_info.get("reward_terms", {}).get(
                    "saturation_fraction"
                ),
            })
    finally:
        env.close()
    return {
        "checkpoint": str(checkpoint_path),
        "checkpoint_source_id": metadata.get("source_id"),
        "training_reward_version": metadata.get("reward_version"),
        "evaluation_reward_version": DroneMotorHoverEnv.REWARD_VERSION,
        "checkpoint_stage": checkpoint_stage,
        "stage": selected_stage,
        "episodes": results,
    }


def default_output_path() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return Path("evaluation_results") / f"motor_projectairsim_{stamp}.json"


def write_report(report: dict[str, Any], output_path: Path) -> None:
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation report: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a motor-level PPO checkpoint in ProjectAirSim"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--stage", choices=[stage.name for stage in default_motor_curriculum()],
        help="Scenario to evaluate (default: checkpoint curriculum stage)",
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    output = args.output or default_output_path()
    report = await evaluate(
        args.checkpoint, episodes=args.episodes, seed=args.seed, stage=args.stage
    )
    write_report(report, output)
    print(f"Evaluation report: {output}")


if __name__ == "__main__":
    asyncio.run(main())
