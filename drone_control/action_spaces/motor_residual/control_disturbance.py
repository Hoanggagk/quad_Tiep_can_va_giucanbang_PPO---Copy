"""Test a four-motor PPO policy against a timed force pulse in ProjectAirSim.

Run from the repository root with ProjectAirSim open:
    python -m drone_control.action_spaces.motor_residual.control_disturbance

Use --check-model to validate and load the checkpoint without connecting.
Use --force-n 0 0 0 for a no-force baseline with the same initial conditions.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

from drone_control.action_spaces.motor_residual.curriculum import (
    MotorCurriculum,
    default_motor_curriculum,
)
from drone_control.action_spaces.motor_residual.env import (
    ACTUATOR_ORDER,
    NANOSECONDS_PER_SECOND,
    OBSERVATION_LAYOUT,
    DroneMotorHoverEnv,
)
from drone_control.action_spaces.motor_residual.train import (
    CONTROL_DT,
    MOTOR_TASK_CONTRACT,
    STATE_DIM,
    STEPS_PER_EPISODE,
    validate_resume_checkpoint,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "drone-control-using-reinforcement-learning" / "checkpoints_motor_transfer"
    / "pybullet_motor_20261208_094916_911405" / "final_episode_001794_step_001000000.pth"
)
ZERO_FORCE = (0.0, 0.0, 0.0)
ROTOR_LABELS = ("fl", "fr", "rl", "rr")
TRAJECTORY_HEADER = ("time_s", "x_m", "y_m", "z_m", "roll_deg", "pitch_deg", "yaw_deg")
TELEMETRY_HEADER = (
    "step", "time_s", *OBSERVATION_LAYOUT,
    *(f"action_{rotor}" for rotor in ROTOR_LABELS),
    *(f"signal_{rotor}" for rotor in ROTOR_LABELS),
    *(f"rpm_command_{rotor}" for rotor in ROTOR_LABELS),
    "force_north_n", "force_east_n", "force_down_n", "reward",
    "success", "termination_reason",
)


def trajectory_row(time_s: float, observation: np.ndarray) -> list[float]:
    north, east, down = observation[:3]
    return [time_s, float(north), float(east), -float(down), *np.degrees(observation[3:6]).tolist()]


def pulse_steps(start_s: float, duration_s: float) -> tuple[int, int]:
    if not math.isfinite(start_s) or not math.isfinite(duration_s):
        raise ValueError("Pulse start and duration must be finite")
    horizon_s = STEPS_PER_EPISODE * CONTROL_DT
    if start_s < 0.0 or duration_s <= 0.0 or start_s > horizon_s or duration_s > horizon_s:
        raise ValueError("Pulse start and duration must be within the episode")
    start, count = round(start_s / CONTROL_DT), round(duration_s / CONTROL_DT)
    if any(
        not math.isclose(seconds, steps * CONTROL_DT, rel_tol=0, abs_tol=1e-9)
        for seconds, steps in ((start_s, start), (duration_s, count))
    ):
        raise ValueError(f"Pulse start and duration must be multiples of {CONTROL_DT:g} s")
    if count < 1 or start + count > STEPS_PER_EPISODE:
        raise ValueError("Pulse must fit inside the episode")
    return start, start + count


async def run_episode(
    env: DroneMotorHoverEnv,
    select_action: Callable[[np.ndarray], np.ndarray],
    csv_path: Path,
    seed: int,
    force_ned: tuple[float, float, float],
    pulse_start: int,
    pulse_end: int,
) -> dict:
    observation, reset_info = env.reset(seed=seed, reload_scene=True)
    actor, world = env.actor, env.world
    if actor is None or world is None:
        raise RuntimeError("ProjectAirSim actor or world missing after reset")
    start_ns = world.get_sim_time()
    active_force = ZERO_FORCE
    disturbed_steps = 0
    total_reward = 0.0
    telemetry_path = csv_path.with_name(f"telemetry_{csv_path.name.removeprefix('trajectory_')}")
    try:
        with (
            csv_path.open("x", encoding="utf-8", newline="") as trajectory_stream,
            telemetry_path.open("x", encoding="utf-8", newline="") as stream,
        ):
            trajectory_writer = csv.writer(trajectory_stream)
            trajectory_writer.writerow(TRAJECTORY_HEADER)
            trajectory_writer.writerow(trajectory_row(0.0, observation))
            writer = csv.writer(stream)
            writer.writerow(TELEMETRY_HEADER)
            writer.writerow([
                0, 0.0, *observation, *([None] * len(ROTOR_LABELS)),
                *reset_info["motor_signal"], *reset_info["motor_rpm"], *ZERO_FORCE,
                None, False, "",
            ])
            for index in range(STEPS_PER_EPISODE):
                target_force = force_ned if pulse_start <= index < pulse_end else ZERO_FORCE
                if target_force != active_force:
                    if actor.set_external_force(list(target_force)) is not True:
                        raise RuntimeError(f"ProjectAirSim rejected force {target_force}")
                    active_force = target_force

                action = select_action(observation)
                observation, reward, terminated, truncated, info = await env.step(action)
                disturbed_steps += active_force != ZERO_FORCE
                total_reward += float(reward)
                step = index + 1
                time_s = (world.get_sim_time() - start_ns) / NANOSECONDS_PER_SECOND
                trajectory_writer.writerow(trajectory_row(time_s, observation))
                writer.writerow([
                    step, time_s, *observation, *info["normalized_action"],
                    *info["motor_signal"], *info["motor_rpm"], *active_force, reward,
                    info["is_success"], info["termination_reason"],
                ])
                if terminated or truncated:
                    break
    finally:
        if active_force != ZERO_FORCE:
            if actor.set_external_force(list(ZERO_FORCE)) is not True:
                raise RuntimeError("ProjectAirSim failed to clear the external force")

    return {
        "seed": seed,
        "csv": csv_path.name,
        "telemetry_csv": telemetry_path.name,
        "steps": step,
        "sim_time_s": time_s,
        "disturbance_applied_steps": disturbed_steps,
        "reward": total_reward,
        "success": info["is_success"],
        "termination_reason": info["termination_reason"],
        "position_error_m": info["reward_terms"]["position_error_m"],
        "velocity_norm_mps": info["reward_terms"]["velocity_norm_mps"],
    }


def plot_trajectories(run_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(12, 8), layout="constrained")
    trajectory = fig.add_subplot(2, 2, 1, projection="3d")
    position = fig.add_subplot(2, 2, 2)
    attitude = fig.add_subplot(2, 2, 3, sharex=position)
    motors = fig.add_subplot(2, 2, 4, sharex=position)
    goal_n, goal_e, goal_d = report["goal_ned_m"]
    trajectory.scatter(goal_n, goal_e, -goal_d, marker="*", color="black", label="Goal")
    for episode in report["episodes"]:
        telemetry_csv = episode.get("telemetry_csv", episode["csv"])
        data = np.genfromtxt(run_dir / telemetry_csv, delimiter=",", names=True, dtype=None,
                             encoding="utf-8", ndmin=1)
        time = data["time_s"]
        flight, = trajectory.plot(data["x_m"], data["y_m"], -data["z_m"], label=f"Seed {episode['seed']}")
        color = flight.get_color()
        position.plot(time, data["distance_to_goal_m"], color=color)
        for axis, style in zip(("roll", "pitch", "yaw"), ("-", "--", ":")):
            attitude.plot(time, np.degrees(data[f"{axis}_rad"]), color=color, linestyle=style)
        signals = np.column_stack([data[f"signal_{rotor}"] for rotor in ROTOR_LABELS])
        motors.plot(time, signals.mean(axis=1), color=color)
        motors.fill_between(time, signals.min(axis=1), signals.max(axis=1), color=color, alpha=0.15)

    trajectory.set(xlabel="North (m)", ylabel="East (m)", zlabel="Altitude (m)", title="Trajectory")
    trajectory.legend()
    position.set(ylabel="Distance to goal (m)", title="Position error")
    attitude.set(ylabel="Angle (deg)", title="Roll (solid), pitch (dashed), yaw (dotted)")
    motors.set(ylabel="Motor signal", title="Motor signal mean and range")
    for axis in (position, attitude, motors):
        if any(report["force_ned_n"]):
            start_s, end_s = report["scheduled_pulse_s"]
            axis.axvspan(start_s, end_s, color="orange", alpha=0.18)
        axis.set(xlabel="Simulation time (s)")
        axis.grid(alpha=0.3)
    fig.savefig(run_dir / "trajectory.png", dpi=150)
    plt.close(fig)


async def main(
    *,
    default_model_path: Path = DEFAULT_MODEL_PATH,
    default_save_dir: Path = Path("control_results") / "motor_disturbance",
    environment_type: type[DroneMotorHoverEnv] = DroneMotorHoverEnv,
) -> None:
    parser = argparse.ArgumentParser(description="Apply a timed NED force to a four-motor PPO policy in ProjectAirSim")
    parser.add_argument("--model", "--checkpoint", type=Path, default=default_model_path)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-n", type=float, nargs=3, default=(0.0, 0.0, 8.86),
                        metavar=("NORTH", "EAST", "DOWN"),
                        help="Force in newtons in world NED, positive Down (default: %(default)s)")
    parser.add_argument("--disturbance-start", type=float, default=4.5, help="Simulation seconds after reset")
    parser.add_argument("--disturbance-duration", type=float, default=0.1, help="Pulse duration in seconds")
    parser.add_argument("--save-dir", type=Path, default=default_save_dir)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--check-model", action="store_true", help="Load the model without connecting to ProjectAirSim")
    args = parser.parse_args()

    if args.episodes <= 0 or args.seed < 0:
        parser.error("episodes must be positive and seed must be non-negative")
    if not all(math.isfinite(component) for component in args.force_n):
        parser.error("force components must be finite")
    try:
        pulse_start, pulse_end = pulse_steps(args.disturbance_start, args.disturbance_duration)
        metadata = validate_resume_checkpoint(
            args.model, expected_reward_version=environment_type.REWARD_VERSION,
            allow_legacy_reward=True,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    from drone_control.action_spaces.motor_residual.evaluate import (
        deterministic_action,
        make_agent,
        write_report,
    )

    agent = make_agent()
    agent.load(str(args.model))

    def select_action(observation: np.ndarray) -> np.ndarray:
        return deterministic_action(agent, observation)

    if args.check_model:
        action = select_action(np.zeros(STATE_DIM, dtype=np.float32))
        print(f"Checkpoint loaded: {args.model}")
        print(f"Deterministic action [FL, FR, RL, RR] at zero observation: {action.tolist()}")
        return

    force_ned = tuple(args.force_n)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = args.save_dir / stamp
    run_dir.mkdir(parents=True, exist_ok=False)
    takeoff = next(stage for stage in default_motor_curriculum() if stage.name == "takeoff")
    curriculum = MotorCurriculum(stages=(takeoff,), seed=args.seed)
    env = environment_type(dt=CONTROL_DT, task_contract=MOTOR_TASK_CONTRACT,
                           curriculum=curriculum, connect=False)
    report = {
        "checkpoint": str(args.model.resolve()),
        "checkpoint_source_id": metadata.get("source_id"),
        "reward_version": environment_type.REWARD_VERSION,
        "training_reward_version": metadata.get("reward_version"),
        "stage": takeoff.name,
        "goal_ned_m": list(MOTOR_TASK_CONTRACT.goal_position_m),
        "control_dt_s": CONTROL_DT,
        "actuator_order": list(ACTUATOR_ORDER),
        "force_ned_n": list(force_ned),
        "scheduled_pulse_s": [pulse_start * CONTROL_DT, pulse_end * CONTROL_DT],
        "episodes_requested": args.episodes,
        "episodes": [],
    }
    try:
        for index in range(args.episodes):
            result = await run_episode(env, select_action, run_dir / f"trajectory_ep{index + 1:03d}.csv",
                                       args.seed + index, force_ned, pulse_start, pulse_end)
            report["episodes"].append(result)
            print(f"Episode {index + 1}/{args.episodes}: steps={result['steps']}, "
                  f"pulse_steps={result['disturbance_applied_steps']}, "
                  f"reason={result['termination_reason']}, reward={result['reward']:.3f}", flush=True)
    finally:
        try:
            env.close()
        finally:
            write_report(report, run_dir / "summary.json")

    if not args.no_plot:
        # Isolate the plotting runtime from PyTorch's OpenMP runtime on Windows.
        subprocess.run([
            sys.executable, "-c",
            "from pathlib import Path; import sys; "
            "from drone_control.action_spaces.motor_residual.control_disturbance import plot_trajectories; "
            "plot_trajectories(Path(sys.argv[1]))",
            str(run_dir.resolve()),
        ], check=True)
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    asyncio.run(main())
