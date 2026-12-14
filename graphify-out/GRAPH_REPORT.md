# Graph Report - quad_Tiep_can_va_giucanbang_PPO - Copy  (2026-12-14)

## Corpus Check
- 153 files · ~145,448 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 137 file(s) not represented in the graph (top: .csv 87, .pth 29, .urdf 7)
- WARNING: 137 of 414 files seen (33%) have no supported extractor and are missing from this graph entirely. It may look complete while representing only part of the codebase.

## Summary
- 1390 nodes · 3104 edges · 193 communities (43 shown, 150 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 220 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `35449af4`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- test_motor_transfer.py
- DroneHoveringEnv
- Calibrate Py
- analyze_motor_training.py
- json
- Logger
- Matplotlib_Pyplot Module
- BetaAviary
- argparse
- MotorTransferTests
- motor_residual/control_disturbance.py
- NeuronVisualizer
- velocity_ned/train.py
- TestMotorReward
- ActorCritic
- ProjectAirSimMotorHoverAviary
- with_disturbance/phantichketqua_goc.py
- evaluate_balance.py
- BaseControl
- DroneMotorHoverEnv
- DroneModel
- CtrlAviary
- Test Motor Action Mapping
- math
- CTBRControl
- Test_Env Py
- .step
- PPO
- legacy/phantichketqua_goc.py
- MOTOR_TRAIN_ACTION_SPACE.md
- MotorCurriculum
- monitoring.py
- train_short_episode.py
- motor_residual/train.py
- Project Agent Instructions
- BaseAviary
- compute_gae
- Ppo Actor Critic
- control_mavsdk.py
- velocity_ned/control_disturbance.py
- Box
- test_ppo_action_bounds.py
- Residual Motor Action Space
- without_disturbance/phantichketqua_goc.py
- without_disturbance/phantichketqua_vitri.py
- pandas
- Ppo Quadcopter Hover Project
- asyncio
- Two 64 Neuron Tanh Hidden
- Post Collision Balance Evaluation
- pathlib
- Three Dimensional Ned Velocity Action
- Betaflight Sitl 4 5 Configuration
- TestPPOActionBoundsSourceContract
- train
- TestPPOConfigurations
- Push East Recovery Curves
- Strong Push Recovery Curves
- Preserve Historical Experiment Artifacts For
- Late Altitude Divergence Under Disturbance
- Bounded Hover Tracking Under Disturbance
- Persistent Position Offsets
- Stable Altitude With Small Lateral
- Ppo Quadcopter Configuration Assessment
- Direct Four Actuator Reinforcement Learning
- Ppo Configuration Reference
- Build_Project Sh
- Clone_Bfs Sh
- Ffmpeg_Png2Mp4 Sh
- Multi Drone Helix Simulation Demo
- Py Bullet Grid Environment
- DroneModel
- with_disturbance/phantichketqua_vitri.py
- Likely Attitude Instability
- 4 R Disturbed Position Analysis
- 4 R Disturbed Flight Analysis
- Descent With Small Lateral And
- Descent With Bounded Lateral And
- Descent With Positive Yaw Drift
- Altitude Goal Tracking With Transient
- Altitude Goal Tracking With Repeated
- Altitude Goal Tracking With Multiple
- Repeatable Hover Response Across Episodes
- Undisturbed 4 R Attitude Analysis
- Undisturbed 4 R Episode 3
- Undisturbed 4 R Episode 6
- Undisturbed 4 R Episode 9
- Disturbed Episode Position Analysis
- Position And Attitude Response Metrics
- Actor Network Activations
- Actor Network Weight Distributions Across
- Actor Weight Heatmaps
- Diagonal Push Recovery Trials With
- Push Down Recovery Evaluation
- North Push Recovery Trials With
- Push South Recovery Evaluation
- Upward Push Recovery Trials With
- Push West Recovery Evaluation
- Ppo 3 R Disturbed Roll
- Noisy Ppo 3 R Trajectory
- Ppo 4 R Disturbed Roll
- Noisy Ppo 4 R Trajectory
- Ppo 3 R No Disturbance
- Noise Free Ppo 3 R
- Ppo 4 R No Disturbance
- Noise Free Ppo 4 R
- Drone Hovering Environment Explanation
- Project Usage Guide
- Motor Level Control Implementation Plan
- Ppo With Mavsdk Guide
- Multi Drone Helix Simulation State
- Multi Agent Drone Simulation Animation
- Gym Pybullet Drones Package Description
- Hover Training Reward Learning Curve
- Gym Pybullet Drones
- Ten Disturbed 4 R Episode
- Noisy 4 R Position Analysis
- Disturbed 4 R Episode 2
- Noisy 4 R Episode Overlay
- Disturbed 4 R Episode 1
- Noisy 4 R Trajectory Episode
- Disturbed 4 R Episode 4
- Trajectory_Ep005_Plot Noisy 4 R Trajectory
- Disturbed 4 R Episode 7
- Trajectory_Ep008_Plot Noisy 4 R Trajectory
- Disturbed 4 R Episode 10
- Noisy 4 R Raw Trajectory
- Disturbed 4 R Episode 3
- Trajectory_Ep004 Noisy 4 R Raw
- Disturbed 4 R Episode 6
- Trajectory_Ep007 Noisy 4 R Raw
- Disturbed 4 R Episode 9
- Trajectory_Ep010 Noisy 4 R Raw
- Ten No Disturbance 4 R
- Noise Free 4 R Position
- No Disturbance 4 R Episode
- Noise Free 4 R Trajectory
- Trajectory_Ep004 No Disturbance 4 R
- Trajectory_Ep005 Noise Free 4 R
- Trajectory_Ep007 No Disturbance 4 R
- Trajectory_Ep008 Noise Free 4 R
- Trajectory_Ep010 No Disturbance 4 R
- Noisy Position Analysis
- Disturbed Trajectory Attitude Rmse Peaks
- Noisy Attitude Analysis Episode 2
- _load_traj_csv
- _normalize_action_bound
- ProjectAirSimMotorHover3RAviary
- test_train_hover.py
- motor_train.py

## God Nodes (most connected - your core abstractions)
1. `DroneMotorHoverEnv` - 57 edges
2. `BaseAviary` - 47 edges
3. `DroneModel` - 41 edges
4. `MotorCurriculum` - 41 edges
5. `PPO` - 37 edges
6. `DroneHoveringEnv` - 34 edges
7. `Physics` - 33 edges
8. `ProjectAirSimMotorHoverAviary` - 32 edges
9. `ActionType` - 26 edges
10. `ObservationType` - 26 edges

## Surprising Connections (you probably didn't know these)
- `Tanh-squashed Gaussian motor policy` --references--> `ActorCritic`  [EXTRACTED]
  drone-control-using-reinforcement-learning/docs/configurations/motor/MOTOR_TRAIN_ACTION_SPACE.md → drone_control/algorithms/ppo.py
- `Motor checkpoint and ProjectAirSim transfer contract` --references--> `DroneMotorHoverEnv`  [EXTRACTED]
  drone-control-using-reinforcement-learning/docs/configurations/motor/MOTOR_TRAIN_ACTION_SPACE.md → drone_control/action_spaces/motor_residual/env.py
- `NeuronVisualizer` --uses--> `ActorCritic`  [INFERRED]
  tools/visualization/visualize_neuron.py → drone_control/algorithms/ppo.py
- `TestActorCriticActionBounds` --uses--> `PPO`  [INFERRED]
  tests/common/test_ppo_action_bounds.py → drone_control/algorithms/ppo.py
- `TestMotorActionMapping` --uses--> `DroneMotorHoverEnv`  [INFERRED]
  tests/action_spaces/motor_residual/test_env.py → drone_control/action_spaces/motor_residual/env.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Residual Motor Training Pipeline** — drone_control_action_spaces_motor_residual_readme_hover_centered_mapping, drone_control_action_spaces_motor_residual_readme_motor_curriculum, drone_control_action_spaces_motor_residual_readme_checkpoint_metadata, drone_control_action_spaces_motor_residual_readme_training_monitor [EXTRACTED 1.00]
- **Shared PPO Across Action Spaces** — readme_ned_velocity_action_space, readme_residual_motor_action_space, readme_shared_ppo_implementation [EXTRACTED 1.00]

## Communities (193 total, 150 thin omitted)

### Community 0 - "test_motor_transfer.py"
Cohesion: 0.14
Nodes (5): should_record_episode(), action_to_signal(), load_motor_calibration(), ned_to_pybullet(), pybullet_to_ned()

### Community 1 - "DroneHoveringEnv"
Cohesion: 0.08
Nodes (7): DroneHoveringEnv, DroneHoveringEnv, SuccessStatus, SuccessTracker, TaskContract, TestSuccessTracker, TestTaskContract

### Community 2 - "Calibrate Py"
Cohesion: 0.06
Nodes (33): binary_search_hover(), build_output(), CalibrationSettings, choose_best_trial(), equal_motor_command(), execute_calibration(), extract_z(), get_robot_metadata() (+25 more)

### Community 3 - "analyze_motor_training.py"
Cohesion: 0.19
Nodes (14): TestAnalyzeMotorTraining, build_report(), _correlation(), _float(), _fmt(), load_training_csv(), main(), _mean() (+6 more)

### Community 4 - "json"
Cohesion: 0.18
Nodes (7): aggregate_metrics(), build_evaluation_manifest(), EpisodeMetrics, EvaluationScenario, TestEvaluationProtocol, main(), parse_args()

### Community 6 - "Logger"
Cohesion: 0.18
Nodes (9): run(), run(), run(), run(), Logger, test_downwash(), test_learn(), test_pid() (+1 more)

### Community 7 - "Matplotlib_Pyplot Module"
Cohesion: 0.18
Nodes (10): _ensure_dir(), main(), parse_args(), plot_balance_summary(), plot_balance_trajectory(), plot_compare_folders(), plot_training_log(), plot_trajectories_folder() (+2 more)

### Community 9 - "argparse"
Cohesion: 0.12
Nodes (8): _save_csv(), _save_csv(), str2bool(), sync(), PPO, test(), test(), train()

### Community 11 - "MotorTransferTests"
Cohesion: 0.11
Nodes (5): evaluate(), deterministic_action(), make_agent(), summarize_motor_logs(), MotorTransferTests

### Community 12 - "motor_residual/control_disturbance.py"
Cohesion: 0.12
Nodes (15): main(), select_action(), plot_trajectories(), pulse_steps(), run_episode(), trajectory_row(), default_output_path(), deterministic_action() (+7 more)

### Community 13 - "NeuronVisualizer"
Cohesion: 0.13
Nodes (3): main(), NeuronVisualizer, hook_fn()

### Community 14 - "velocity_ned/train.py"
Cohesion: 0.23
Nodes (7): main(), parse_args(), _plot_training_results(), _plot_trajectory(), _smooth(), test(), train()

### Community 18 - "with_disturbance/phantichketqua_goc.py"
Cohesion: 0.11
Nodes (7): compute_peak(), compute_recovery(), compute_time_in_band(), _mark_peak(), _shade_band(), _vline_collision(), _vline_settled()

### Community 20 - "evaluate_balance.py"
Cohesion: 0.18
Nodes (9): evaluate(), parse_args(), _plot_recovery_curves(), _plot_summary(), _print_table(), _run_trial(), _save_results_csv(), _save_trajectory_csv() (+1 more)

### Community 22 - "DroneMotorHoverEnv"
Cohesion: 0.19
Nodes (3): DroneMotorHoverEnv, Env, load_motor_calibration()

### Community 24 - "DroneModel"
Cohesion: 0.08
Nodes (5): DSLPIDControl, VelocityAviary, DroneModel, ImageType, Physics

### Community 28 - "math"
Cohesion: 0.12
Nodes (8): motor_signal_from_action(), default_motor_curriculum(), EpisodeConditions, ppo_4r_terms(), RewardConfig, make_training_curriculum(), main(), make_training_curriculum()

### Community 33 - "legacy/phantichketqua_goc.py"
Cohesion: 0.18
Nodes (4): compute_peak(), compute_time_in_band(), _mark_peak(), _shade_band()

### Community 34 - "MOTOR_TRAIN_ACTION_SPACE.md"
Cohesion: 0.16
Nodes (8): 4D motor action contract [FL, FR, RL, RR], Motor exploration schedule, Action delay and first-order motor RPM lag, Requested action, applied action, motor signal and RPM diagnostics, Hover-centered motor signal and RPM mapping, Rotor thrust and yaw reaction torque, Tanh-squashed Gaussian motor policy, Motor checkpoint and ProjectAirSim transfer contract

### Community 35 - "MotorCurriculum"
Cohesion: 0.16
Nodes (5): CurriculumMetrics, CurriculumStage, CurriculumWindow, MotorCurriculum, TestMotorCurriculum

### Community 37 - "monitoring.py"
Cohesion: 0.14
Nodes (6): _format_duration(), _mean(), _optional_float(), TrainingMonitor, FakeClock, TestTrainingMonitor

### Community 38 - "train_short_episode.py"
Cohesion: 0.23
Nodes (7): main(), parse_args(), _plot_training_results(), _plot_trajectory_episode(), _smooth(), test(), train()

### Community 39 - "motor_residual/train.py"
Cohesion: 0.16
Nodes (10): build_checkpoint_metadata(), make_run_id(), metadata_path_for(), save_checkpoint_with_metadata(), source_fingerprint(), train(), validate_resume_checkpoint(), FakeAgent (+2 more)

### Community 40 - "Project Agent Instructions"
Cohesion: 0.25
Nodes (7): Graphify-first Codebase Workflow, Action-space-oriented Project Architecture, Project Agent Instructions, 3D NED Velocity Action Space, Quadrotor Control with PPO, 4D Residual Motor Action Space, Shared PPO Implementation

### Community 44 - "control_mavsdk.py"
Cohesion: 0.18
Nodes (3): get_observation(), run(), save_trajectory()

### Community 45 - "velocity_ned/control_disturbance.py"
Cohesion: 0.13
Nodes (6): parse_args(), _plot_trajectory(), run_control(), parse_args(), _plot_trajectory(), run_control()

### Community 48 - "Residual Motor Action Space"
Cohesion: 0.33
Nodes (5): Motor Checkpoint Metadata, Hover-centered Residual-to-motor Mapping, Motor Training Curriculum and Domain Randomization, Residual Motor Action Space, Motor Training Monitor Artifacts

### Community 49 - "without_disturbance/phantichketqua_goc.py"
Cohesion: 0.18
Nodes (4): compute_peak(), compute_time_in_band(), _mark_peak(), _shade_band()

### Community 52 - "without_disturbance/phantichketqua_vitri.py"
Cohesion: 0.22
Nodes (3): compute_time_in_band(), _shade_band(), _vline_pos()

### Community 53 - "pandas"
Cohesion: 0.14
Nodes (4): _vline_pos(), _vline(), _vline_ang(), _vline_pos()

### Community 54 - "Ppo Quadcopter Hover Project"
Cohesion: 0.33
Nodes (4): PPO Fly-through-gate Task, gym-pybullet-drones Environment, PPO Quadcopter Hover Project, PPO-PyTorch Algorithm

### Community 55 - "asyncio"
Cohesion: 0.27
Nodes (4): get_observation(), monitor(), print_diagnostics(), run()

### Community 56 - "Two 64 Neuron Tanh Hidden"
Cohesion: 0.50
Nodes (4): Actor Network Architecture, Two 64-neuron Tanh Hidden Layers, 13-neuron Input State, 3-neuron Action Output

### Community 57 - "Post Collision Balance Evaluation"
Cohesion: 0.50
Nodes (4): Eight Disturbance Configurations, 0.3 m Position Error Threshold, Post-collision Balance Evaluation, Low Survival Across Disturbances

### Community 59 - "Three Dimensional Ned Velocity Action"
Cohesion: 0.50
Nodes (3): Three-dimensional NED velocity action space, Velocity policy training deployment and disturbance evaluation modules, NED velocity policy bounds [-1.5, 1.5]^3 m/s

### Community 60 - "Betaflight Sitl 4 5 Configuration"
Cohesion: 0.50
Nodes (4): Betaflight SITL 4.5 configuration, Betaflight pitch roll yaw PID profile, PWM motor protocol, Betaflight RC rate profile

### Community 62 - "train"
Cohesion: 0.38
Nodes (7): build_checkpoint_metadata(), metadata_path_for(), save_checkpoint_with_metadata(), train(), validate_checkpoint(), validate_resume_checkpoint(), verify_checkpoint()

### Community 64 - "Push East Recovery Curves"
Cohesion: 0.67
Nodes (3): Bounded Roll and Pitch Response, Large Post-impact Position Error, Push-east Recovery Curves

### Community 65 - "Strong Push Recovery Curves"
Cohesion: 0.67
Nodes (3): Strong Roll and Pitch Excursion, Severe Post-impact Position Error, Strong-push Recovery Curves

### Community 84 - "DroneModel"
Cohesion: 0.09
Nodes (7): BaseRLAviary, FlyThruGateAvitary, HoverAviary, MultiHoverAviary, ActionType, ObservationType, train()

### Community 85 - "with_disturbance/phantichketqua_vitri.py"
Cohesion: 0.25
Nodes (3): _vline_collision(), _vline_pos(), _vline_settled()

### Community 178 - "_load_traj_csv"
Cohesion: 0.33
Nodes (3): _load_traj_csv(), _load_folder(), _smooth()

### Community 187 - "ProjectAirSimMotorHover3RAviary"
Cohesion: 0.22
Nodes (5): main(), parse_args(), ProjectAirSimMotorHover3RAviary, main(), parse_args()

## Knowledge Gaps
- **125 isolated node(s):** `gym-pybullet-drones`, `Low-level Autonomous Control and Tracking of Quadrotor Using Reinforcement Learning`, `Altitude Goal Tracking with Multiple Disturbance Dips`, `Disturbed 4R Episode 8 Hover Trajectory`, `Repeatable Hover Response Across Episodes` (+120 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 559 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **150 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `BaseAviary` connect `BaseAviary` to `test_motor_transfer.py`, `CtrlAviary`, `BetaAviary`, `_Get Drone State Vector`, `._housekeeping`, `.close`, `._exportImage`, `.reset`, `.step`, `DroneModel`, `DroneModel`, `._preprocessAction`?**
  _High betweenness centrality (0.076) - this node is a cross-community bridge._
- **Are the 6 inferred relationships involving `DroneMotorHoverEnv` (e.g. with `build_checkpoint_metadata()` and `validate_resume_checkpoint()`) actually correct?**
  _`DroneMotorHoverEnv` has 6 INFERRED edges - model-reasoned connections that need verification._
- **What connects `gym-pybullet-drones`, `Low-level Autonomous Control and Tracking of Quadrotor Using Reinforcement Learning`, `Altitude Goal Tracking with Multiple Disturbance Dips` to the rest of the system?**
  _125 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `test_motor_transfer.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1437908496732026 - nodes in this community are weakly interconnected._
- **Why does `DroneMotorHoverEnv` connect `DroneMotorHoverEnv` to `MOTOR_TRAIN_ACTION_SPACE.md`, `MotorCurriculum`, `motor_residual/train.py`, `motor_residual/control_disturbance.py`, `TestMotorReward`, `.calculate_reward`, `.close`, `pathlib`, `Test Motor Action Mapping`, `math`, `Test_Env Py`, `.step`?**
  _High betweenness centrality (0.061) - this node is a cross-community bridge._
- **Should `DroneHoveringEnv` be split into smaller, more focused modules?**
  _Cohesion score 0.07541478129713423 - nodes in this community are weakly interconnected._
- **Why does `PPO` connect `PPO` to `train_short_episode.py`, `motor_residual/train.py`, `compute_gae`, `MotorTransferTests`, `motor_residual/control_disturbance.py`, `velocity_ned/control_disturbance.py`, `control_mavsdk.py`, `velocity_ned/train.py`, `test_ppo_action_bounds.py`, `ActorCritic`, `evaluate_balance.py`, `_normalize_action_bound`, `TestPPOConfigurations`, `motor_train.py`?**
  _High betweenness centrality (0.044) - this node is a cross-community bridge._