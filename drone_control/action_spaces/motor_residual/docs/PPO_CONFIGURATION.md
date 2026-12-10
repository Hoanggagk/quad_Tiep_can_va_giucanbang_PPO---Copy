# Cấu hình PPO của `motor_residual/train.py`

## 1. Phạm vi và nguồn cấu hình

Profile này huấn luyện một policy PPO điều khiển trực tiếp bốn rotor của
`Drone1` trong ProjectAirSim để bay đến điểm đặt và giữ hover. Từ thư mục
gốc của repository, entry point sau kết nối simulator và bắt đầu huấn luyện.

```powershell
python -m drone_control.action_spaces.motor_residual.train
```

- Cấu hình PPO, vòng lặp training, checkpoint và logging nằm trong
  [`train.py`](../train.py).
- Observation, action và điều kiện kết thúc được triển khai trong
  [`env.py`](../env.py) và [`task_contract.py`](../../../task_contract.py).
- Ánh xạ lệnh rotor và công thức reward nằm trong
  [`action_mapping.py`](../action_mapping.py) và [`reward.py`](../reward.py).
- Kiến trúc Actor–Critic, GAE và bước tối ưu dùng chung nằm trong
  [`ppo.py`](../../../algorithms/ppo.py).
- Miền lấy mẫu, cách tổng hợp metric và điều kiện chuyển stage nằm trong
  [`curriculum.py`](../curriculum.py). `make_training_curriculum()` trong
  trainer đặt các ngưỡng của profile này.

## 2. Bảng cấu hình nhanh

| Nhóm | Tham số | Giá trị hiện tại |
| --- | --- | ---: |
| Kích thước | `STATE_DIM` / `ACTION_DIM` | 13 / 4 |
| Policy | `POLICY_DISTRIBUTION` | `mean_tanh_gaussian` |
| Policy | `ACTION_CORRELATION` | 0,20 |
| Exploration | `ACTION_STD_INIT` | 0,60 |
| Exploration | `ACTION_STD_DECAY_RATE` / `ACTION_STD_DECAY_FREQ_TIMESTEPS` | 0,10 / 250.000 timestep |
| Exploration | `MIN_ACTION_STD` | 0,10 |
| PPO | `GAMMA` | 0,995 |
| PPO | `GAE_LAMBDA` | 0,975 |
| PPO | `EPS_CLIP` | 0,20 |
| PPO | `K_EPOCHS` | 80 epoch mỗi update |
| PPO | `TARGET_KL` | `None` |
| Optimizer | Adam, `LR_ACTOR` / `LR_CRITIC` | `3e-4` / `3e-4` |
| Training | `UPDATE_TIMESTEP` | 2.000 timestep |
| Training | `MAX_TRAINING_TIMESTEPS` | 1.000.000 timestep |
| Training | `STEPS_PER_EPISODE` | 750 bước = 15 giây mô phỏng |
| Checkpoint | `SAVE_MODEL_FREQ` | 100.000 timestep |
| Mô phỏng | `CONTROL_FREQUENCY_HZ` / `CONTROL_DT` | 50 Hz / 0,02 s |
| Scene | Bước clock của ProjectAirSim | 5 ms |
| Thiết bị | PyTorch | CUDA nếu khả dụng, CPU trong trường hợp còn lại |

Mỗi timestep là một transition điều khiển. ProjectAirSim được yêu cầu
tiến 20 ms sau khi áp lệnh motor. Vì vậy 2.000 timestep tương ứng 40 giây
mô phỏng, tính theo các bước điều khiển. Bước clock 5 ms thuộc cấu hình
scene. [`scene_basic_drone_motor.jsonc`](../../../../sim_config/scene_basic_drone_motor.jsonc)

| Tham số CLI của trainer | Mặc định | Vai trò |
| --- | --- | --- |
| `--max-timesteps` | `1000000` | Ngân sách transition của lượt chạy |
| `--seed` | `None` | Seed NumPy và Torch, đồng thời đặt seed episode bằng `seed + episode` khi được cung cấp |
| `--resume` | `None` | Đường dẫn checkpoint `.pth` có sidecar tương thích |
| `--monitor-every` | `10` | Chu kỳ in tóm tắt theo episode |
| `--monitor-window` | `20` | Kích thước cửa sổ thống kê monitor |
| `--quiet-monitor` | Tắt | Khi bật, giảm output console của monitor và vẫn ghi CSV, JSON |

Các siêu tham số PPO và chu kỳ điều khiển lấy từ mã. `--max-timesteps`
thay đổi ngân sách của lượt chạy. Các tùy chọn monitor chỉ điều chỉnh hiển thị
và thống kê theo dõi.

## 3. Kiến trúc Actor–Critic

```text
Observation 13D → Identity
  ├─ Actor:  Linear(13,64) → Tanh → Linear(64,64) → Tanh → Linear(64,4) → Tanh
  └─ Critic: Linear(13,64) → Tanh → Linear(64,64) → Tanh → Linear(64,1)
```

Actor có 5.316 tham số. Critic có 5.121 tham số. Cả hai dùng observation
`float32` trực tiếp, với `state_norm = nn.Identity()`. Lớp Linear cuối
của Actor khởi tạo trọng số và bias bằng 0, nên mean ban đầu của bốn action
bằng 0. Critic xuất một giá trị thực `V(s)`.

Trong huấn luyện, `policy_old` lấy mẫu từ Gaussian đa biến. Trainer clip
mẫu trước khi đưa vào environment. PPO lưu mẫu thô và tính log-probability
trên mẫu đó. Trong đánh giá, Actor trả trực tiếp mean `mu(s)`.

```text
a_raw       ~ Normal_4(mu(s), Sigma)
a_requested = clip(a_raw, -1.0, 1.0)
Sigma_ii    = sigma^2
Sigma_ij    = 0.20 * sigma^2, voi i != j
```

Độ lệch chuẩn `sigma` do lịch exploration đặt. Adam cập nhật trọng số
và bias của Actor và Critic. `policy_old` đồng bộ trọng số với `policy`
lúc khởi tạo, sau mỗi lần update và khi nạp checkpoint.
[Mạng Actor–Critic](ACTOR_CRITIC.md)

## 4. Không gian trạng thái 13D

```text
s_t = [x, y, z, roll, pitch, yaw, vx, vy, vz,
       roll_rate, pitch_rate, yaw_rate, distance_to_goal]
```

| Chỉ số | Thành phần | Đơn vị |
| ---: | --- | --- |
| 0–2 | Vị trí tuyệt đối `[x, y, z]` trong NED | m |
| 3–5 | Góc Euler roll, pitch, yaw chuyển từ quaternion | rad |
| 6–8 | Vận tốc tịnh tiến `[vx, vy, vz]` trong NED | m/s |
| 9–11 | Tốc độ thay đổi ba góc Euler ước lượng từ pose | rad/s |
| 12 | Khoảng cách Euclid 3D tới đích | m |

Observation schema 3 khai báo `Box(-inf, inf, shape=(13,), dtype=np.float32)`.
Mục tiêu mặc định là `[0, 0, -2]` m trong NED. Môi trường ước lượng
vận tốc từ chênh lệch pose và timestamp của ProjectAirSim. Ở
`robust_takeoff`, nhiễu Gaussian được cộng vào toàn bộ 13 kênh.
[Không gian trạng thái](STATE_SPACE.md)

## 5. Không gian hành động và mapping motor

| Thuộc tính | Giá trị |
| --- | --- |
| Miền và thứ tự | `[-1, 1]^4`, theo `[FL, FR, RL, RR]` |
| Actuator ID | `Prop_FL_actuator`, `Prop_FR_actuator`, `Prop_RL_actuator`, `Prop_RR_actuator` |
| Mapping | `hover_centered_symmetric_signal_residual`, version 5 |
| Hiệu chuẩn danh định | `hover_control_signal = 0.640625`, `max_rpm = 6396.667`, `hover_rpm ≈ 5119.831688` |
| Action bằng 0 | Rotor nhận tín hiệu hover hiệu dụng |

```text
h                = hover_control_signal + hover_signal_bias
signal_i         = h + 0.05 * a_applied_i
equivalent_rpm_i = max_rpm * sqrt(signal_i)
```

Ở điều kiện danh định, tín hiệu nằm trong `[0.590625, 0.690625]`.
`robust_takeoff` có hover bias và trễ một bước điều khiển, nên mapping dùng
action sau hàng đợi. Environment gửi tín hiệu chuẩn hóa theo ID actuator.
RPM trong `info` là giá trị quy đổi từ tín hiệu. Cấu hình rotor danh định
dùng `smoothing-tc = 0.005 s`, được nhân theo hệ số của episode ở stage
robust. [Không gian hành động](ACTION_SPACE.md) và
[hiệu chuẩn motor](../../../../config/motor_control.json)

## 6. PPO update và GAE

Mỗi transition lưu observation hiện tại, action Gaussian thô, log-probability,
value của `policy_old`, reward, next value và hai cờ kết thúc. Trainer
cập nhật sau mỗi 2.000 timestep. Mỗi epoch dùng toàn bộ rollout cho một
bước Adam. Rollout có thể chứa nhiều episode hoặc kết thúc giữa episode.

```text
b_t     = terminated_t or truncated_t
delta_t = r_t + gamma * (1 - terminated_t) * V_old(s_next) - V_old(s_t)
A_t     = delta_t + gamma * lambda * (1 - b_t) * A_(t+1)
R_t     = A_t + V_old(s_t)
```

Khi `terminated=True`, next value bằng 0. Truncation do timeout hoặc chạm
ngân sách vẫn bootstrap từ observation kế tiếp nếu chưa terminal. Cả hai
cờ chặn đệ quy GAE qua ranh giới episode. Actor dùng advantage chuẩn hóa
trên rollout với độ lệch chuẩn `unbiased=False` và `1e-8` trong mẫu số.
Critic dùng trực tiếp target `R_t`.

```text
ratio      = exp(log_pi_new - log_pi_old)
policy_loss = -mean(min(ratio * A_norm, clip(ratio, 0.8, 1.2) * A_norm))
total_loss  = policy_loss + 0.5 * MSE(V_new, R) - 0.01 * entropy_gaussian
```

`target_kl = None` cho phép chạy đủ 80 epoch và ghi approximate KL để
theo dõi. Sau update, PPO đồng bộ `policy_old` và xóa buffer. Trainer
gọi update theo bội số của 2.000. Khi ngân sách tùy chỉnh kết thúc giữa
hai mốc, checkpoint cuối lưu trọng số từ lần update gần nhất.

## 7. Lịch exploration

| Timestep | `action_std` sau lần giảm ở mốc đó |
| ---: | ---: |
| 0 | 0,60 |
| 250.000 | 0,50 |
| 500.000 | 0,40 |
| 750.000 | 0,30 |
| 1.000.000 | 0,20 |
| 1.250.000 | 0,10 |

Trainer giảm 0,10 mỗi 250.000 timestep, chặn dưới tại 0,10 và cập nhật
cả hai bản policy. Mốc 1.250.000 cần ngân sách lớn hơn mặc định.
Nếu mốc giảm trùng mốc PPO update, trainer cập nhật PPO trước.
[Exploration và log-probability](ACTOR_CRITIC.md#3-actor-và-phân-phối-action)

## 8. Reward version 8 (PPO-4R)

Với `d_t` là khoảng cách vật lý đến đích, reward mỗi bước là tổng bốn hạng
sau. Các góc dùng radian.

| Thành phần | Công thức mỗi bước |
| --- | --- |
| Position | `max(0, 1 - d_t / 0.50)` |
| Approach | `2.0 * (d_previous - d_t)` |
| Survival | `0.10` khi chưa crash, bằng `0` nếu crash |
| Attitude | `-0.15 * (abs(roll) + abs(pitch) + abs(yaw_error))` |

`yaw_error` là `yaw - yaw_target` sau khi wrap về `[-π, π]`.
Khoảng cách trước bước đầu lấy từ pose sau reset. Reward tính từ trạng
thái vật lý trước nhiễu quan sát, áp dụng trực tiếp ở mỗi bước 20 ms.

Success chính thức cần giữ đồng thời khoảng cách `< 0.20 m`, norm vận
tốc tịnh tiến `< 0.20 m/s`, norm roll/pitch `< 10°`, norm tốc độ
thay đổi góc Euler `< 15°/s` và sai số yaw `< 15°` trong 2 giây
liên tục. Episode kết thúc sớm khi success hoặc crash. Giới hạn crash
gồm collision, trị tuyệt đối roll hoặc pitch `> 70°`, `z > -0.20 m`,
khoảng cách `> 5 m` hoặc norm vận tốc tịnh tiến `> 5 m/s`.
Timeout tại 750 bước được xử lý bằng truncation nếu chưa terminal.
[Hàm phần thưởng](REWARD_FUNCTION.md)

## 9. Curriculum

| Stage | Điều kiện khởi tạo và randomization chính |
| --- | --- |
| `0 · takeoff` | Bắt đầu tại `[0, 0, -0.50]` m, điều kiện cố định |
| `1 · short_reaching` | `x,y ±0.10 m`, `z = -1.50 m`, roll/pitch ±3°, vận tốc ±0,05 m/s mỗi trục |
| `2 · attitude_hover` | Bắt đầu ngay tại đích `[0, 0, -2]` m |
| `3 · robust_takeoff` | `x,y ±0.10 m`, `z ∈ [-0.60,-0.40] m`, roll/pitch ±5°, vận tốc ±0,10 m/s mỗi trục, lực ngoài ±0,50 N mỗi trục, mass/thrust scale 0,95–1,05, motor time constant scale 0,90–1,10, nhiễu quan sát 0,005, trễ một bước và hover bias ±0,015 |

Trainer xét chuyển stage sau ít nhất 10 episode đã ghi, với survival ≥ 80%,
success ≥ 70%, attitude RMSE roll/pitch ≤ 15° và position RMSE ≤ 1,10 m ở
`takeoff` hoặc ≤ 0,35 m ở các stage khác. Position RMSE dùng kênh khoảng
cách trong observation. Attitude RMSE dùng norm roll/pitch. Mỗi episode có
trọng số bằng nhau khi tổng hợp MSE của stage.

Riêng khi huấn luyện `takeoff`, curriculum dùng tracker giữ khoảng cách
`< 0.20 m`, norm roll/pitch `< 10°` và sai số yaw `< 30°` trong 2 giây.
Tracker chính thức ở mục 8 vẫn quyết định kết thúc success. Khi chuyển
stage, curriculum xóa cửa sổ metric và PPO tiếp tục học trên cùng policy.
[Cấu hình curriculum](CURRICULUM.md)

## 10. Checkpoint, resume và artifact

```text
log_dir/hover_motor/<run_id>/
  training.csv
  training_status.json

checkpoints_motor/<run_id>/
  episode_<episode>_step_<timestep>.pth
  episode_<episode>_step_<timestep>.pth.json
  final_episode_<episode>_step_<timestep>.pth
  final_episode_<episode>_step_<timestep>.pth.json
```

Mỗi lượt chạy tạo thư mục riêng và ghi checkpoint mới sau mỗi 100.000
timestep, đồng thời lưu checkpoint cuối run. File `.pth` chứa trọng số
`policy_old`. Sidecar schema 9 lưu định danh run, episode/timestep,
observation và action contract, cấu hình hover/RPM, reward version 8 và
hệ số reward, task contract, tần số điều khiển, `ppo_config`, stage và
danh sách cấu hình curriculum. `source_id` là SHA-256 tính trên nhóm
tệp trainer, environment, action mapping, curriculum, reward và PPO.

`--resume` kiểm tra schema, loại policy, kích thước và layout observation,
thứ tự actuator, tên/phiên bản mapping, distribution, giới hạn tín hiệu,
reward version và task contract version. Metadata như learning rate
và tần số điều khiển mô tả lượt đã lưu. Lượt resume dùng cấu hình hiện
hành để dựng optimizer và buffer mới, khởi tạo curriculum tại stage đã
lưu với cửa sổ metric rỗng, đặt lại bộ đếm và bắt đầu `action_std = 0.60`.
Trọng số được nạp vào cả hai bản policy.

Có thể kiểm tra metadata checkpoint ngoại tuyến từ thư mục gốc bằng hàm
mà trainer dùng khi resume.

```powershell
python -c 'import sys; from pathlib import Path; from drone_control.action_spaces.motor_residual.train import validate_resume_checkpoint; print(validate_resume_checkpoint(Path(sys.argv[1])))' "checkpoints_motor/<run_id>/<checkpoint>.pth"
```

Để đánh giá bằng action xác định trong ProjectAirSim, dùng lệnh sau.
Nếu bỏ `--stage`, evaluator lấy tên stage từ sidecar. Kết quả JSON ghi
theo episode trong `evaluation_results/` hoặc tại đường dẫn `--output`.

```powershell
python -m drone_control.action_spaces.motor_residual.evaluate --checkpoint "checkpoints_motor/<run_id>/<checkpoint>.pth" --stage short_reaching --episodes 20 --seed 42
```

## 11. Monitoring

`training.csv` ghi một dòng mỗi episode, gồm tổng reward chưa chiết khấu,
số bước, survival/success, lý do kết thúc, tiến độ giữ hover, stage, RMSE,
`action_std` và tỷ lệ action yêu cầu sát cận `action_near_bound_fraction`.
Các chỉ số PPO ở dòng này lấy từ lần update gần nhất, gồm policy/value
loss, entropy, KL xấp xỉ, clip fraction, explained variance, gradient norm
và số epoch đã chạy.

`training_status.json` là snapshot mới nhất và chứa nhóm `rolling`,
nhóm `ppo` cùng tiến độ, tốc độ và ETA. Mặc định monitor in tóm tắt mỗi
10 episode với cửa sổ 20 episode. `--quiet-monitor` tắt báo cáo console
của monitor. CSV và JSON vẫn được ghi. [`monitoring.py`](../monitoring.py)
