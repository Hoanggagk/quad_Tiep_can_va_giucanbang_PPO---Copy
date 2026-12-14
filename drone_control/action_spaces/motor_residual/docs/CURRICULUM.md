# Cấu hình curriculum của tác nhân trong train.py

## 1. Vai trò và phạm vi

`drone_control.action_spaces.motor_residual.train` huấn luyện một policy
PPO điều khiển bốn rotor trong ProjectAirSim để tiếp cận và giữ hover
tại điểm đặt. Curriculum lấy mẫu điều kiện cho từng episode và chuyển
stage khi kết quả tích lũy đạt đủ các ngưỡng. Cả bốn stage dùng cùng policy,
observation 13D, action 4D và reward v10.

| Thành phần | Vai trò |
| --- | --- |
| `CurriculumStage` | Miền lấy mẫu và ngưỡng chuyển của một stage |
| `EpisodeConditions` | Điều kiện đã lấy mẫu và nhãn stage cho một episode |
| `CurriculumWindow` | Tích lũy kết quả của các episode đã ghi trong stage hiện tại |
| `CurriculumMetrics` | Số episode, tỷ lệ sống sót, tỷ lệ thành công và hai RMSE |
| `MotorCurriculum` | Giữ stage hiện tại, lấy mẫu, ghi kết quả và xét chuyển stage |
| `DroneMotorHoverEnv` | Áp điều kiện khi reset và ghi kết quả khi episode kết thúc |
| `train.py` | Khởi tạo curriculum, chạy PPO, ghi log và lưu checkpoint |

Nguồn liên quan [không gian trạng thái](STATE_SPACE.md),
[không gian hành động](ACTION_SPACE.md), [hàm phần thưởng](REWARD_FUNCTION.md)
và [mạng Actor–Critic](ACTOR_CRITIC.md).

## 2. Bốn stage mặc định

Mọi stage dùng điểm đặt `[0, 0, -2]` m trong hệ NED, trục `+z`
hướng xuống. `goal_xy_range_m = 0` và
`target_z_range_m = (-2.0, -2.0)`. Yaw đặt và yaw khởi tạo bằng 0 rad.
Environment đặt vận tốc góc lưu nội bộ về 0 khi reset.

| Chỉ số | Stage | Mục tiêu học | `x, y` ban đầu (m) | `z` ban đầu (m) | Roll/pitch ban đầu | Vận tốc tuyến tính ban đầu |
| ---: | --- | --- | --- | --- | --- | --- |
| 0 | `takeoff` | Bay lên và tiếp cận đích từ độ cao khởi tạo 0,50 m | 0 | −0,50 | 0° | 0 m/s |
| 1 | `short_reaching` | Tiếp cận từ khoảng cách ngắn và hãm khi đến đích | ±0,10 | −1,50 | ±3° | ±0,05 m/s |
| 2 | `attitude_hover` | Giữ vị trí và tư thế khi bắt đầu ngay tại đích | 0 | −2,00 | 0° | 0 m/s |
| 3 | `robust_takeoff` | Tiếp cận và giữ hover với nhiễu và sai khác mô hình | ±0,10 | [−0,60; −0,40] | ±5° | ±0,10 m/s |

`sample_episode()` lấy mẫu uniform riêng cho mỗi thành phần. Chẳng hạn,
`±0,10 m/s` ở `robust_takeoff` áp dụng cho từng thành phần `vx`, `vy`
và `vz`. Khoảng có hai đầu trùng nhau cho giá trị cố định. Actor vẫn lấy
mẫu action Gaussian trong huấn luyện ở cả các stage có pose cố định.

### Randomization và trễ điều khiển

| Trường cấu hình | Stage 0–2 | Stage 3 `robust_takeoff` | Cách áp dụng trong ProjectAirSim |
| --- | --- | --- | --- |
| `disturbance_force_range_n` | 0 N | ±0,50 N mỗi trục | Lấy một vector mỗi episode và gửi qua `set_external_force()` |
| `mass_scale_range` | [1,00; 1,00] | [0,95; 1,05] | Nhân hệ số chung vào từng trường khối lượng link có khai báo |
| `thrust_scale_range` | [1,00; 1,00] | [0,95; 1,05] | Nhân vào `coeff-of-thrust` của mỗi rotor |
| `motor_time_constant_scale_range` | [1,00; 1,00] | [0,90; 1,10] | Nhân vào `smoothing-tc` danh định 5 ms, cho khoảng 4,5–5,5 ms |
| `sensor_noise_std` | 0 | 0,005 | Cộng Gaussian trung bình 0 vào cả 13 kênh, kể cả khoảng cách đến đích |
| `action_delay_steps` | 0 | 1 bước (20 ms) | Hàng đợi khởi tạo với action zero, sau đó thực thi action từ bước trước |
| `hover_signal_bias_range` | 0 | ±0,015 | Cộng vào tín hiệu hover trước khi áp dụng mapping v5 |

Lực ngoài, hệ số vật lý và hover bias giữ theo mẫu trong suốt episode.
Environment lấy nhiễu quan sát mới mỗi lần dựng observation. Mapping
v5 dùng hệ số residual `0.05` ở mọi stage. Nhãn stage và các tham số
randomization được trả qua `info["curriculum"]`, ngoài observation 13D.

## 3. Vòng đời một episode

```text
Trainer tạo MotorCurriculum
→ Reset lấy điều kiện của current_stage và nạp lại scene
→ Environment áp pose, vận tốc khởi tạo, nhiễu và độ trễ
→ PPO thu transition, environment tích lũy sai số theo bước
→ Environment kết thúc episode và ghi kết quả một lần
→ Curriculum xét chuyển stage, lần reset sau dùng stage hiện hành
```

Lượt chạy mới bắt đầu ở stage 0. Khi có `--seed`, trainer khởi tạo seed
NumPy và Torch, rồi truyền `seed + episode` vào `env.reset()`, với episode
đầu mang chỉ số 0. Environment tạo hai RNG riêng từ seed của episode,
một cho curriculum và một cho nhiễu quan sát. Khi bỏ `--seed`, các RNG
tiếp tục lấy mẫu theo trạng thái hiện hành.

Khi reset, environment xóa bộ đếm giữ, danh sách sai số và hàng đợi
action. Nó nạp lại `scene_basic_drone_motor.jsonc` với pose ban đầu
của `Drone1` và các hệ số vật lý đã lấy mẫu. Vector vận tốc ban đầu
được gán vào giá trị lưu nội bộ. Environment dùng xung lực trong khoảng
mô phỏng đầu tiên để tạo vận tốc vật lý xấp xỉ theo mẫu.

```text
force_reset = (1.22 kg * mass_scale * initial_velocity_mps) / dt
              + disturbance_force_n
force_after_reset_step = disturbance_force_n
```

Các rotor được dừng trước bước mô phỏng đầu tiên của reset. Trainer
chạy 50 Hz, với chu kỳ điều khiển 20 ms và clock của scene 5 ms.
Episode có tối đa 750 bước điều khiển, tương ứng 15 giây mô phỏng.
Sai số được tích lũy sau từng `step()`, gồm cả bước cuối.

Environment gọi `_record_curriculum_episode()` khi trả
`terminated` hoặc `truncated`. Cờ `_curriculum_episode_recorded`
giới hạn việc ghi kết quả một lần mỗi episode. Nếu
`--max-timesteps` cắt một episode đang chạy, trainer tự đánh dấu
truncation cho PPO sau khi environment trả transition. Episode đó
chỉ vào thống kê curriculum nếu environment cũng đã kết thúc nó
ở bước vừa trả.

## 4. Cách xác định thành công

`SuccessTracker` chính thức dùng pose và vận tốc nội bộ trước nhiễu
quan sát. Tất cả stage dùng cùng tiêu chí giữ hover của `TaskContract`
để quyết định `termination_reason=success`.
Vào vùng mục tiêu được ghi khi khoảng cách dưới 0,20 m. Để thành công,
các điều kiện sau phải đồng thời đạt trong **2 giây liên tục**
(100 bước tại 50 Hz).

| Đại lượng | Ngưỡng mỗi bước |
| --- | ---: |
| Khoảng cách Euclid đến điểm đặt | < 0,20 m |
| Norm vận tốc tuyến tính | < 0,20 m/s |
| Norm của cặp roll/pitch | < 10° |
| Norm tốc độ thay đổi ba góc Euler | < 15°/s |
| Trị tuyệt đối sai số yaw theo góc ngắn nhất | < 15° |

Vi phạm bất kỳ điều kiện nào đặt lại bộ đếm giữ. Khi phát
`success_event` ở bước chưa crash, environment kết thúc với lý do
`success`. Các lý do lỗi gồm va chạm, trị tuyệt đối roll hoặc pitch
vượt 70°, `z > -0.20 m`, khoảng cách tới đích vượt 5 m hoặc norm
vận tốc tuyến tính vượt 5 m/s.

Khi huấn luyện ở `takeoff`, trainer bật thêm một tracker dùng riêng cho
curriculum. Tracker này yêu cầu khoảng cách **< 0,20 m**, norm roll/pitch
**< 10°** và sai số yaw **< 30°** trong **2 giây liên tục**, tương ứng
100 bước. Vận tốc tuyến tính và tốc độ góc vẫn được theo dõi. Chúng chỉ
tham gia tiêu chí của tracker chính thức. Các stage sau dùng tracker
chính thức cho cả chuyển stage và kết thúc episode.

```text
survived = not crashed
success  = survived and selected_tracker.success
```

Ở `takeoff`, episode có thể đạt tiêu chí curriculum rồi kết thúc bằng
`timeout` nếu chưa đạt tiêu chí chính thức. Timeout an toàn vẫn tính vào
survival dù episode chưa đạt tracker đang dùng.

## 5. Điều kiện chuyển stage và cách tính metric

`can_advance()` yêu cầu còn stage tiếp theo và mọi điều kiện trong
bảng đều đạt. Giá trị bằng ngưỡng được chấp nhận.

| Metric của stage hiện tại | Ngưỡng mặc định |
| --- | --- |
| `episode_count` | ≥ 10 episode đã được environment ghi nhận |
| `survival_rate` | ≥ 0,80 |
| `success_rate` | ≥ 0,70 |
| `position_rmse_m` | ≤ 1,10 m ở `takeoff`, ≤ 0,35 m ở các stage còn lại |
| `attitude_rmse_rad` | ≤ 15° quy đổi sang radian (xấp xỉ 0,26180 rad) |

Với đúng 10 episode, cần tối thiểu 8 episode sống sót và 7 episode
thành công, kèm cả hai RMSE đạt ngưỡng. Hai tỷ lệ được tính trên toàn bộ
episode đã ghi trong stage, kể cả episode lỗi. Tổng reward phục vụ
tối ưu PPO và theo dõi, ngoài các điều kiện chuyển stage.

Với episode `j` có `T_j` bước điều khiển và stage đã ghi `N` episode,
environment và curriculum tính các giá trị sau.

```text
position_error[j,t] = observation[j,t,12]
attitude_error[j,t] = norm_2(observation[j,t,3:5])

mse_j      = (1 / T_j) * sum_t(error[j,t]^2)
rmse_stage = sqrt((1 / N) * sum_j(mse_j))
```

Hai sai số dùng observation, gồm nhiễu ở `robust_takeoff`, và bao gồm
mọi bước đã chạy, kể cả lúc còn xa đích và bước kết thúc. Attitude RMSE
dùng roll và pitch. Yaw tham gia các tracker success.
Mỗi episode có trọng số bằng nhau dù số bước khác nhau. Ví dụ,
hai episode có sai số vị trí lần lượt `[0.60, 0.00]` m và `[0.20]` m
cho hai MSE `0.18` và `0.04 m²`, rồi cho RMSE stage khoảng `0.332 m`.

`CurriculumWindow` tích lũy mọi episode kể từ khi vào stage. Mốc
10 là số lượng tối thiểu để xét chuyển stage. Khi đạt đủ ngưỡng,
`advance_if_ready()` tăng `stage_index` một đơn vị và xóa cửa sổ
metric. Policy, optimizer, rollout và lịch exploration tiếp tục theo
lượt chạy hiện tại. Ở stage cuối `robust_takeoff`, curriculum vẫn
ghi kết quả và giữ nguyên stage.

## 6. Đọc tiến độ và kết quả

| Nguồn | Dữ liệu curriculum |
| --- | --- |
| `info["curriculum"]` | Stage của episode, vị trí và tư thế ban đầu, mục tiêu, vận tốc ban đầu và điều kiện randomization |
| `info["task"]`, `info["curriculum_task"]` | Trạng thái tracker chính thức và trạng thái tracker riêng khi huấn luyện `takeoff` |
| `info["curriculum_result"]` | `recorded`, `survived`, `success`, số episode, hai tỷ lệ, hai RMSE, `stage_advanced` và stage kế tiếp |
| `training_status.json` | Snapshot của episode gần nhất, trạng thái run và nhóm `rolling` |
| `training.csv` | Một dòng mỗi episode với stage, survival, success, hai tỷ lệ, hai RMSE, lý do kết thúc và `hold_progress_percent` |
| `<checkpoint>.pth.json` | Stage tại thời điểm lưu và cấu hình đầy đủ trong `curriculum.stages` |

Các tệp theo dõi ở `log_dir/hover_motor/<run_id>/`.
`--monitor-window` mặc định là 20 episode và điều chỉnh thống kê hiển thị,
có thể chứa kết quả của hai stage liên tiếp. Quyết định chuyển stage dùng
`CurriculumWindow` theo stage. Để xem vì sao một stage chưa đạt, đối chiếu
`episode_count`, `survival_rate`, `success_rate`, `position_rmse_m`
và `attitude_rmse_rad` trong kết quả curriculum.

Ở episode kích hoạt chuyển stage, `info["curriculum"]` và nhãn stage
trainer đưa vào log vẫn chỉ stage vừa chạy. Các metric của episode đó
được tính trước khi xóa cửa sổ. Nếu lưu checkpoint tại thời điểm này,
sidecar lấy stage mới từ `curriculum.current_stage`.

`hold_progress_percent` là tỷ lệ thời gian duy trì liên tục ở bước cuối
episode trên 2 giây, chặn trên tại 100%. Ở `takeoff`, log dùng tracker
curriculum để tính tiến độ giữ. Các stage sau dùng tracker chính thức.
Khi điều kiện giữ bị vi phạm ở bước cuối, giá trị hiển thị có thể về 0.

## 7. Resume và đánh giá

- `--resume <checkpoint>` kiểm tra sidecar rồi nạp trọng số Actor–Critic
  vào lượt chạy mới. Trainer tạo các stage với ngưỡng huấn luyện ở mục 5 và lấy
  `curriculum.stage_index` đã lưu làm stage khởi đầu. Danh sách stage
  trong sidecar phục vụ đối chiếu thông số.
- Cửa sổ metric, RNG, optimizer, rollout buffer và bộ đếm episode/timestep
  được khởi tạo lại khi resume. Lịch exploration bắt đầu ở
  `action_std = 0.60`.
- CLI trainer có `--seed`, `--resume`, `--max-timesteps` và các tùy chọn
  monitor. Stage bắt đầu của run mới và các ngưỡng lấy từ mã.
- `evaluate.py --stage` chọn stage đánh giá. Khi bỏ tùy chọn này, evaluator
  dùng tên stage trong sidecar. Nó tạo curriculum một stage, dùng action
  xác định của Actor và tracker success chính thức, kể cả ở `takeoff`.

Để kiểm tra lấy mẫu và điều kiện chuyển stage ngoại tuyến, chạy từ thư mục
gốc trong Python environment của dự án.

```powershell
python -m unittest tests.action_spaces.motor_residual.test_curriculum tests.common.test_task_contract
```

Để đánh giá `short_reaching` trong **một lượt ProjectAirSim**, dùng lệnh
sau với simulator đã sẵn sàng.

```powershell
python -m drone_control.action_spaces.motor_residual.evaluate --checkpoint "checkpoints_motor/<run_id>/<checkpoint>.pth" --stage short_reaching --episodes 20 --seed 42
```

## 8. Mã nguồn đối chiếu

- Cấu hình stage, bộ lấy mẫu, công thức metric và điều kiện chuyển.
  [`curriculum.py`](../curriculum.py)
- Seed, thời lượng episode, tích hợp PPO, log và resume.
  [`train.py`](../train.py)
- Áp điều kiện reset, chi tiết randomization và ghi kết quả.
  [`env.py`](../env.py)
- Scene, bước clock và tham số rotor danh định.
  [`scene_basic_drone_motor.jsonc`](../../../../sim_config/scene_basic_drone_motor.jsonc),
  [`robot_quadrotor_motor.jsonc`](../../../../sim_config/robot_quadrotor_motor.jsonc)
- Mục tiêu, giới hạn nhiệm vụ và bộ đếm giữ hover.
  [`task_contract.py`](../../../task_contract.py)
- Snapshot, rolling metrics và đánh giá checkpoint.
  [`monitoring.py`](../monitoring.py), [`evaluate.py`](../evaluate.py)
- Kiểm thử miền lấy mẫu, thứ tự và điều kiện chuyển stage.
  [`test_curriculum.py`](../../../../tests/action_spaces/motor_residual/test_curriculum.py),
  [`test_task_contract.py`](../../../../tests/common/test_task_contract.py)
