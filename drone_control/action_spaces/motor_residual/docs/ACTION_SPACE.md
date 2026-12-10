# Không gian hành động của tác nhân trong train.py

## 1. Tổng quan

`drone_control.action_spaces.motor_residual.train` huấn luyện policy PPO
điều khiển bốn rotor của `Drone1` trong ProjectAirSim. Mỗi bước, Actor
dùng observation 13 chiều để xác định mean của bốn action. Trainer lấy
mẫu trong lúc huấn luyện và kẹp từng thành phần vào miền hợp lệ.
`DroneMotorHoverEnv` áp dụng trễ theo curriculum, ánh xạ lệnh quanh mức
hover và gửi tín hiệu đến từng actuator.

```text
Observation 13D → Actor PPO → Mẫu Gaussian 4D → Clip vào [-1, 1]
→ Action yêu cầu → Hàng đợi trễ → Action áp dụng
→ Tín hiệu bốn actuator → ProjectAirSim → Observation tiếp theo
```

| Thuộc tính | Giá trị |
| --- | --- |
| Kiểu Gymnasium | `Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)` |
| Số chiều và thứ tự | 4, theo `[FL, FR, RL, RR]` |
| Đơn vị | Action và tín hiệu chuẩn hóa đều không thứ nguyên |
| Ý nghĩa `a_i = 0` | Rotor nhận tín hiệu hover hiệu dụng |
| Tần số điều khiển / bước clock của scene | 50 Hz (`dt = 0.02 s`) / 5 ms |
| Action mapping | `hover_centered_symmetric_signal_residual`, version 5, `scale = 0.05` |
| Phân phối policy | `mean_tanh_gaussian`, tương quan giữa các thành phần Gaussian bằng `0.20` |

Bốn action là lệnh ở cấp rotor. Vị trí, roll, pitch, yaw và vận tốc là
phản hồi mà Actor dùng để phối hợp bốn rotor trong bài toán bay đến đích
và giữ hover. [Không gian trạng thái](STATE_SPACE.md)

## 2. Contract giữa policy và environment

| Chỉ số | Rotor | Vị trí | Actuator trong ProjectAirSim | Link trong cấu hình robot |
| ---: | --- | --- | --- | --- |
| 0 | FL | Trước trái | `Prop_FL_actuator` | `Prop_FL` |
| 1 | FR | Trước phải | `Prop_FR_actuator` | `Prop_FR` |
| 2 | RL | Sau trái | `Prop_RL_actuator` | `Prop_RL` |
| 3 | RR | Sau phải | `Prop_RR_actuator` | `Prop_RR` |

`PPO.select_action()` trả về mảng NumPy dạng `(4,)`.
`action_to_motor_command()` nhận mảng hoặc danh sách bốn số, chuyển sang
`float64` để tính toán, và yêu cầu đúng shape `(4,)`. Shape `(1, 4)`,
`NaN`, vô cực hoặc giá trị ngoài `[-1, 1]` gây `ValueError`. Hai đầu mút
được chấp nhận. Trainer chịu trách nhiệm clip, còn environment kiểm tra
cận trực tiếp. Mảng action, tín hiệu và RPM trong `MotorCommand` dùng
`float32`. Dictionary gửi vào API chứa giá trị `float` theo actuator ID.

Thứ tự vector được xác định bằng `ACTUATOR_ORDER`. Danh sách nội bộ của
manual controller trong cấu hình robot có thứ tự `[FR, RL, FL, RR]`.
Trainer ánh xạ từng chỉ số thành actuator ID rồi gọi
`Drone.set_control_signals()` bằng dictionary, nên thứ tự nội bộ đó
không làm đổi ý nghĩa các chiều action.

### Actor sinh action như thế nào

Actor nhận trực tiếp observation 13D với `state_norm = nn.Identity()`,
qua hai lớp ẩn 64 nút dùng `Tanh`, rồi dùng `Linear(64, 4)` và `Tanh`
để sinh mean `mu(s)`. Trọng số và bias của lớp Linear cuối khởi tạo bằng
0, nên mean ban đầu của cả bốn chiều bằng 0.

```text
a_raw       ~ Normal_4(mu(s), Sigma)
Sigma_ii    = sigma^2
Sigma_ij    = 0.20 * sigma^2  với i != j
a_requested = clip(a_raw, -1.0, 1.0)
```

`sigma` là độ lệch chuẩn của mẫu Gaussian thô. Tương quan dương khiến
nhiễu thăm dò của các rotor có xu hướng cùng chiều. `Tanh` giới hạn mean,
còn mẫu Gaussian có thể nằm ngoài miền action trước khi trainer clip.
Khi đánh giá bằng `evaluate.py`, `act_deterministic()` trả trực tiếp
`mu(s)`. Vì vậy một policy mới có action xác định bằng 0 và có thể phát
action khác 0 khi huấn luyện do lấy mẫu.

### Exploration trong quá trình huấn luyện

| Global timestep | `action_std` sau lần giảm tại mốc đó |
| ---: | ---: |
| 0 | 0,60 |
| 250.000 | 0,50 |
| 500.000 | 0,40 |
| 750.000 | 0,30 |
| 1.000.000 | 0,20 |
| 1.250.000 | 0,10 |

Trainer giảm `action_std` thêm 0,10 mỗi 250.000 bước và áp sàn 0,10
cho cả `policy` và `policy_old`. Chỉ các mốc đến 1.000.000 thuộc ngân sách
mặc định. Lần giảm diễn ra sau transition tại mốc đó và ảnh hưởng đến
các mẫu tiếp theo. Có thể đặt ngân sách bằng `--max-timesteps`.

### Action lưu trong PPO

`select_action()` lưu observation, mẫu Gaussian thô `a_raw`,
log-probability của mẫu và `V(s_t)`. Trong update, PPO tính lại
log-probability trên cùng mẫu thô. Lệnh vào environment là
`a_requested` đã clip. Environment có thể thực thi một lệnh từ bước
trước nếu có hàng đợi trễ. Reward và observation tiếp theo phản ánh
bước mô phỏng với lệnh đã áp dụng.

Trainer gọi `agent.update()` mỗi 2.000 bước, tức 40 giây mô phỏng tại 50 Hz.
PPO dùng `eps_clip = 0.2` để giới hạn tỷ số xác suất trong hàm mục tiêu
và chạy 80 epoch mỗi update với `target_kl = None`. Learning rate của
Actor và Critic đều bằng `3e-4`. Xong update,
trọng số mới được đồng bộ sang `policy_old`. Việc clip tỷ số xác suất
và việc clip action diễn ra ở hai bước riêng của vòng huấn luyện.

## 3. Từ action chuẩn hóa đến tín hiệu motor

Environment đọc `config/motor_control.json`. Tệp cần các trường
`max_rpm`, `hover_rpm`, `hover_control_signal`, đúng thứ tự
`actuator_order` và cờ `verification.passed = true`. Environment kiểm tra
`0 < hover_rpm < max_rpm`, `0 < hover_control_signal < 1` và quan hệ
`hover_rpm = max_rpm * sqrt(hover_control_signal)` với dung sai tương
đối `1e-6`.

```text
h                = hover_control_signal + hover_signal_bias
scale            = 0.05
signal_i         = h + scale * a_applied_i
equivalent_rpm_i = max_rpm * sqrt(signal_i)
actuator_map[id] = signal_i
```

Mapping yêu cầu `h ∈ [0.05, 0.95]` để toàn miền action tạo tín hiệu
trong `[0, 1]`. Một thay đổi `Δa_i` tạo thay đổi tín hiệu
`0.05 * Δa_i`. Khoảng tín hiệu khả dụng là `[h - 0.05, h + 0.05]`.
Giá trị RPM quy đổi biến thiên theo căn bậc hai của tín hiệu.
Với hiệu chuẩn danh định `h = 0.640625` và `max_rpm = 6396.667`, ta có

| Action một rotor | Tín hiệu gửi tới actuator | RPM quy đổi xấp xỉ |
| ---: | ---: | ---: |
| −1,0 | 0,590625 | 4.915,97 |
| −0,5 | 0,615625 | 5.018,94 |
| 0,0 | 0,640625 | 5.119,83 |
| +0,5 | 0,665625 | 5.218,77 |
| +1,0 | 0,690625 | 5.315,88 |

`a_i = -1` giảm tín hiệu 0,05 so với hover hiệu dụng và vẫn tạo tín
hiệu dương tại hiệu chuẩn này. Để dừng rotor, environment gửi trực tiếp
tín hiệu 0 cho cả bốn actuator. `motor_rpm` là RPM quy đổi từ lệnh
bằng công thức trên. API nhận tín hiệu chuẩn hóa và simulator tính đáp
ứng rotor.

## 4. Trễ điều khiển và động học motor

Mỗi bước, `step()` kiểm tra action yêu cầu. Nếu có trễ, environment
thêm bản sao lệnh vào cuối hàng đợi rồi lấy lệnh đầu hàng. Environment
ánh xạ lệnh được lấy ra với cùng hover hiệu dụng của episode và gửi
một lần cho bốn actuator. Sau đó nó yêu cầu simulator tiến 20 ms
và đợi pose đồng bộ. Clock của scene được cấu hình với bước 5 ms.

| Stage | Trễ action | Hover bias | Hệ số hằng số thời gian motor | Hệ số lực đẩy |
| --- | --- | --- | --- | --- |
| `takeoff`, `short_reaching`, `attitude_hover` | 0 bước | 0 | 1,00 | 1,00 |
| `robust_takeoff` | 1 bước (20 ms) | [−0,015; +0,015] | [0,90; 1,10] | [0,95; 1,05] |

Khi reset, environment gửi lệnh dừng rotor và khởi tạo hàng đợi bằng
các vector action zero theo số bước trễ. Với trễ một bước, lệnh thực thi
đầu tiên là vector zero, tương ứng tín hiệu hover hiệu dụng. Lệnh mà
policy yêu cầu ở bước đầu được áp dụng ở bước thứ hai. Environment
cũng gửi lệnh dừng khi episode kết thúc, khi xử lý lỗi gửi lệnh hoặc
tiến mô phỏng, và khi đóng kết nối.

`robot_quadrotor_motor.jsonc` đặt `smoothing-tc = 0.005 s` cho các rotor.
Ở `robust_takeoff`, environment nhân giá trị đó với hệ số đã lấy mẫu
và sửa trực tiếp cấu hình scene trước khi nạp. Khoảng hiệu dụng theo
cấu hình là `[0.0045, 0.0055] s`. Stage này còn nhân hệ số khối lượng
`[0.95, 1.05]` lên khối lượng các link, lấy lực nhiễu mỗi trục trong
`[-0.50, 0.50] N` và cộng nhiễu lên observation. Hover bias làm đổi
`h` theo episode. Với hiệu chuẩn hiện hành, dải tín hiệu tính trên tất
cả bias và action của stage này là `[0.575625, 0.705625]`. Động học
rotor thuộc simulator. Hàng đợi Python biểu diễn độ trễ của lệnh.

## 5. Từ tín hiệu actuator đến lực và mô-men

Cấu hình robot dùng `fast-physics` và `manual-controller-api`. Mỗi
actuator có kiểu `rotor`, vector pháp tuyến `(0, 0, -1)`,
`coeff-of-thrust = 0.109919`, `coeff-of-torque = 0.040164`, đường kính
cánh `0.2286 m` và tốc độ tối đa `6396.667 RPM` ở cấu hình danh định.
Các rotor nằm tại `(±0.253, ±0.253, -0.01)` m so với thân. FL và RR
quay theo `clock-wise`, FR và RL quay theo `counter-clock-wise`.

Tín hiệu đồng đều thay đổi lực đẩy tổng. Chênh lệch lực giữa các rotor
ở hai phía tạo mô-men roll hoặc pitch qua cánh tay đòn. Hai cặp rotor
quay ngược chiều tạo mô-men phản lực yaw. Bảng dưới minh họa cách đổi
lệnh quanh tín hiệu hover với `0 < u ≤ 1`. Tác động liệt kê là thành
phần chủ đạo trong cấu hình đối xứng.

| Mẫu action `[FL, FR, RL, RR]` | Tác động chính |
| --- | --- |
| `[+u, +u, +u, +u]` | Tăng lực đẩy tổng |
| `[+u, -u, +u, -u]` | Tăng lệnh bên trái và giảm bên phải, tạo mô-men roll |
| `[+u, +u, -u, -u]` | Tăng lệnh phía trước và giảm phía sau, tạo mô-men pitch |
| `[+u, -u, -u, +u]` | Tạo chênh lệch giữa hai cặp quay ngược chiều để sinh mô-men yaw |

Actor tự học phối hợp bốn lệnh. Từng phần tử được ánh xạ trực tiếp
theo ID rotor. Bảng này minh họa ảnh hưởng của các mẫu lệnh trong scene
danh định.

## 6. Quan sát và chẩn đoán action

| Trường trong `info` của `step()` | Ý nghĩa |
| --- | --- |
| `requested_action` | Action sau clip do trainer yêu cầu ở bước hiện tại |
| `normalized_action` | Action thực thi sau hàng đợi trễ |
| `motor_signal` | Tín hiệu được tính từ action thực thi và gửi đến actuator |
| `motor_rpm` | RPM quy đổi của tín hiệu đã gửi, trước đáp ứng động của rotor |
| `reward_terms["saturation_fraction"]` | Tỷ lệ rotor có tín hiệu `≤ 0.02` hoặc `≥ 0.98` ở bước hiện tại |
| `curriculum` | Điều kiện episode, gồm `hover_signal_bias`, `action_delay_steps` và các hệ số vật lý |

Ở bước cuối episode, các trường motor trong `info` mô tả lệnh của bước
vừa mô phỏng. Sau bước đó environment có thể đã gửi lệnh dừng. Khi gọi
`reset()`, `info["motor_signal"]` và `info["motor_rpm"]` là vector zero.

`training.csv` trong `log_dir/hover_motor/<run_id>/` ghi thống kê **theo
episode**. `training_status.json` lưu bản cập nhật tiến độ mới nhất.

- `action_near_bound_fraction` là tỷ lệ thành phần action **sau clip,
  trước hàng đợi trễ** có `abs(a_i) >= 0.95`, tính trên mọi rotor và mọi
  bước của episode.
- `action_std` là độ lệch chuẩn Gaussian hiện hành khi ghi dòng log.
- `ppo_clip_fraction` là tỷ lệ tỷ số xác suất vượt dải clip của PPO,
  lấy từ lần update gần nhất.
- Các vector theo bước có thể đọc từ `info` trả về bởi `step()`.

Ví dụ, với hiệu chuẩn danh định, action `-1` được tính là sát biên
action nhưng cho tín hiệu `0.590625`, nằm giữa hai ngưỡng bão hòa tín
hiệu. Trong dải hover bias mặc định, toàn bộ miền tín hiệu của mapping
cũng nằm giữa hai ngưỡng đó. Reward v8 dùng vị trí, tiến gần mục tiêu,
survival và attitude. Tỷ lệ bão hòa phục vụ chẩn đoán.

## 7. Checkpoint, kiểm tra và đánh giá trong ProjectAirSim

Tệp `.pth` lưu trọng số policy. Sidecar `.pth.json` dùng checkpoint
schema 9 và ghi `action_dim`, `action_bounds`, `actuator_order`,
`action_mapping`, `action_mapping_version`, `policy_distribution`,
`projectairsim_signal_bounds`, hiệu chuẩn RPM/hover, chu kỳ điều
khiển và cấu hình exploration trong `ppo_config`. Sidecar cũng ghi
contract observation, reward, nhiệm vụ và curriculum.

`--resume` đối chiếu schema, loại policy, kích thước state/action,
thứ tự actuator, tên và phiên bản mapping, phân phối policy, giới hạn
tín hiệu ProjectAirSim, schema và thứ tự observation, reward version
và task contract version. Các trường như `action_bounds`, thông số
hiệu chuẩn và lịch exploration được lưu làm metadata. Khi resume,
trainer tạo lượt chạy mới, nạp trọng số và lấy stage khởi đầu từ
metadata. Bộ đếm bước bắt đầu lại và `action_std` khởi tạo lại ở 0,60.
Checkpoint dùng mapping cũ bị từ chối vì một action có thể ánh xạ ra
tín hiệu khác.

Checkpoint mới ghi `control_frequency_hz = 50.0` và
`control_dt_seconds = 0.02`. Bộ kiểm tra resume vẫn chấp nhận checkpoint
100 Hz nếu các trường tương thích đều khớp. Lượt resume dùng chu kỳ 20 ms
hiện tại, nên cùng một action được giữ lâu hơn trong simulator.

Để kiểm tra mapping và việc từ chối checkpoint dùng mapping cũ, chạy
các unit test sau từ thư mục gốc trong Python environment của dự án.

```powershell
python -m unittest tests.action_spaces.motor_residual.test_env.TestMotorActionMapping
python -m unittest tests.action_spaces.motor_residual.test_train.TestMotorTrainingEntryPoint.test_resume_rejects_legacy_action_mapping
```

Để đánh giá một checkpoint bằng action xác định trong **một lượt
chạy ProjectAirSim**, dùng lệnh sau với simulator đã sẵn sàng. Entry
point đánh giá kiểm tra metadata theo cùng contract resume và dùng
environment ở 50 Hz với tối đa 750 bước (15 giây) mỗi episode. Có thể
chọn kịch bản bằng `--stage`, mặc định dùng stage trong sidecar.
Báo cáo JSON ghi theo episode, gồm
`saturation_fraction` từ bước cuối.

```powershell
python -m drone_control.action_spaces.motor_residual.evaluate --checkpoint "checkpoints_motor/<run_id>/<checkpoint>.pth" --episodes 1
```

## 8. Mã nguồn đối chiếu

- Trainer chọn phân phối, clip action, đặt lịch exploration và lưu
  checkpoint. [`train.py`](../train.py)
- PPO định nghĩa Actor, Gaussian đa biến, log-probability và buffer.
  [`ppo.py`](../../../algorithms/ppo.py)
- Mapping và hiệu chuẩn xác định tín hiệu hover, hệ số residual và
  quan hệ giữa tín hiệu với RPM quy đổi.
  [`action_mapping.py`](../action_mapping.py),
  [`motor_control.json`](../../../../config/motor_control.json)
- Environment và curriculum thực hiện kiểm tra action, áp trễ,
  randomization, đồng bộ bước mô phỏng và trả dữ liệu chẩn đoán.
  [`env.py`](../env.py), [`curriculum.py`](../curriculum.py),
  [`reward.py`](../reward.py)
- Scene và robot xác định clock, manual controller, vị trí và tham số
  rotor. [`scene_basic_drone_motor.jsonc`](../../../../sim_config/scene_basic_drone_motor.jsonc),
  [`robot_quadrotor_motor.jsonc`](../../../../sim_config/robot_quadrotor_motor.jsonc)
- Công cụ kiểm tra actuator và đánh giá checkpoint.
  [`check_actuators.py`](../check_actuators.py), [`evaluate.py`](../evaluate.py)
- Kiểm thử contract action, tương thích checkpoint và phân phối PPO.
  [`test_env.py`](../../../../tests/action_spaces/motor_residual/test_env.py),
  [`test_train.py`](../../../../tests/action_spaces/motor_residual/test_train.py),
  [`test_ppo_action_bounds.py`](../../../../tests/common/test_ppo_action_bounds.py)
