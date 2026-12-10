# Không gian trạng thái của tác nhân trong train.py

## 1. Tổng quan

`drone_control.action_spaces.motor_residual.train` huấn luyện một policy PPO
điều khiển bốn rotor của drone `Drone1` trong ProjectAirSim. Mỗi bước,
`DroneMotorHoverEnv` nhận pose của drone, ước lượng vận tốc từ các mẫu liên tiếp
và ghép chúng với khoảng cách đến mục tiêu. Actor dùng observation để phát lệnh
rotor, còn Critic dùng cùng observation để ước lượng giá trị trạng thái.

```text
Pose ProjectAirSim → Vị trí và góc Euler → Ước lượng vận tốc
→ Ghép khoảng cách tới mục tiêu → Observation 13D → Actor và Critic PPO
→ Lệnh bốn rotor → Pose tiếp theo
```

| Thuộc tính | Giá trị |
| --- | --- |
| Kiểu Gymnasium | `Box(low=-inf, high=inf, shape=(13,), dtype=np.float32)` |
| Số chiều observation | 13, theo thứ tự `OBSERVATION_LAYOUT` |
| Hệ tọa độ | NED (*North, East, Down*) cho vị trí và vận tốc tịnh tiến |
| Mục tiêu mặc định | `(0, 0, -2)` m, cao hơn mốc `z = 0` hai mét |
| Tần số điều khiển / bước clock của scene | 50 Hz (`dt = 0.02 s`) / 5 ms |
| Schema observation | `OBSERVATION_SCHEMA_VERSION = 3` |

**Observation** là vector policy nhận được. **Trạng thái vật lý** trong tài liệu
này là pose và vận tốc môi trường lưu trước khi cộng nhiễu quan sát.

## 2. Contract giữa policy và environment

| Chỉ số | Tên trong `OBSERVATION_LAYOUT` | Đơn vị | Ý nghĩa trước khi cộng nhiễu |
| ---: | --- | --- | --- |
| 0 | `x_m` | m | Vị trí theo trục Bắc |
| 1 | `y_m` | m | Vị trí theo trục Đông |
| 2 | `z_m` | m | Vị trí theo trục Down, dương theo hướng xuống |
| 3 | `roll_rad` | rad | Góc Euler roll chuyển từ quaternion |
| 4 | `pitch_rad` | rad | Góc Euler pitch chuyển từ quaternion |
| 5 | `yaw_rad` | rad | Góc Euler yaw, biểu diễn hướng hiện tại |
| 6 | `vx_mps` | m/s | Vận tốc theo trục Bắc |
| 7 | `vy_mps` | m/s | Vận tốc theo trục Đông |
| 8 | `vz_mps` | m/s | Vận tốc theo trục Down |
| 9 | `roll_rate_radps` | rad/s | Thành phần vận tốc góc quanh trục Bắc |
| 10 | `pitch_rate_radps` | rad/s | Thành phần vận tốc góc quanh trục Đông |
| 11 | `yaw_rate_radps` | rad/s | Thành phần vận tốc góc quanh trục Down |
| 12 | `distance_to_goal_m` | m | Khoảng cách Euclid 3D tới mục tiêu của episode |

`train.py` đặt `STATE_DIM = len(OBSERVATION_LAYOUT)`. Các trường vị trí là tọa
độ tuyệt đối trong scene. Với vị trí `p = (x, y, z)` và mục tiêu
`g = (gx, gy, gz)`, phần tử cuối được tính trước khi cộng nhiễu.

```text
distance_to_goal_m = sqrt((x - gx)^2 + (y - gy)^2 + (z - gz)^2)
observation        = [x, y, z, roll, pitch, yaw, vx, vy, vz,
                      roll_rate, pitch_rate, yaw_rate, distance_to_goal_m]
```

Ví dụ, nếu drone ở `(0, 0, -0.5)` m, nằm ngang, yaw bằng 0, đứng yên
và chưa bật nhiễu, observation là
`[0, 0, -0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.5]`. Pose đầu tiên do
`reset()` trả về có thể khác ví dụ này vì simulator đã tiến một khoảng
thời gian trước khi lấy mẫu.

## 3. Từ telemetry đến observation

### Đọc pose và ước lượng vận tốc

`reset()` nạp scene `scene_basic_drone_motor.jsonc` và đăng ký hai topic
`actual_pose` và `collision_info`. `pose_callback()` đọc vị trí từ
`translation` hoặc `position`, rồi đọc quaternion từ `rotation` hoặc
`orientation` để gọi `quaternion_to_rpy(w, x, y, z)`. Nếu thiếu một thành
phần, callback mặc định thành phần vị trí và phần vector quaternion bằng 0,
với `w = 1`.

Khi có hai mẫu pose hợp lệ với `dt_pose > 1e-9 s`, callback dùng sai phân
theo timestamp mô phỏng.

```text
dt_pose    = (time_stamp_hien_tai - time_stamp_truoc) / 1e9
velocity   = (position_hien_tai - position_truoc) / dt_pose
delta_q    = q_hien_tai * inverse(q_truoc)
omega_ned  = rotation_vector(delta_q) / dt_pose
```

Vector quay dùng góc quay ngắn nhất của quaternion tương đối và biểu diễn
trong hệ world NED, cùng quy ước với vận tốc góc của PyBullet sau khi đổi hệ
trục. Các tên kênh trong `OBSERVATION_LAYOUT` được giữ để checkpoint PyBullet
tiếp tục qua bước kiểm tra metadata. Checkpoint ProjectAirSim cũ có thể đã
học từ đạo hàm góc Euler và cần được đánh giá lại. Khi chưa đủ dữ liệu để
sai phân, callback giữ vận tốc đang lưu. Đầu episode, môi trường đặt vận tốc
góc về 0 và khởi tạo vận tốc tịnh tiến bằng mẫu của curriculum, hoặc bằng 0 nếu
không dùng curriculum.

### Đồng bộ với bước điều khiển

Mỗi `step()` gửi lệnh rotor rồi tiến simulator `CONTROL_DT = 0.02 s`.
Khi reset, môi trường dừng rotor rồi tiến `max(3 ms, CONTROL_DT)` trước khi
lấy observation đầu tiên. Cả hai luồng chờ pose có timestamp đạt hoặc vượt
thời điểm đích, với timeout mặc định 5 giây theo thời gian thực. Mỗi
episode có tối đa 750 bước điều khiển, tương ứng 15 giây mô phỏng.

`get_observation()` sao chép pose và vận tốc dưới `_pose_lock`, tính khoảng
cách, ghép vector và chuyển sang `float32`. Sau khi áp nhiễu nếu có, hàm
kiểm tra shape, lưu tại `self.observation` và trả về một bản sao. Hàm báo
`RuntimeError` nếu chưa nhận pose hoặc shape sai.

## 4. Điều kiện khởi tạo và nhiễu theo curriculum

`train()` luôn tạo `MotorCurriculum`. Mỗi lần reset, environment lấy mẫu theo
stage hiện tại và gán `goal_pose` của episode. Bốn stage mặc định cùng dùng
mục tiêu `(0, 0, -2)` m và yaw khởi tạo bằng 0. Các khoảng trong bảng được
lấy mẫu uniform riêng cho từng thành phần.

| Stage | `x`, `y` ban đầu (m) | `z` ban đầu (m) | Roll, pitch ban đầu | Vận tốc ban đầu mỗi trục (m/s) | `sensor_noise_std` |
| --- | --- | --- | --- | --- | ---: |
| `0` · `takeoff` | 0 | −0,50 | 0° | 0 | 0 |
| `1` · `short_reaching` | [−0,10; +0,10] | −1,50 | [−3°; +3°] | [−0,05; +0,05] | 0 |
| `2` · `attitude_hover` | 0 | −2,00 | 0° | 0 | 0 |
| `3` · `robust_takeoff` | [−0,10; +0,10] | [−0,60; −0,40] | [−5°; +5°] | [−0,10; +0,10] | 0,005 |

Environment ghi vị trí và tư thế ban đầu vào scene. Trong khoảng mô phỏng
đầu tiên, environment áp lực ngoài bằng tổng lực nhiễu và thành phần lực
xung `1.22 * mass_scale * initial_velocity_mps / CONTROL_DT`. Sau đó chỉ
duy trì lực nhiễu. Ở `robust_takeoff`, lực nhiễu mỗi trục nằm trong
[−0,50, +0,50] N, hệ số khối lượng và lực đẩy nằm trong [0,95, 1,05],
hệ số hằng số thời gian motor nằm trong [0,90, 1,10], hover bias nằm trong
[−0,015, +0,015] và action trễ một bước điều khiển. Các tham số này thay đổi
phản ứng của drone và được ghi trong `info["curriculum"]`.

### Nhiễu cộng vào vector quan sát

```text
observation_i = float32(state_i) + float32(epsilon_i)
epsilon_i     ~ Normal(0, sensor_noise_std^2)   với i = 0..12
```

Mỗi lần gọi `get_observation()` khi nhiễu được bật, môi trường lấy một mẫu
độc lập cho từng kênh, kể cả kênh khoảng cách. Độ lệch chuẩn có cùng giá trị
số trên các kênh m, rad, m/s và rad/s. Vì tính khoảng cách trước khi cộng
nhiễu, phần tử 12 có thể khác khoảng cách tính lại từ ba tọa độ đã nhiễu và
có thể âm gần mục tiêu. Môi trường giữ các giá trị sau khi cộng nhiễu, kể cả
khoảng cách âm và góc vượt biên. Nếu có `--seed`, trainer dùng giá trị đó
cho NumPy và Torch. Mỗi reset dùng `seed + episode` cho hai RNG riêng của
curriculum và nhiễu observation.

Policy có thể suy ra hướng đến đích từ tọa độ tuyệt đối khi mục tiêu cố định.
Nếu mục tiêu thay đổi giữa các episode, hai đích khác nhau có thể cho cùng
khoảng cách tại một vị trí. Vector 13 chiều chỉ mang mẫu tại bước hiện tại.
Tọa độ đích, stage, tham số vật lý, trạng thái rotor, hàng đợi action và
thời gian đã giữ hover thuộc trạng thái nội bộ của environment.

## 5. Observation lưu trong PPO

`select_action()` chuyển observation sang tensor `float32` trên device của
PPO. Với `mean_tanh_gaussian`, `state_norm` là `nn.Identity()`. Actor và
Critic đưa trực tiếp vector 13D qua hai lớp ẩn 64 nút dùng `Tanh`. Actor sinh
mean của bốn action, còn Critic trả về một giá trị trạng thái.

```text
Actor   13 → 64 → 64 → 4 → Tanh
Critic  13 → 64 → 64 → 1
```

`select_action()` dùng `policy_old` và lưu observation hiện tại, mẫu action
thô, log-probability và `V(s_t)`. Trainer clip mẫu action trước khi gọi
`env.step()`. `record_outcome()` nhận observation tiếp theo và lưu reward,
các cờ kết thúc và giá trị dùng để bootstrap.

| Kết quả transition | Giá trị kế tiếp dùng trong GAE | Tiếp tục đệ quy GAE |
| --- | --- | --- |
| Bước thông thường | `V(s_(t+1))` | Có |
| `terminated` | 0 | Dừng |
| `truncated` khi chưa `terminated` | `V(s_(t+1))` | Dừng |

Trainer cũng đặt `truncated` khi chạm ngân sách timestep mà chưa
`terminated`. Khi cập nhật PPO sau mỗi 2.000 bước điều khiển, các observation
hiện tại trong buffer được xếp thành tensor `(N, 13)`. PPO chuẩn hóa
advantage trong update.

## 6. Trạng thái vật lý và dữ liệu chẩn đoán

Reward, các tracker success và termination dùng pose và
vận tốc trước nhiễu. Vì vậy `info["reward_terms"]["position_error_m"]` có thể
khác phần tử 12 của observation mà policy nhận ở `robust_takeoff`.

### Reward, success và termination

Với khoảng cách vật lý `d` và yaw đích mặc định `0 rad`, reward v8 dùng bốn
thành phần sau.

```text
position = max(0, 1 - d / 0.5)
approach = 2 * (d_truoc - d)
survival = 0.10 neu chua crash, bang 0 neu crash
attitude = -0.15 * (abs(roll) + abs(pitch) + abs(wrap(yaw - yaw_target)))
```

| Kiểm tra | Điều kiện mặc định |
| --- | --- |
| Reaching | `d < 0.20 m` |
| Duy trì hover | Reaching, chuẩn vận tốc tịnh tiến `< 0.20 m/s`, chuẩn `[roll, pitch]` `< 10°`, chuẩn ba tốc độ góc Euler `< 15°/s` và trị tuyệt đối sai số yaw sau wrap `< 15°` |
| Success | Duy trì hover liên tục 2 giây, tương ứng 100 bước, và chưa crash |
| Crash | Va chạm, trị tuyệt đối roll hoặc pitch `> 70°`, `z > -0.20 m`, `d > 5 m` hoặc chuẩn vận tốc tịnh tiến `> 5 m/s` |
| Timeout | Đủ giới hạn bước của episode khi chưa `terminated` |

Curriculum tính position RMSE từ kênh khoảng cách của observation và
attitude RMSE từ roll/pitch. Ngưỡng chuyển stage và tracker riêng cho
`takeoff` được mô tả trong [cấu hình curriculum](CURRICULUM.md).

### Dữ liệu từ environment và log huấn luyện

| Trường trong `info` | Ý nghĩa |
| --- | --- |
| `reward_terms` | Thành phần reward và số liệu chẩn đoán như khoảng cách, chuẩn vận tốc, chuẩn vận tốc góc và tỷ lệ bão hòa rotor |
| `task`, `is_success` | Trạng thái đạt, duy trì và hoàn thành nhiệm vụ |
| `termination_reason`, `time_limit` | Lý do kết thúc và cờ chạm giới hạn bước của environment |
| `curriculum`, `curriculum_result` | Điều kiện episode và kết quả tổng hợp khi environment kết thúc episode |
| `final_observation` | Bản sao observation cuối khi environment trả về `terminated` hoặc `truncated` |

Trainer dùng observation được trả về trực tiếp từ `step()`, kể cả khi
trainer tự đặt truncation theo ngân sách. Tệp
`log_dir/hover_motor/<run_id>/training.csv` ghi theo episode, gồm reward,
success, stage, position RMSE, attitude RMSE và các chỉ số PPO. Muốn xem
vector 13D tại một bước, điểm đọc trong mã là giá trị trả về từ
`env.reset()` hoặc `env.step()`.

## 7. Checkpoint và kiểm tra contract

Tệp `.pth` lưu trọng số policy. Sidecar `.pth.json` dùng checkpoint schema
9 và ghi `state_dim: 13`, `observation_schema_version: 3`,
`observation_layout`, task contract, chu kỳ điều khiển, curriculum và
`source_id`.

`--resume` kiểm tra sidecar trước khi tạo environment. Các trường được đối
chiếu gồm checkpoint schema, số chiều và thứ tự observation, observation
schema, policy distribution, action mapping, các trường tương thích motor,
reward version và `task_contract.version == 2`. Một vector 13 chiều vẫn
phải dùng đúng thứ tự và schema đã lưu. Trainer khởi tạo curriculum từ
`stage_index` của checkpoint rồi nạp trọng số vào agent.

Có thể chạy các unit test kiểm tra contract, khoảng cách và sai phân vận tốc
từ thư mục gốc của repository, trong Python environment dùng cho dự án.
Các test được chọn dưới đây dùng pose giả lập trong mã kiểm thử.

```powershell
python -m unittest tests.action_spaces.motor_residual.test_env.TestMotorObservation
python -m unittest tests.action_spaces.motor_residual.test_train.TestMotorTrainingEntryPoint.test_motor_dimensions_and_observation_layout tests.action_spaces.motor_residual.test_train.TestMotorTrainingEntryPoint.test_resume_rejects_legacy_observation_schema
```

## 8. Mã nguồn đối chiếu

- Trainer định nghĩa chu kỳ điều khiển, khởi tạo PPO, logging và kiểm tra
  checkpoint. [`train.py`](../train.py)
- Environment định nghĩa schema, đồng bộ pose, dựng observation, áp nhiễu,
  tính reward và kết thúc episode. [`env.py`](../env.py)
- Scene đặt actor, pose danh định và bước clock của ProjectAirSim.
  [`scene_basic_drone_motor.jsonc`](../../../../sim_config/scene_basic_drone_motor.jsonc)
- Curriculum định nghĩa điều kiện khởi tạo, nhiễu, domain randomization và
  ngưỡng chuyển stage. [`curriculum.py`](../curriculum.py)
- Task contract và reward định nghĩa quy ước NED, tiêu chí giữ hover và
  các thành phần thưởng. [`task_contract.py`](../../../task_contract.py),
  [`reward.py`](../reward.py)
- PPO định nghĩa Actor, Critic, rollout buffer và bootstrap.
  [`ppo.py`](../../../algorithms/ppo.py)
- Các unit test kiểm tra observation và metadata checkpoint.
  [`test_env.py`](../../../../tests/action_spaces/motor_residual/test_env.py),
  [`test_train.py`](../../../../tests/action_spaces/motor_residual/test_train.py)
