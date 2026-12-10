# Hàm phần thưởng của tác nhân trong train.py

## 1. Phạm vi và thời điểm tính reward

`drone_control.action_spaces.motor_residual.train` huấn luyện một policy
PPO điều khiển bốn rotor để tiếp cận và giữ hover trong ProjectAirSim.
`DroneMotorHoverEnv.calculate_reward()` gọi `ppo_4r_terms()` để tính
**reward v8**. Curriculum mặc định dùng đích `[0, 0, -2]` m trong NED
và hướng đặt `yaw_target_rad = 0` cho cả bốn stage.

Mỗi bước điều khiển kéo dài 20 ms (50 Hz). Environment gửi tín hiệu motor
đã áp dụng, tiến simulator, chờ pose đồng bộ, dựng observation và kiểm tra
lỗi cùng điều kiện thành công. Sau đó nó tính reward từ trạng thái của
bước vừa mô phỏng. Các hệ số áp dụng trực tiếp theo bước, không nhân với
`dt`. Giới hạn episode của trainer là 750 bước, tương ứng 15 giây.

```text
Action đã áp dụng → Bước mô phỏng → Pose và vận tốc nội bộ
→ Kiểm tra lỗi và success → Tính bốn thành phần reward → PPO rollout
```

Nguồn liên quan [không gian trạng thái](STATE_SPACE.md),
[không gian hành động](ACTION_SPACE.md) và
[cấu hình PPO tổng thể](../../../../docs/PPO_CONFIG_TABLE.md#10-cấu-hình-ppo-cho-không-gian-hành-động-4-động-cơ).

## 2. Công thức và tham số

```text
d_t          = norm_2(position_ned_t - goal_position_ned)
yaw_error_t  = remainder(yaw_t - yaw_target, 2*pi)

r_position   = max(0, 1 - d_t / 0.50)
r_approach   = 2.0 * (d_previous - d_t)
r_survival   = 0.10 khi crashed = False, bằng 0 khi crashed = True
r_attitude   = -0.15 * (abs(roll_t) + abs(pitch_t) + abs(yaw_error_t))

r_t          = r_position + r_approach + r_survival + r_attitude
```

| Thành phần | Tham số mặc định | Cách diễn giải |
| --- | ---: | --- |
| `position` | `position_radius_m = 0.50` m | Bằng 1 tại đích, giảm tuyến tính theo khoảng cách và bằng 0 khi `d_t ≥ 0,50 m`. |
| `approach` | `approach_weight = 2.0` | Dương khi tiến gần đích, âm khi đi xa đích và bằng 0 nếu khoảng cách giữ nguyên. Hạng này vẫn hoạt động ngoài bán kính thưởng vị trí. |
| `survival` | `survival_reward = 0.10` | Thưởng cho mỗi bước có `crashed=False`, kể cả bước success hoặc timeout nếu bước đó an toàn. |
| `attitude` | `attitude_weight = 0.15` | Phạt tổng trị tuyệt đối roll, pitch và sai số yaw tính bằng radian. `math.remainder` quy sai số yaw về `[-π, π]`. |

Khi reset, environment lưu khoảng cách vật lý từ pose đầu tiên sau khi đồng
bộ simulator. Đó là `d_previous` của bước điều khiển đầu tiên. Sau mỗi
`step()`, giá trị này được cập nhật bằng `d_t`. Nếu
`previous_position_error_m` là `None`, hàm lấy `d_t` làm giá trị trước đó
và trả `approach = 0`. `get_reward()` tính lại reward từ trạng thái đang
lưu và cập nhật `last_reward_terms`. Đọc lại ngay sau `step()` có thể
cho `approach = 0` do mốc khoảng cách đã được cập nhật. Reward của
transition lấy trực tiếp từ giá trị trả về của `step()`.

Tổng reward mỗi bước có thể âm. Khi drone đứng yên đúng đích và đúng tư thế,
reward của một bước an toàn bằng 1,10. Bước vừa tiến đến đích có thể nhận
thêm `approach`. Trong tổng **chưa chiết khấu** của một episode đầy đủ,
các chênh lệch khoảng cách cộng dồn thành `2.0 * (d_reset - d_final)`.
Kết quả này áp dụng cho riêng thành phần approach khi mục tiêu cố định
trong episode.

### Ví dụ tính một bước

Các góc và sai số yaw bằng 0, trừ dòng mô tả tổng độ lớn sai số góc.
Ở biên yaw, ví dụ yaw đo được −179° và yaw đích 179° cho sai số ngắn nhất
2° sau wrap. Khi chỉ có sai số yaw này, khoản phạt attitude xấp xỉ −0,00524.

| Tình huống | `d_previous` (m) | `d_t` (m) | Position | Approach | Survival | Attitude | Tổng |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Giữ yên tại đích | 0,00 | 0,00 | 1,00 | 0,00 | 0,10 | 0,00 | 1,10 |
| Tiến gần đích, tổng độ lớn các sai số góc là 0,40 rad | 0,40 | 0,20 | 0,60 | 0,40 | 0,10 | −0,06 | 1,04 |
| Đi xa đích qua bán kính thưởng vị trí | 0,35 | 0,60 | 0,00 | −0,50 | 0,10 | 0,00 | −0,40 |
| Tiến gần đích nhưng vẫn ngoài bán kính thưởng vị trí | 0,80 | 0,60 | 0,00 | 0,40 | 0,10 | 0,00 | 0,50 |
| Bước có cờ lỗi dù vừa tiến gần đích | 0,40 | 0,20 | 0,60 | 0,40 | 0,00 | 0,00 | 1,00 |

## 3. Nguồn dữ liệu, nhiễu và kết thúc episode

`calculate_reward()` dùng vị trí và góc Euler từ `actor_pose`. Các kiểm tra
giới hạn và `SuccessTracker` dùng cùng pose nội bộ cùng vận tốc ước lượng
từ các mẫu pose. `robust_takeoff` cộng nhiễu trực tiếp vào observation
policy nhận, còn các điều kiện này và bốn thành phần reward đọc dữ liệu
trước khi cộng nhiễu. Nhiễu observation vẫn có thể thay đổi action của policy
và qua đó thay đổi quỹ đạo. Lực ngoài và domain randomization cũng thay đổi
trạng thái vật lý ở những bước tiếp theo.

| Tình huống kết thúc | Cách environment và reward xử lý |
| --- | --- |
| `collision` | Callback `collision_info` đặt cờ lỗi. `terminated=True`, survival bằng 0. |
| `attitude_limit` | Roll hoặc pitch có trị tuyệt đối `> 70°`. `terminated=True`, survival bằng 0. |
| `ground_touch` | `z > -0.20 m` trong NED. `terminated=True`, survival bằng 0. |
| `position_limit` | Khoảng cách vật lý đến đích `> 5 m`. `terminated=True`, survival bằng 0. |
| `velocity_limit` | Norm vận tốc tịnh tiến `> 5 m/s`. `terminated=True`, survival bằng 0. |
| `success` | Giữ đủ điều kiện và chưa crash. `terminated=True`, reward vẫn gồm bốn thành phần theo công thức. |
| `timeout` | Chạm 750 bước và chưa terminal. Environment trả `truncated=True` và reward đã tính của bước cuối. |
| Chạm `--max-timesteps` | Trainer đánh dấu `truncated` nếu bước chưa terminal, giữ giá trị reward đã nhận. Việc cắt theo ngân sách diễn ra sau khi environment trả kết quả. |

`SuccessTracker` yêu cầu đồng thời khoảng cách `< 0.20 m`, norm vận tốc
tịnh tiến `< 0.20 m/s`, norm `[roll, pitch]` `< 10°`, norm tốc độ
thay đổi ba góc Euler `< 15°/s` và sai số yaw sau wrap `< 15°`.
Nếu đủ 2 giây liên tục (100 bước tại 50 Hz), tracker phát `success_event`.
Bán kính nhận `position` là 0,50 m. Bán kính đạt mục tiêu của tracker
là 0,20 m.

Bốn thành phần cộng vào reward lấy trực tiếp từ khoảng cách, thay đổi
khoảng cách, cờ crash và các góc. Tốc độ ảnh hưởng success hoặc termination
theo các ngưỡng trên. RPM, tín hiệu motor, độ thay đổi action và mức bão
hòa phục vụ theo dõi. Khi crash, mức thay đổi trực tiếp của công thức là
mất khoản survival 0,10 của bước đó. Khi success, phần thưởng của bước
được tính theo cùng công thức.

### Ảnh hưởng của dừng sớm khi đọc tổng reward

Xét hai quỹ đạo giả định bắt đầu tại đích với roll, pitch và mọi vận tốc
bằng 0. Nếu yaw đúng, episode kết thúc success sau 100 bước, nhận tổng
reward 110,00. Nếu sai yaw cố định 20° và drone vẫn đứng yên tại đích,
episode có thể đến timeout ở bước 750, nhận tổng khoảng 785,73. Với
`gamma = 0.995`, tổng chiết khấu của **reward đã nhận** lần lượt là khoảng
86,73 và 204,65. Phép so sánh giả định không có crash và chưa cộng giá trị
bootstrap tại timeout. Độ dài episode có thể làm tổng reward tăng ngay cả
khi tỷ lệ success giảm.

## 4. PPO sử dụng reward

Trainer cộng `r_t` vào tổng episode và gọi
`record_outcome(reward, terminated, truncated, observation)`. PPO lưu
reward, hai cờ kết thúc và next value. GAE dùng `gamma = 0.995` và
`gae_lambda = 0.975`.

```text
done_t  = terminated_t or truncated_t
delta_t = r_t + gamma * (1 - terminated_t) * V_old(s_next) - V_old(s_t)
A_t     = delta_t + gamma * lambda * (1 - done_t) * A_(t+1)
R_t     = A_t + V_old(s_t)
```

Terminal thật dùng next value bằng 0. Truncation khi chưa terminal, gồm
timeout và cắt theo ngân sách, vẫn bootstrap từ observation kế tiếp.
Cả hai cờ đều chặn đệ quy GAE qua ranh giới episode. PPO gom rollout
theo các mốc cập nhật 2.000 bước, chuẩn hóa advantage cho Actor và dùng
`R_t` làm target hồi quy của Critic.

## 5. Chẩn đoán và đọc log

`info["reward_terms"]` của mỗi `step()` có các trường `position`,
`approach`, `survival`, `attitude` và `total`. Environment cộng bốn hạng
trước khi bổ sung các trường chẩn đoán sau.

| Trường | Ý nghĩa |
| --- | --- |
| `position_error_m` | Khoảng cách vật lý đến mục tiêu của episode |
| `velocity_norm_mps` | Norm vận tốc tịnh tiến nội bộ |
| `angular_rate_norm_radps` | Norm tốc độ thay đổi ba góc Euler từ pose |
| `attitude_error_rad` | Norm của roll và pitch. Khoản phạt attitude dùng tổng trị tuyệt đối và tính thêm sai số yaw. |
| `saturation_fraction` | Tỷ lệ rotor có tín hiệu đã áp dụng `<= 0.02` hoặc `>= 0.98`, theo `saturation_margin` mặc định |

`calculate_reward()` kiểm tra tín hiệu motor hiện tại và trước đó có
shape `(4,)` và giá trị hữu hạn. Chỉ tín hiệu hiện tại tham gia tính
`saturation_fraction`. Nếu chưa có `actor_pose`, lời gọi trực tiếp
`calculate_reward()` trả `(0.0, {"total": 0.0})`. Luồng `step()`
bình thường đồng bộ pose trước khi tính reward.

`log_dir/hover_motor/<run_id>/training.csv` ghi tổng reward **chưa
chiết khấu** và số bước theo episode, cùng `success`, `survived`,
stage và các giá trị RMSE. Bốn hạng reward theo từng bước lấy từ `info`
của environment. Khi đọc các episode có độ dài khác nhau, có thể đặt
`reward / steps` cạnh `success` và `survived` để thấy ảnh hưởng của
thời lượng lên tổng reward.

`training_status.json` ghi snapshot gần nhất với `rolling.reward_mean`
là trung bình tổng reward theo episode trong cửa sổ monitor. Curriculum
dùng số episode, survival, success và RMSE vị trí và attitude để xét chuyển
stage. Position RMSE dùng kênh khoảng cách, còn attitude RMSE dùng norm
của `[roll, pitch]` từ observation. Các tiêu chí này được tính độc lập với tổng
reward. Báo cáo của `evaluate.py` ghi tổng reward theo episode, số bước,
success, lý do kết thúc và một số chẩn đoán ở bước cuối.

## 6. Cấu hình và tương thích checkpoint

`RewardConfig` cung cấp bộ hệ số mặc định. Constructor
`DroneMotorHoverEnv` cho phép truyền `reward_config`. `train.py` dùng
mặc định và CLI hiện không có cờ chỉnh hệ số reward. Mọi tham số phải
hữu hạn và không âm. `position_radius_m` và `approach_weight` phải dương.
`saturation_margin` thuộc `[0, 0.5)` và xác định ngưỡng chẩn đoán.

Sidecar `.pth.json` của checkpoint lưu `reward_version: 8` và các tham
số dưới `reward_weights`, gồm cả `saturation_margin`. `--resume` kiểm tra
reward version cùng các trường tương thích của checkpoint. Việc đối chiếu
phiên bản áp dụng lên `reward_version`, còn `reward_weights` là metadata.
Trainer khi resume dùng cấu hình reward hiện hành. Evaluator ProjectAirSim
gọi cùng `validate_resume_checkpoint()`, nên checkpoint đánh giá cũng
phải khớp reward version hiện hành.

## 7. Mã nguồn đối chiếu

- Công thức PPO-4R, định nghĩa hệ số và reward version. [`reward.py`](../reward.py)
- Environment đồng bộ trạng thái, kiểm tra lỗi, tính reward và xuất
  chẩn đoán. [`env.py`](../env.py)
- Task contract, ngưỡng và bộ đếm giữ hover. [`task_contract.py`](../../../task_contract.py)
- Trainer cấu hình chu kỳ, ghi rollout, CSV và metadata.
  [`train.py`](../train.py)
- PPO tính GAE, bootstrap và target của Critic.
  [`ppo.py`](../../../algorithms/ppo.py)
- Curriculum, monitor và báo cáo đánh giá.
  [`curriculum.py`](../curriculum.py), [`monitoring.py`](../monitoring.py),
  [`evaluate.py`](../evaluate.py)
- Kiểm thử công thức, wrap yaw, survival và chẩn đoán.
  [`test_reward.py`](../../../../tests/action_spaces/motor_residual/test_reward.py)
