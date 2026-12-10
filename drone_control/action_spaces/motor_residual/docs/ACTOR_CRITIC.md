# Mạng actor–critic của tác nhân trong train.py

## 1. Phạm vi và vai trò

`drone_control.action_spaces.motor_residual.train` huấn luyện một policy
PPO điều khiển bốn rotor để drone tiếp cận và giữ hover trong ProjectAirSim.
Trainer khởi tạo `PPO` từ `drone_control.algorithms.ppo`. **Actor** xác định
phân phối của lệnh điều khiển. **Critic** ước lượng `V(s)`, tổng reward
chiết khấu mà policy kỳ vọng từ observation hiện tại. PPO dùng ước lượng
này để tính advantage và target hồi quy cho Critic.

| Thuộc tính | Cấu hình của trainer |
| --- | --- |
| Đầu vào mỗi mẫu | Observation `float32` gồm 13 phần tử, schema 3 |
| Đầu ra Actor | Bốn mean qua `Tanh`, theo thứ tự `[FL, FR, RL, RR]` |
| Action đưa vào environment | Mẫu Gaussian đã clip vào `[-1, 1]` ở trainer |
| Đầu ra Critic | Một giá trị thực `V(s)` |
| Thiết bị Torch | CUDA nếu khả dụng, CPU trong trường hợp còn lại |
| Chu kỳ điều khiển | 50 Hz, tối đa 750 bước (15 giây mô phỏng) mỗi episode |

Nguồn liên quan [không gian trạng thái](STATE_SPACE.md),
[không gian hành động](ACTION_SPACE.md) và
[hàm phần thưởng](REWARD_FUNCTION.md).

## 2. Kiến trúc và tham số học được

```text
Observation 13D → Identity
  ├─ Actor:  Linear(13,64) → Tanh → Linear(64,64) → Tanh → Linear(64,4) → Tanh
  └─ Critic: Linear(13,64) → Tanh → Linear(64,64) → Tanh → Linear(64,1)
```

Hai MLP có trọng số riêng. Cấu hình `mean_tanh_gaussian` chọn
`state_norm = nn.Identity()`, nên cả hai mạng nhận trực tiếp 13 giá trị
của observation theo đơn vị gốc. `Tanh` cuối của Actor giới hạn mean của
bốn action. Critic kết thúc bằng lớp tuyến tính.

| Khối | Tham số học được trong một `ActorCritic` | Cách tính |
| --- | ---: | --- |
| `state_norm` | 0 | `nn.Identity()` |
| Actor | 5.316 | `(13 + 1) × 64 + (64 + 1) × 64 + (64 + 1) × 4` |
| Critic | 5.121 | `(13 + 1) × 64 + (64 + 1) × 64 + (64 + 1) × 1` |
| **Tổng** | **10.437** | Gồm trọng số và bias của hai mạng |

`PPO` giữ hai instance có cùng kiến trúc. `policy` nhận gradient và được
Adam cập nhật. `policy_old` lấy mẫu action và ước lượng value trong
rollout dưới `torch.no_grad()`. Hai bản có cùng trọng số khi khởi tạo,
sau mỗi PPO update và khi nạp checkpoint. Lịch exploration cập nhật độ
lệch chuẩn cho cả hai bản.

## 3. Actor và phân phối action

Actor tính `mu(s)` trong `[-1, 1]^4`. Trong huấn luyện,
`policy_old.act()` lấy mẫu từ Gaussian đa biến bốn chiều. Trainer clip
mẫu này trước khi gọi `env.step()`.

```text
a_raw       ~ Normal_4(mu(s), Sigma)
a_requested = clip(a_raw, -1.0, 1.0)
Sigma[i,i]  = sigma^2
Sigma[i,j]  = 0.20 * sigma^2  (i != j)
```

`sigma` là độ lệch chuẩn chung của bốn thành phần Gaussian thô.
Ở `sigma = 0.60`, phương sai từng chiều bằng 0,36 và hiệp phương sai
giữa hai chiều bằng 0,072. Tương quan dương khiến các nhiễu thăm dò
có xu hướng cùng chiều, trong khi bốn mean vẫn có thể khác nhau.
`action_var` là tensor thường được cập nhật theo lịch. Tương quan
do trainer đặt. Các nhóm tham số của Adam gồm trọng số và bias của
Actor và Critic.

Lớp `Linear(64,4)` cuối của Actor khởi tạo trọng số và bias bằng 0.
Vì vậy `mu(s) = 0` với mọi observation tại lúc khởi tạo. Action xác
định bằng 0 tương ứng lệnh hover hiệu dụng theo mapping motor. Mẫu
huấn luyện vẫn biến thiên theo `sigma`. Các lớp tuyến tính còn lại
dùng khởi tạo mặc định của PyTorch.

| Global timestep | `action_std` sau lần giảm tại mốc đó |
| ---: | ---: |
| 0 | 0,60 |
| 250.000 | 0,50 |
| 500.000 | 0,40 |
| 750.000 | 0,30 |
| 1.000.000 | 0,20 |
| 1.250.000 | 0,10 |

Trainer giảm 0,10 mỗi 250.000 timestep và dùng sàn 0,10. Mốc
1.250.000 áp dụng khi `--max-timesteps` cho phép một lượt dài hơn
ngân sách mặc định 1.000.000 bước. Khi mốc exploration và PPO update
trùng nhau, trainer cập nhật PPO trước rồi mới giảm `action_std`.

### Log-probability của action

```text
log pi(a_raw | s) = log Normal_4(a_raw; mu(s), Sigma)
```

PPO lưu mẫu Gaussian **thô** và log-probability tương ứng từ
`policy_old.act()`. Khi tối ưu, `policy.evaluate()` tính lại
log-probability trên cùng mẫu. Quy tắc này áp dụng cả khi lệnh thực
thi bị clip sát cận hoặc environment dùng action từ hàng đợi trễ.

## 4. Critic, rollout và advantage

`select_action()` lưu `s_t`, action Gaussian thô, log-probability và
`V_old(s_t)`. `record_outcome()` lưu reward, hai cờ kết thúc và giá trị
bootstrap lấy từ observation kế tiếp. Khi gom `N` transition,
buffer tạo batch observation `(N, 13)`, batch action `(N, 4)` và
các vector reward, value, cờ kết thúc có `N` phần tử.

| Loại transition | Giá trị dùng để bootstrap | Đệ quy GAE sang bước tiếp |
| --- | --- | --- |
| Bước thường | `V_old(s_next)` | Có, nếu rollout còn bước tiếp |
| `terminated` do thành công hoặc lỗi | 0 | Dừng |
| `truncated` khi chưa `terminated`, do timeout hoặc hết ngân sách | `V_old(s_next)` | Dừng |

`compute_gae()` duyệt buffer từ cuối về đầu. Advantage ngoài cuối
buffer được khởi tạo bằng 0. Ở đây `b_t` bằng 1 tại ranh giới episode.

```text
b_t     = terminated_t or truncated_t
delta_t = r_t + gamma * (1 - terminated_t) * V_old(s_next) - V_old(s_t)
A_t     = delta_t + gamma * lambda * (1 - b_t) * A_(t+1)
R_t     = A_t + V_old(s_t)
```

PPO chuẩn hóa `A_t` trên rollout bằng trung bình và độ lệch chuẩn
với `unbiased=False`, cộng `1e-8` vào mẫu số. Actor dùng advantage
đã chuẩn hóa, còn Critic dùng trực tiếp `R_t` làm target hồi quy.

## 5. Tối ưu Actor và Critic

| Tham số | Mặc định của `train.py` |
| --- | ---: |
| Optimizer | Adam với hai nhóm tham số |
| Learning rate của Actor | `3e-4` |
| Learning rate của Critic | `3e-4` |
| Chiết khấu `gamma` | 0,995 |
| Hệ số GAE `gae_lambda` | 0,975 |
| `eps_clip` | 0,20 |
| `K_epochs` | 80 epoch mỗi update |
| `target_kl` | `None`, tắt dừng sớm theo KL |
| Chu kỳ update | 2.000 bước điều khiển, tương ứng 40 giây mô phỏng |

Mỗi epoch dùng toàn bộ rollout cho một lần cập nhật Adam. Rollout có
thể đi qua ranh giới nhiều episode hoặc dừng giữa một episode ở mốc
update. Trainer chỉ gọi `agent.update()` ở bội số của 2.000 timestep.
Nếu đặt ngân sách kết thúc giữa hai mốc, checkpoint cuối chứa trọng
số từ lần update gần nhất. Với ngân sách mặc định 1.000.000 bước, bước
cuối trùng một mốc update.

```text
log_ratio  = log pi_new(a_raw | s) - log pi_old(a_raw | s)
ratio      = exp(log_ratio)
L_actor    = -mean(min(ratio * A_norm, clip(ratio, 0.8, 1.2) * A_norm))
L_critic   = 0.5 * MSE(V_new(s), R)
H_gaussian = mean(entropy(Normal_4(mu(s), Sigma)))
L_total    = L_actor + L_critic - 0.01 * H_gaussian
```

Với covariance cố định trong update, entropy Gaussian phụ thuộc
covariance và không tạo gradient lên mean của Actor. Mỗi epoch tính
`approx_kl = mean((ratio - 1) - log_ratio)` từ forward pass, đo norm
gradient sau backward rồi thực hiện bước Adam. Cấu hình hiện tại ghi
approximate KL để theo dõi. Xong update, PPO sao chép trọng số sang
`policy_old` và xóa rollout buffer.

## 6. Đọc chỉ số huấn luyện

| Chỉ số trong `training.csv` | Cách đọc |
| --- | --- |
| `ppo_policy_loss`, `ppo_value_loss`, `ppo_entropy` | Loss và entropy trung bình qua các epoch của lần update gần nhất |
| `ppo_approx_kl` | Approximate KL trung bình qua các epoch |
| `ppo_clip_fraction` | Tỷ lệ phần tử có `abs(ratio - 1) > eps_clip`, lấy trung bình qua các epoch |
| `ppo_epochs_completed` | Số epoch thực sự chạy ở lần update gần nhất |
| `ppo_explained_variance` | `1 - Var(R - V) / Var(R)`, với `V` từ forward pass của epoch cuối, trước bước Adam cuối |
| `ppo_actor_grad_norm`, `ppo_critic_grad_norm` | Norm L2 của gradient từng mạng, lấy trung bình qua các epoch |

`training.csv` ghi theo episode và có thể lặp lại các chỉ số PPO
khi hai episode được ghi giữa cùng hai mốc update. Trước lần update
đầu tiên, các cột PPO chưa có giá trị. `training_status.json` ghi
các metric trong nhóm `ppo` và chuyển giá trị không hữu hạn thành
`null`. Ví dụ, explained variance là `NaN` trong PPO khi
`Var(R) <= 1e-12`.

`ppo_clip_fraction` đo tỷ số xác suất của PPO. Để xem lệnh sát
cận action, đọc `action_near_bound_fraction`, tính trên các lệnh
trainer đã clip. Mức bão hòa tín hiệu rotor của bước hiện tại nằm ở
`info["reward_terms"]["saturation_fraction"]`.

## 7. Đánh giá, checkpoint và resume

- `evaluate.py` dựng agent theo cấu hình trainer, dùng
  `policy_old.act_deterministic()` để lấy trực tiếp `mu(s)` và kiểm tra
  shape `(4,)` cùng tính hữu hạn của kết quả. Đường suy luận này chỉ chạy Actor.
- `.pth` lưu `policy_old.state_dict()` gồm trọng số và bias của
  Actor và Critic. Sidecar `.pth.json` schema 9 ghi layout observation,
  contract action, phân phối, cấu hình PPO và lịch exploration.
  `action_var` là tensor thường nên nằm ngoài `state_dict()`.
- `--resume` kiểm tra sidecar rồi nạp cùng bộ trọng số vào `policy`
  và `policy_old`. Lượt chạy mới dựng optimizer và rollout buffer mới,
  bắt đầu `action_std` ở 0,60 và lấy stage đầu từ sidecar.
- Trainer đối chiếu `policy_distribution`, observation layout, action
  mapping, reward version và các trường contract liên quan. Checkpoint
  khai báo phân phối khác `mean_tanh_gaussian` bị từ chối ở bước kiểm tra
  metadata.

Để kiểm tra suy luận, phân phối action và GAE ngoài simulator, chạy các
unit test sau từ thư mục gốc trong Python environment của dự án.

```powershell
python -m unittest tests.action_spaces.motor_residual.test_evaluate tests.common.test_ppo_action_bounds tests.common.test_ppo_gae
```

## 8. Mã nguồn đối chiếu

- Trainer định nghĩa cấu hình PPO, lịch update và metadata checkpoint.
  [`train.py`](../train.py)
- Kiến trúc Actor–Critic, Gaussian đa biến, buffer, GAE và Adam.
  [`ppo.py`](../../../algorithms/ppo.py)
- Environment định nghĩa schema observation và thứ tự actuator.
  [`env.py`](../env.py)
- Đánh giá bằng action xác định trong ProjectAirSim.
  [`evaluate.py`](../evaluate.py)
- Monitor đưa các metric vào CSV và snapshot.
  [`monitoring.py`](../monitoring.py)
- Kiểm thử phân phối, suy luận và xử lý truncation trong GAE.
  [`test_ppo_action_bounds.py`](../../../../tests/common/test_ppo_action_bounds.py),
  [`test_evaluate.py`](../../../../tests/action_spaces/motor_residual/test_evaluate.py),
  [`test_ppo_gae.py`](../../../../tests/common/test_ppo_gae.py)
- Bảng cấu hình PPO cho trainer ProjectAirSim.
  [`PPO_CONFIG_TABLE.md`](../../../../docs/PPO_CONFIG_TABLE.md#10-cấu-hình-ppo-cho-không-gian-hành-động-4-động-cơ)
