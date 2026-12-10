# Kế hoạch chuyển checkpoint PPO-4R từ PyBullet sang ProjectAirSim

## Mục tiêu

Đánh giá lại checkpoint PyBullet 1.000.000 bước trên ProjectAirSim với cùng nhiệm vụ `takeoff`, nhịp điều khiển 50 Hz, giới hạn 15 giây và tiêu chí giữ ổn định 2 giây. Dùng seed 42–46 để đối chiếu với lần chạy trước và lưu báo cáo mới cho từng phép thử.

Checkpoint tham chiếu nằm tại `drone-control-using-reinforcement-learning/checkpoints_motor_transfer/pybullet_motor_20261208_094916_911405/final_episode_001794_step_001000000.pth`. Metadata `.pth.json` đi cùng checkpoint.

## Các bước thực hiện

1. Đặt `pause-on-start: true` trong `sim_config/scene_basic_drone_motor.jsonc`, với bước mô phỏng 4 ms. Kiểm tra drone bắt đầu gần độ cao 0,5 m và lỗi `ground_touch` ngay sau reset biến mất.
2. Đồng bộ kênh 9–11 của observation với PyBullet. Ước lượng vector vận tốc góc theo hệ world NED từ hai quaternion liên tiếp có timestamp, kiểm tra trường hợp quay quanh trục khi drone đã nghiêng và trường hợp cùng một quaternion đổi dấu. Kiểm tra lại các caller của `DroneMotorHoverEnv` và đối chiếu observation trước action đầu tiên.
3. Chạy cùng chuỗi motor command ở hai simulator và so sánh RPM, gia tốc đứng và phản ứng roll, pitch, yaw. Căn cứ vào phép đo để quyết định có cần chỉnh calibration, hệ số rotor hoặc cách khởi tạo động lực học.
4. Chạy evaluator ProjectAirSim với checkpoint gốc và 5 episode. So sánh với PyBullet theo tỷ lệ thành công, nguyên nhân dừng, sai số vị trí và khả năng giữ ổn định.
5. Nếu policy vẫn chưa ổn định sau khi xử lý các sai khác đã đo được, kiểm tra checkpoint khác trong PyBullet nếu có. Có thể dùng checkpoint hiện tại làm trọng số khởi tạo để fine-tune trong ProjectAirSim rồi đánh giá lại. Fine-tune tạo run và checkpoint mới.

## Mốc đối chiếu

- Scene cũ dừng vì `ground_touch` trong 5/5 episode sau 1–2 action.
- Bật pause khi nạp scene trong thử nghiệm trước đó giúp policy cất cánh, rồi 5/5 episode dừng vì `attitude_limit` sau 347 bước.
- PyBullet chạy hết 15 giây trong 5/5 episode nhưng chưa đạt `success`. Sai số vị trí cuối khoảng 7 mm.

## Thực thi

- Đã bật `pause-on-start`, giữ bước vật lý 4 ms và đổi ba kênh vận tốc góc sang vector quay trong hệ world NED. Bộ kiểm thử motor qua 65/65 test. Checkpoint 1.000.000 bước chuyển từ lỗi rơi ngay sang `velocity_limit` ở bước 390 trong cả 5 episode, trước khi hiệu chỉnh rotor. [Báo cáo](../../../../evaluation_results/motor_projectairsim_20261209_231617_859932.json)
- Sàng lọc 10 checkpoint định kỳ trên PyBullet. Checkpoint 400.000 bước là bản duy nhất đạt `success` trong lượt sàng lọc. Chạy lại với giới hạn 15 giây cho kết quả 5/5 `success`. [Báo cáo](../../../../drone-control-using-reinforcement-learning/evaluation_results/motor_pybullet_20261209_232323_118101.json)
- Phép thử 10 action vòng hở cho thấy cùng một lệnh yaw với RPM ổn định tương đương cho vận tốc góc sau 0,2 giây là `+0,484 rad/s` trong PyBullet và `−0,065 rad/s` trong ProjectAirSim. Đảo `turning-direction` của cả bốn rotor trong cấu hình motor ProjectAirSim và dùng `coeff-of-torque = 0.282772`, khớp độ dốc vận tốc góc yaw đo trong khoảng 0,1–0,2 giây. Lượt đo lại cho dấu dương và `+0,458 rad/s` ở ProjectAirSim sau 0,2 giây. [Vòng hở trước chỉnh rotor](../../../../evaluation_results/motor_transfer_open_loop_20261209_232314_881571.json) · [Đo lại yaw](../../../../evaluation_results/motor_transfer_open_loop_20261209_232451_578201.json)
- Cùng RPM hover danh nghĩa, gia tốc đứng trung bình từ 0,1–0,2 giây là gần 0 trong PyBullet và `−0,779 m/s²` theo trục Down trong ProjectAirSim. Đặt `coeff-of-thrust = 0.101830` trong `robot_quadrotor_motor.jsonc` đưa giá trị ProjectAirSim về `−0,0016 m/s²`. Đây là hiệu chỉnh theo đáp ứng mô phỏng của checkpoint, với RPM danh nghĩa và `hover_control_signal` giữ theo checkpoint. Tốc độ quay roll/pitch ở 0,2 giây vẫn thấp hơn PyBullet khoảng 21%. [Đo vòng hở sau hiệu chỉnh](../../../../evaluation_results/motor_transfer_open_loop_20261209_232657_588916.json)
- Checkpoint 400.000 bước đạt 5/5 `success` trong ProjectAirSim sau hiệu chỉnh lực đẩy và mô-men. Mỗi episode kết thúc thành công sau 413 lệnh (8,26 giây), với sai số vị trí cuối 0,185 m và tốc độ cuối 0,049 m/s. `takeoff` dùng điều kiện khởi tạo xác định nên năm lượt này kiểm tra khả năng lặp lại ở cùng điều kiện. [Báo cáo](../../../../evaluation_results/motor_projectairsim_20261209_232700_725458.json)
- Checkpoint 1.000.000 bước trên cùng scene bay hết 15 giây trong 5/5 episode, sai số vị trí cuối khoảng 7,4 mm và tỷ lệ `success` là 0/5. Chọn checkpoint 400.000 bước cho thử nghiệm `takeoff` vì đã đạt tiêu chí ở cả hai simulator. Bước fine-tune chỉ áp dụng khi policy được chọn vẫn chưa hoàn thành nhiệm vụ sau hiệu chỉnh. [Báo cáo](../../../../evaluation_results/motor_projectairsim_20261209_232831_952359.json)

## Lệnh chạy lại checkpoint 400.000 bước

Mở simulator ProjectAirSim và chạy từ thư mục gốc của repo.

```powershell
$checkpoint = '.\drone-control-using-reinforcement-learning\checkpoints_motor_transfer\pybullet_motor_20261208_094916_911405\episode_000985_step_000400000.pth'
& 'D:\software\miniconda\python.exe' -m drone_control.action_spaces.motor_residual.evaluate --checkpoint $checkpoint --episodes 5 --seed 42 --stage takeoff
```

Kết quả xác nhận chuyển trực tiếp checkpoint 400.000 bước cho điều kiện `takeoff`. Các stage có nhiễu hoặc điều kiện khởi tạo khác cần được đánh giá riêng. Các hệ số rotor hiệu chỉnh để tái hiện đáp ứng PyBullet trong simulator. Checkpoint huấn luyện trực tiếp trong ProjectAirSim với cấu hình rotor cũ cần được đánh giá lại trước khi dùng trong scene này.
