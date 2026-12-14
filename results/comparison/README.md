# So sánh mô hình

Điền từ `validation_metrics.json` và `test_metrics.json` của mỗi lần chạy đã
chốt. Giữ metrics ở dạng tỷ lệ từ 0 đến 1. Dấu “—” biểu thị chưa có kết quả
để tổng hợp.

| Mô hình | Run | Epoch tốt nhất | Val Macro-F1 | Test Accuracy | Test Macro Precision | Test Macro Recall | Test Macro-F1 | Latency trung vị (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline CNN | baseline | 15 | 0.7781 | 0.8463 | 0.8063 | 0.7784 | 0.7819 | 45.26 |
| MobileNetV2 | aug | 12 | 0.9829 | 0.9891 | 0.9814 | 0.9815 | 0.9813 | 30.87 |
| ResNet18 | finetune-20261210T162516405498Z | 7 | 0.9691 | 0.9765 | 0.9656 | 0.9574 | 0.9608 | 82.81 |

Latency là thời gian forward trên cùng CPU, PyTorch 2.15.0+cpu, một luồng,
batch 1. Mỗi lần đo có 20 lượt warm-up và 100 tensor FP32 giả lập dùng chung.
Bảng lấy trung vị của ba trung vị. Tiền xử lý, tải tệp và thời gian phản hồi
web nằm ngoài phép đo. Cả ba checkpoint đã huấn luyện được đo cùng lượt.
Tái lập bằng `python -m src.benchmark_models`. [Kết quả benchmark](latency_cpu.json).

Chọn MobileNetV2 `aug` epoch 12 cho bản web nhận diện. Mô hình có Validation
Macro-F1 cao nhất và trung vị forward thấp nhất trong phép đo này. Checkpoint
đã được bàn giao tại `checkpoints/mobilenetv2/best_model.pth` qua PR #4.
ResNet18 có thể dùng để trình diễn Grad-CAM với bản giao diện nâng cấp.
