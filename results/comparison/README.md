# So sánh mô hình

Điền từ `validation_metrics.json` và `test_metrics.json` của mỗi lần chạy đã
chốt. Giữ metrics ở dạng tỷ lệ từ 0 đến 1. Dấu “—” biểu thị chưa có kết quả
để tổng hợp.

| Mô hình | Run | Epoch tốt nhất | Val Macro-F1 | Test Accuracy | Test Macro Precision | Test Macro Recall | Test Macro-F1 | Latency trung vị (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline CNN | baseline | 15 | 0.7781 | 0.8463 | 0.8063 | 0.7784 | 0.7819 | — |
| MobileNetV2 | — | — | — | — | — | — | — | — |
| ResNet18 | — | — | — | — | — | — | — | — |

Mỗi thành viên gửi kèm cấu hình, checkpoint trên Drive, báo cáo từng lớp và
confusion matrix. Đo latency theo cùng thiết bị, runtime, batch 1, số lượt
warm-up và số ảnh. Dùng các kết quả đã xác minh để giải thích lựa chọn mô hình
cho ứng dụng.
