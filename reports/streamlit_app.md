# Ứng dụng RiceCare – Khanh Nguyen

## Kiến trúc
Streamlit (nhận diện / dashboard / hướng dẫn) → kiểm tra tệp, định dạng và chất lượng → PIL RGB → adapter inference → resize giữ tỷ lệ, padding và chuẩn hóa theo checkpoint → mô hình → Softmax → ánh xạ 21 lớp → ngưỡng chấp nhận → Top-3 và Grad-CAM (ResNet18).

Checkpoint được cache theo đường dẫn, thời gian sửa và kích thước. Khi dùng checkpoint Drive trên Cloud, tải vào file tạm và kiểm tra SHA-256 trước khi chuyển vào checkpoints/. Ảnh người dùng được xử lý trong bộ nhớ của server, không được ghi vào Git hoặc gửi sang API phân loại bên ngoài. Với bản cloud, ảnh vẫn được upload lên server Streamlit.

## Chức năng mở rộng
- Kiểm tra ảnh hợp lệ (JPG/PNG, tối đa 10 MB và 25 triệu pixel). Cạnh ngắn ≥128 px; brightness 35–225, contrast ≥12, Laplacian variance ≥25 trên ảnh xám thumbnail tối đa 384 px. Các ngưỡng thực nghiệm minh họa chưa được hiệu chuẩn trên Validation; có thể từ chối nhầm ảnh hợp lệ.
- Từ chối kết luận nếu Softmax tối đa dưới 0.70 theo mặc định. Có thể điều chỉnh ngưỡng minh họa 0.50–0.95. Không coi Softmax là xác suất chẩn đoán đúng; chưa có calibration hoặc OOD detector. Không dùng tập Test để lựa chọn ngưỡng.
- Grad-CAM sử dụng gradient logit lớp mục tiêu theo tensor activation ở residual block cuối của ResNet18. Lấy trung bình gradient theo chiều không gian, tổng có trọng số theo channel, ReLU, chuẩn hóa và nội suy về 224×224; chồng màu nóng lên ảnh đã padding. Heatmap là giải thích tương đối, không xác định chính xác vùng bệnh.
- Dashboard đọc các file metrics, báo cáo từng lớp và biểu đồ thực tế. Kết quả MobileNetV2 dùng run đã chốt trong `results/mobilenetv2/summary.json`.

## Inference dùng chung
Adapter trên `feature/cnn` dùng `src.inference.load_predictor` của Phát cho cả ba mô hình. App mặc định nạp MobileNetV2 `aug` epoch 12. Với ResNet18, bộ giải thích tính Grad-CAM trên cùng checkpoint và hiển thị khi nhãn top-1 khớp với bộ dự đoán chung.

## Kết quả kiểm thử

| Hạng mục | Kết quả |
|---|---|
| Shared pipeline / ResNet18 synthetic | PASS |
| Kiểm tra ảnh, từ chối, Grad-CAM, dashboard, mocked adapter và checksum | 6/6 PASS |
| Checkpoint thật ResNet18 | SHA-256 khớp, epoch 7, nạp CPU thành công |
| Ảnh Test lớp 15 | Dự đoán 15, Softmax 99.9947%, quality pass, Grad-CAM thành công |
| Ảnh Test lớp 9 | Dự đoán 9, Softmax 99.9976%, quality pass, Grad-CAM thành công |
| Ảnh Test lớp 0 | Dự đoán 0, Softmax 99.9986%, quality pass, Grad-CAM thành công |
| Dashboard | CNN 84.63% Accuracy / 78.19% Macro-F1; ResNet18 97.65% / 96.08%; MobileNetV2 aug 98.91% / 98.13% |
| Streamlit UI phiên bản mới | Kiểm thử cục bộ bằng Python 3.12, PyTorch 2.10.0+cpu và Streamlit 1.68.0. Ảnh PNG giả lập cho kết quả, ảnh mờ và tệp sai định dạng bị chặn. Dashboard hiển thị ba mô hình và trang Hướng dẫn mở được. |
| API thật của Phat Duong | Kiểm tra nạp MobileNetV2 aug epoch 12 trên CPU, bấm Phân tích ảnh và hiển thị Top-3. |
| Cloud | Đã chuẩn bị cấu hình và hướng dẫn; chưa deploy thực tế |

Ba ảnh chỉ để smoke test pipeline, không đại diện cho toàn bộ khả năng nhận diện. Kết quả Test chính thức xem [ResNet18](resnet18.md). Không công bố URL cloud khi chưa kiểm tra ứng dụng hoạt động.
