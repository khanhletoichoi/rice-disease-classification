# Phân công đồ án

## Khanh Le · Trưởng nhóm · Baseline CNN

Nhánh `feature/cnn`, mô hình tại `src/models/cnn.py`.

- Phụ trách `src/dataset.py`, `src/train.py`, `src/evaluate.py`, cấu hình dùng
  chung và smoke test. Điều phối thay đổi các file dùng chung.
- Triển khai, huấn luyện và đánh giá Baseline CNN. Viết phần CNN trong báo cáo.
- Tổng hợp kết quả ba mô hình trên cùng điều kiện đánh giá, chọn checkpoint cho
  ứng dụng, rà soát tích hợp, báo cáo và gói nộp.

## Phat Duong · MobileNetV2 và dự đoán dùng chung

Nhánh `feature/mobilenetv2`, mô hình tại `src/models/mobilenetv2.py`.

- Thiết lập trọng số pretrained, huấn luyện và đánh giá MobileNetV2. Thử
  augmentation và class weights trên Train, chọn cấu hình bằng Validation.
- Phụ trách `src/inference.py`. Thống nhất với Khanh Nguyen cách nạp checkpoint,
  tiền xử lý ảnh theo cấu hình lưu trong checkpoint và trả về nhãn, độ tin cậy.
- Phân tích lỗi và viết phần MobileNetV2 trong báo cáo.

## Khanh Nguyen · ResNet18 và Streamlit

Nhánh `feature/resnet18-app`, mô hình tại `src/models/resnet18.py`, ứng dụng trong `app/`.

- Thiết lập trọng số pretrained, huấn luyện và đánh giá ResNet18. Viết phần ResNet18
  trong báo cáo.
- Xây dựng giao diện Streamlit tiếng Việt để tải ảnh, hiển thị nhãn và độ tin cậy.
  Tích hợp `src/inference.py` với checkpoint do nhóm chọn và kiểm thử ứng dụng.
- Viết phần ứng dụng trong báo cáo và chuẩn bị demo.

## Bàn giao giữa các thành viên

- Mỗi người nộp mã mô hình, cách chạy, cấu hình thực tế, lịch sử huấn luyện, kết
  quả đánh giá, biểu đồ, đường dẫn checkpoint trên Drive và phần báo cáo của mình.
  Lưu kết quả nhỏ trong `results/<model>/<run>/` để trưởng nhóm tổng hợp.
- Mỗi mô hình import qua module riêng. Thống nhất với trưởng nhóm trước khi sửa
  module dùng chung. Tuân theo [hướng dẫn pipeline](docs/shared_pipeline.md)
  và [quy trình Git](CONTRIBUTING.md).
