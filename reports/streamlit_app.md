# Ứng dụng nhận diện tình trạng cây lúa – Khanh Nguyen

## Mục tiêu
Giao diện tiếng Việt tải ảnh JPG/JPEG/PNG, xem ảnh đầu vào, nhãn dự đoán,
độ tin cậy Softmax và Top-3 (nếu backend trả về). Hỗ trợ nhận diện sơ bộ,
không thay thế chuyên gia bảo vệ thực vật.

## Kiến trúc và luồng xử lý
Streamlit → kiểm tra tệp → PIL RGB → inference adapter → resize giữ tỷ lệ và
padding xám, chuẩn hóa theo checkpoint → mô hình → Softmax → ánh xạ nhãn → UI.
Model được cache theo đường dẫn, thời điểm sửa và kích thước checkpoint.
Ứng dụng không cần tải ảnh lên dịch vụ bên ngoài, không lưu ảnh người dùng vào repo.
Checkpoint do trưởng nhóm chọn, được lưu ngoài Git. Chỉ nạp checkpoint đáng tin cậy.

## Tích hợp
`app/predictor.py` ưu tiên API đề xuất `src.inference.load_predictor`; khi module
chưa có, dùng adapter cục bộ CNN/ResNet18, không tải pretrained weights.
MobileNetV2 và API thật cần phối hợp với Phat Duong sau khi merge.

## Kiểm thử và demo
Đã kiểm tra adapter trên checkpoint tổng hợp ResNet18; chưa chạy Streamlit UI do
môi trường kiểm thử thiếu Streamlit; chưa đánh giá dự đoán bằng ảnh lúa thật.
Demo: đặt checkpoint đã chọn, khởi động app, upload ảnh rõ nét, bấm Dự đoán,
hiển thị kết quả; kiểm tra thêm ảnh lỗi, không có checkpoint và ảnh quá lớn.
URL cloud chưa triển khai. Proposal còn dự kiến mô tả lớp, chất lượng ảnh,
ngưỡng từ chối chọn trên Validation, Grad-CAM và dashboard; đây là các hạng mục
chưa hoàn thành trong bản MVP theo TASKS.md, cần thống nhất với nhóm trước khi nộp.
