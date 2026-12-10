# Baseline CNN

## Phương pháp

Baseline CNN được huấn luyện từ đầu để làm mốc so sánh với MobileNetV2 và
ResNet18. Mô hình nhận ảnh RGB kích thước 224 × 224. Ba khối tích chập lần lượt
có 32, 64 và 128 kênh. Mỗi khối dùng tích chập 3 × 3 giữ kích thước không gian,
BatchNorm, ReLU và MaxPool 2 × 2 giảm kích thước còn một nửa. Global average
pooling đưa đặc trưng cuối về 128 giá trị trên mỗi ảnh. Lớp tuyến tính trả về
21 logits theo ánh xạ nhãn dùng chung. Mô hình có 96.181 tham số học được.

Thực nghiệm sử dụng bộ dữ liệu đã xử lý với 13.321 ảnh Train, 2.858 ảnh
Validation và 2.850 ảnh Test. Tất cả ảnh dùng chuẩn hóa ImageNet. Baseline mặc
định dùng seed 42, Adam với learning rate 0,001, batch size 32, tối đa 15 epoch
và early stopping với patience 4. Hàm mất mát là CrossEntropyLoss. Thực nghiệm
baseline tắt augmentation và class weights. Nếu batch 32 vượt bộ nhớ GPU,
notebook chạy lại từ đầu với batch 16 và lưu batch size thực tế trong cấu
hình của lần chạy.

Checkpoint được chọn bằng Macro-F1 trên Validation. Khi đã chốt checkpoint,
đánh giá trên Test bằng Accuracy, Macro Precision, Macro Recall, Macro-F1
và phân tích báo cáo từng lớp cùng confusion matrix. Đo latency forward batch 1
khi cả ba checkpoint có thể chạy trên cùng thiết bị và thiết lập.

## Tái lập

Chạy [notebook Colab](../notebooks/02_baseline_cnn_colab.ipynb) từ bản mã có
Baseline CNN. Notebook xác minh CUDA, ánh xạ nhãn, số ảnh và một batch ở
Train/Validation. Sau khi huấn luyện, notebook lưu checkpoint và kết quả trên
Drive, đồng thời sao chép kết quả nhẹ vào `results/cnn/baseline/` trong repo.

## Kết quả và giới hạn

Baseline CNN được huấn luyện 15 epoch trên Tesla T4 với batch size 32. Epoch 15 đạt Validation Macro-F1 cao nhất (77,81%) và được chọn để đánh giá. Trên Test, mô hình dự đoán đúng 2.412/2.850 ảnh, đạt Accuracy 84,63% và Macro-F1 78,19%. Hai lỗi thường gặp là Sâu năn bị dự đoán thành Sâu cuốn lá lớn (23 ảnh) và thiếu kali bị dự đoán thành thiếu lân (20 ảnh). Latency sẽ được đo cùng hai mô hình còn lại trên cùng thiết bị.
