# ResNet18 – Khanh Nguyen

## Phương pháp
ResNet18 là mạng tích chập có kết nối tắt (residual connections), học ánh xạ dư
F(x) và cộng đầu vào x (hoặc phép chiếu của x khi kích thước thay đổi). Kiến trúc
Torchvision dùng 4 nhóm residual block, global average pooling và lớp fully
connected. Đồ án thay FC 512→1000 của ImageNet bằng FC 512→21. Trọng số khởi tạo
`IMAGENET1K_V1`; fine-tune tất cả các lớp. Đầu ra là raw logits, không softmax
trước CrossEntropyLoss. Softmax chỉ sử dụng khi dự đoán.

## Thiết lập thực nghiệm dự kiến
- Dữ liệu đã xử lý 224×224 RGB: 13.321 Train / 2.858 Validation / 2.850 Test,
  cố định mapping 21 lớp, seed 42, chuẩn hóa ImageNet.
- Cấu hình ban đầu: Adam LR 1e-4, batch 32, tối đa 15 epoch, patience 4;
  augmentation chỉ trên Train (flip, rotation, color jitter), không class weights.
- Có thể chạy riêng các cấu hình không augmentation hoặc class weights tính từ
  Train. So sánh validation Macro-F1, không dùng Test chọn cấu hình.
- Checkpoint lưu tại Drive, chọn epoch có validation Macro-F1 lớn nhất. Đánh giá
  cuối cùng trên Test bằng pipeline dùng chung. Đo latency chung sau khi nhóm thống nhất.
- Các tham số trên là mặc định đề xuất, **chưa phải kết quả thực nghiệm**. Điền
  cấu hình thực tế từ `config.json` sau khi chạy notebook.

## Kết quả thực nghiệm
Chưa huấn luyện trên dataset thật; các kết quả dưới đây chưa có.

| Chỉ số | Giá trị | Nguồn |
|---|---|---|
| Run ID | Chưa có | Thư mục Drive |
| Epoch tốt nhất | Chưa có | validation_metrics.json |
| Validation Macro-F1 | Chưa có | validation_metrics.json |
| Test Accuracy | Chưa có | test_metrics.json |
| Test Macro Precision | Chưa có | test_metrics.json |
| Test Macro Recall | Chưa có | test_metrics.json |
| Test Macro-F1 | Chưa có | test_metrics.json |
| Median latency | Chưa đo | test_metrics.json nếu đo cùng điều kiện |
| Checkpoint | Chưa có | Drive |

Sau khi chạy: chèn loss/accuracy/macro-F1 curves, confusion matrix, nhận xét
các lớp F1 thấp và cặp nhầm lẫn lớn nhất theo CSV, so sánh train/validation để
nhận xét overfitting. Không suy diễn nguyên nhân lỗi nếu chưa kiểm tra ảnh.

## Kiểm thử kỹ thuật
CPU, PyTorch 2.10.0+cpu, Torchvision 0.25.0+cpu: smoke test forward/backward,
checkpoint roundtrip, ảnh chữ nhật và dự đoán top-3 bằng dữ liệu tổng hợp PASS.
Shared pipeline smoke test PASS. Đây không phải độ chính xác của mô hình.
Pretrained download và training GPU chưa được thực hiện trong môi trường này.

## Tái lập
Xem `notebooks/03_resnet18_colab.ipynb` và `app/README.md`.
