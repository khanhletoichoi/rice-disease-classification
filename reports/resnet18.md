# ResNet18 – Khanh Nguyen

## Phương pháp
ResNet18 là mạng tích chập có kết nối tắt (residual connections), học ánh xạ dư
F(x) và cộng đầu vào x (hoặc phép chiếu của x khi kích thước thay đổi). Kiến trúc
Torchvision dùng 4 nhóm residual block, global average pooling và lớp fully
connected. Đồ án thay FC 512→1000 của ImageNet bằng FC 512→21. Trọng số khởi tạo
`IMAGENET1K_V1`; fine-tune tất cả các lớp. Đầu ra là raw logits, không softmax
trước CrossEntropyLoss. Softmax chỉ sử dụng khi dự đoán.

## Thiết lập thực nghiệm
- Run ID: `finetune-20261210T162516405498Z`. Dữ liệu RGB 224×224: 13.321 Train, 2.858 Validation, 2.850 Test; 21 lớp; seed 42. Dataset revision: `c8ed15d1572a5bdcd6368cb5aa6e2b0de36a44c3`.
- Google Colab, Tesla T4, PyTorch `2.14.1+cu130`, Torchvision `0.29.1+cu130`.
- Fine-tune toàn bộ mô hình với trọng số `IMAGENET1K_V1`, Adam, learning rate 0.0001, batch size 32, tối đa 15 epoch, patience 4, CrossEntropyLoss; không dùng class weights hay scheduler.
- Augmentation chỉ trên Train: lật ngang xác suất 0.5, xoay tối đa 10 độ, ColorJitter(0.1,0.1,0.1). Chuẩn hóa ImageNet; resize giữ tỷ lệ với padding màu 128 và nội suy LANCZOS.
- Chọn checkpoint theo Validation Macro-F1; Test chỉ đánh giá sau khi chốt run. Cấu hình chi tiết: [config.json](../results/resnet18/finetune-20261210T162516405498Z/config.json).

## Kết quả thực nghiệm

| Chỉ số | Validation (epoch 7) | Test |
|---|---:|---:|
| Accuracy | 98.11% | 97.65% |
| Macro Precision | 97.23% | 96.56% |
| Macro Recall | 96.75% | 95.74% |
| Macro-F1 | 96.91% | 96.08% |
| Loss | 0.078679 | 0.082258 |
| Số ảnh | 2858 | 2850 |

Checkpoint tốt nhất được chọn ở epoch 7. Early stopping dừng ở epoch 11 do bốn epoch liên tiếp không cải thiện Validation Macro-F1. Trên Test, mô hình dự đoán đúng 2783/2850 ảnh, sai 67 ảnh. Nguồn: [validation_metrics.json](../results/resnet18/finetune-20261210T162516405498Z/validation_metrics.json), [test_metrics.json](../results/resnet18/finetune-20261210T162516405498Z/test_metrics.json).

## Phân tích quá trình huấn luyện

![Accuracy theo epoch](../results/resnet18/finetune-20261210T162516405498Z/accuracy_curve.png)

![Loss theo epoch](../results/resnet18/finetune-20261210T162516405498Z/loss_curve.png)

![Validation Macro-F1 theo epoch](../results/resnet18/finetune-20261210T162516405498Z/macro_f1_curve.png)

Tại epoch 1, Train Accuracy đạt 85.71% và Validation Accuracy đạt 94.79%. Đến epoch 7, các giá trị lần lượt đạt 98.80% và 98.11%, trong khi Validation Macro-F1 đạt đỉnh 96.91%. Sau đó Train Accuracy tiếp tục tăng lên 99.20% ở epoch 11, nhưng Validation Macro-F1 giảm xuống 96.21%. Chênh lệch tăng nhẹ cho thấy dấu hiệu quá khớp; lựa chọn checkpoint ở epoch 7 giúp hạn chế điều này. Validation Loss nhỏ nhất ở epoch 9 (0.076916), nhưng tiêu chí lựa chọn là Macro-F1, không phải loss. Test Accuracy thấp hơn Validation Accuracy khoảng 0.46 điểm phần trăm, cho thấy kết quả trên hai tập khá gần nhau; chưa đủ để kết luận khả năng tổng quát hóa ngoài dataset. Nguồn: [history.csv](../results/resnet18/finetune-20261210T162516405498Z/history.csv).

## Phân tích lỗi theo lớp

![Confusion matrix trên tập Test](../results/resnet18/finetune-20261210T162516405498Z/confusion_matrix.png)

| Lớp có F1 thấp nhất | Precision | Recall | F1 | Số ảnh Test |
|---|---:|---:|---:|---:|
| K | 89.80% | 77.19% | 83.02% | 57 |
| P | 78.57% | 88.00% | 83.02% | 50 |
| Sâu đục thân (Rice yellow stem borer) | 89.71% | 91.04% | 90.37% | 67 |
| Bệnh Than Vàng ( False Smut ) | 100.00% | 85.71% | 92.31% | 7 |
| Sâu đục thân (Sọc nâu )( Chilo suppressalis ) | 92.86% | 93.69% | 93.27% | 111 |

Các cặp nhầm lẫn có số lượng lớn nhất (hàng là nhãn thật, cột là nhãn dự đoán):

| Nhãn thật | Nhãn dự đoán | Số ảnh |
|---|---|---:|
| K | P | 12 |
| Bệnh Gạch Nâu ( Narrow Brown Spot ) | Bệnh Đốm Nâu ( Brown spot ) | 7 |
| Sâu đục thân (Sọc nâu )( Chilo suppressalis ) | Sâu đục thân (Rice yellow stem borer) | 6 |
| Sâu đục thân (Rice yellow stem borer) | Sâu đục thân (Sọc nâu )( Chilo suppressalis ) | 6 |
| Sâu gai ( Hispa ) | Healthy | 6 |

Hai lớp K và P cùng có F1 khoảng 83.02%; nhầm lẫn K → P và P → K chiếm 17/67 lỗi. Bệnh Than Vàng có 7 ảnh Test, do đó chỉ một dự đoán sai đã làm recall giảm còn 85.71%. Các lớp có ít ảnh cần được đánh giá thận trọng. Chưa kiểm tra từng ảnh sai nên không khẳng định nguyên nhân hình thái, điều kiện chụp hay lỗi nhãn. Nguồn: [classification_report.csv](../results/resnet18/finetune-20261210T162516405498Z/classification_report.csv), [confusion_matrix.csv](../results/resnet18/finetune-20261210T162516405498Z/confusion_matrix.csv).

## So sánh với Baseline CNN

| Chỉ số Test | Baseline CNN | ResNet18 | Chênh lệch (điểm phần trăm) |
|---|---:|---:|---:|
| Accuracy | 84.63% | 97.65% | +13.02 |
| Macro Precision | 80.63% | 96.56% | +15.93 |
| Macro Recall | 77.84% | 95.74% | +17.90 |
| Macro-F1 | 78.19% | 96.08% | +17.88 |
| Loss | 0.465076 | 0.082258 | — |

Hai run có cùng dataset revision, seed, số lớp, kích thước ảnh, batch size và loại GPU. ResNet18 đạt kết quả cao hơn CNN trên Test, đặc biệt về Macro-F1. Tuy nhiên, CNN không dùng pretrained weights hay augmentation, learning rate khác (0.001 so với 0.0001), và phiên bản Pillow cũng khác. Đây là so sánh giữa hai cấu hình thực nghiệm, không phải thí nghiệm cô lập tác động của kiến trúc. MobileNetV2 aug (epoch 12) đạt Test Accuracy 98.91% và Macro-F1 98.13%; nhóm chọn MobileNetV2 dựa trên Validation Macro-F1 cao hơn (98.29% so với 96.91%) và chi phí suy luận. Xem [so sánh ba mô hình](../results/comparison/README.md). Nguồn CNN: [test_metrics.json](../results/cnn/baseline/test_metrics.json), [config.json](../results/cnn/baseline/config.json).

## Bàn giao và giới hạn
- Notebook thực nghiệm: [Colab](https://colab.research.google.com/drive/1-sCRJuAEHtXyNTC8k3wfc1X9W7BcayY_).
- Checkpoint epoch 7: [best_model.pth](https://drive.google.com/file/d/1zpariDt1wa5bMrqunDBFtdcqZnxudomP/view?usp=drivesdk); giữ trên Drive, không commit vào Git. Quyền chia sẻ với trưởng nhóm cần do chủ sở hữu xác nhận.
- Kết quả và biểu đồ: `results/resnet18/finetune-20261210T162516405498Z/`.
- Đã kiểm tra tính nhất quán giữa metrics, ma trận nhầm lẫn và lịch sử huấn luyện. Kết quả benchmark CPU của nhóm: ResNet18 median forward 82.81 ms, CNN 45.26 ms, MobileNetV2 30.87 ms (PyTorch 2.15.0+cpu, batch 1, một luồng; trung vị của ba lần đo cùng điều kiện). Không phải thời gian phản hồi web. Nguồn: [latency_cpu.json](../results/comparison/latency_cpu.json).
- Nhánh main của nhóm đã tích hợp `src/inference.py` và Grad-CAM cho ba mô hình. SHA-256 checkpoint ResNet18 trong bản xuất repository kiểm tra lại khớp `74eea26349f6615d08a5a94fb3bd06c56e1237e21e691427cd011a560350c726`. Xem [báo cáo ứng dụng](streamlit_app.md) để phân biệt kiểm thử cũ và kiểm thử bổ sung. Chưa xác minh lại cloud trong đợt này.
- Bổ sung protocol đánh giá quality/confidence trên đúng Validation rồi Test. Chưa chạy dataset thật cho protocol mới; không thay đổi kết quả ResNet18 đã báo cáo, ngưỡng mặc định ứng dụng hoặc lựa chọn mô hình của nhóm.
- Tái lập: `notebooks/03_resnet18_colab.ipynb` và `app/README.md`. Chỉ dùng Test để báo cáo cuối cùng, không dùng để lựa chọn cấu hình.
