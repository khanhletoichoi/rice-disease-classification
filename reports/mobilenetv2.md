# MobileNetV2

Dương Châu Phát phụ trách mô hình và mô-đun dự đoán dùng chung.

## Phương pháp

MobileNetV2 dùng các khối inverted residual, mở rộng số kênh bằng tích chập 1×1, trích xuất đặc trưng không gian bằng depthwise convolution 3×3, rồi chiếu tuyến tính về số kênh nhỏ hơn. Kết nối tắt được dùng khi kích thước đầu vào và đầu ra phù hợp. Cách tách tích chập theo kênh và trộn kênh bằng tích chập 1×1 giảm số phép tính so với tích chập thông thường cùng kích thước. [Sandler và cộng sự, CVPR 2018](https://arxiv.org/abs/1801.04381).

Mô hình khởi tạo từ trọng số ImageNet `IMAGENET1K_V2` của Torchvision, giữ dropout của bộ phân loại và thay lớp tuyến tính cuối bằng lớp 21 đầu ra. Fine-tune toàn bộ mô hình bằng Adam với learning rate 0.0001. Logits được đưa trực tiếp vào CrossEntropyLoss. Dự đoán dùng softmax để trả về nhãn, xác suất của nhãn đó và ba nhãn có điểm cao nhất.

Dùng ảnh 224×224 và chuẩn hóa ImageNet, seed 42, batch size 32, tối đa 15 epoch, early stopping sau 4 epoch liên tiếp không cải thiện Validation Macro-F1. Dữ liệu cố định gồm 13.321 Train, 2.858 Validation và 2.850 Test. Mỗi nghiệm thức bắt đầu từ cùng trọng số ImageNet và dùng cùng cách chia dữ liệu.

| Cấu hình | Augmentation trên Train | CrossEntropyLoss |
| --- | --- | --- |
| plain | Tắt | Không trọng số |
| aug | Lật ngang, xoay tối đa 10°, ColorJitter | Không trọng số |
| aug-weighted | Giống aug | Trọng số nghịch tần suất nhãn trên Train |

So sánh plain với aug để đo ảnh hưởng của augmentation, rồi so sánh aug với aug-weighted để đo ảnh hưởng của trọng số khi bật augmentation. Chọn checkpoint theo Validation Macro-F1. Chạy Test một lần cho cấu hình được chọn và phân tích các lớp thường bị nhầm từ classification report và confusion matrix.

## Chạy từ thư mục gốc của repository

Cài các gói trong `requirements.txt`. Trỏ `--dataset-root` đến thư mục gồm `label_mapping.json` và ba thư mục `train`, `validation`, `test`. Trên Colab có thể dùng `/content/drive/MyDrive/RiceProject/processed_dataset`. Dùng thư mục kết quả mới cho mỗi lần huấn luyện.

```powershell
python -m src.train_mobilenetv2 train --dataset-root ../data/processed --run-dir outputs/mobilenetv2/plain --no-augmentation
python -m src.train_mobilenetv2 train --dataset-root ../data/processed --run-dir outputs/mobilenetv2/aug
python -m src.train_mobilenetv2 train --dataset-root ../data/processed --run-dir outputs/mobilenetv2/aug-weighted --class-weights
```

Chọn cấu hình có Macro-F1 cao nhất từ `results/validation_metrics.json` của mỗi run, rồi đặt `$selected` thành đường dẫn thư mục run đó.

```powershell
python -m src.train_mobilenetv2 evaluate --dataset-root ../data/processed --run-dir $selected
```

Checkpoint nằm ở `checkpoints/best_model.pth` trong thư mục run. Streamlit dùng trực tiếp checkpoint qua biến môi trường `RICE_CHECKPOINT`. Chỉ dùng `--measure-latency` khi đo các mô hình trên cùng thiết bị và cùng cấu hình runtime.

## Kết quả thực nghiệm

| Cấu hình | Số epoch đã chạy | Epoch được chọn | Validation Accuracy | Validation Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| plain | 15 | 14 | 99.02% | 98.31583% |
| aug | 15 | 14 | 98.95% | 98.07570% |
| aug-weighted | 15 | 15 | 99.13% | 98.31793% |

Ở cấu hình không trọng số, augmentation làm Validation Macro-F1 giảm 0.24 điểm phần trăm. Khi bật augmentation, dùng trọng số lớp làm chỉ số này tăng 0.24 điểm phần trăm. So sánh này dựa trên một seed cố định.

Chọn checkpoint **aug-weighted**, epoch **15**. Trên **2.850 ảnh Test**, mô hình đạt Accuracy **98.88%**, Macro-Precision **98.05%**, Macro-Recall **98.01%** và Macro-F1 **97.98%**.

### Phân tích lỗi

Các nhầm lẫn có số mẫu cao nhất trong ma trận Test gồm:

- K được dự đoán thành P ở 10 ảnh.
- Sâu đục thân (Sọc nâu )( Chilo suppressalis ) được dự đoán thành Sâu đục thân (Rice yellow stem borer) ở 3 ảnh.
- Bệnh Gạch Nâu ( Narrow Brown Spot ) được dự đoán thành Bệnh Đốm Nâu ( Brown spot ) ở 3 ảnh.

Ba lớp có recall thấp nhất trong lần chạy này:

- K: recall 82.46% trên 57 ảnh.
- P: recall 92.00% trên 50 ảnh.
- Sâu đục thân (Sọc nâu )( Chilo suppressalis ): recall 95.50% trên 111 ảnh.

Tỷ lệ recall của các lớp ít mẫu có thể thay đổi rõ rệt chỉ từ một vài ảnh. Ma trận nhầm lẫn ghi nhận dạng lỗi theo nhãn. Muốn kết luận nguyên nhân từ hình thái hoặc chất lượng ảnh cần xem lại các ảnh dự đoán sai.

- [Kết quả của ba cấu hình](../results/mobilenetv2)
- Checkpoint được chọn lưu cục bộ tại `checkpoints/mobilenetv2/best_model.pth`.
- [Báo cáo theo lớp](../results/mobilenetv2/aug-weighted/classification_report.csv) và [ma trận nhầm lẫn](../results/mobilenetv2/aug-weighted/confusion_matrix.png)

Môi trường đã chạy trên NVIDIA GeForce RTX 4050 Laptop GPU, PyTorch 2.11.0+cu128 và scikit-learn 1.6.1. Phiên bản đầy đủ và thiết lập của mỗi nghiệm thức nằm trong `results/config.json`.

Đã kiểm tra bảng nhãn, số ảnh theo từng lớp, tên ảnh không trùng giữa các tập và ảnh RGB 224×224. Kiểm thử pipeline, suy luận ResNet18 và kiểm thử checkpoint MobileNetV2/CNN đều đạt. Hàm suy luận cũng đã nạp checkpoint thật để kiểm tra trên một ảnh Train.

Checkpoint đã được kiểm tra trên CPU. Bản checkpoint hiện lưu local tại `checkpoints/mobilenetv2/best_model.pth` vì thư mục Drive của nhóm từ chối quyền tải lên.
