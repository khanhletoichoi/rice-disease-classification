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

## Kết quả thực nghiệm (Google Colab T4)

Ba cấu hình dùng seed 42, batch size 32, learning rate 0.0001, tối đa 15 epoch và early stopping patience 4. Chọn cấu hình theo Validation Macro-F1; chỉ đánh giá Test một lần trên cấu hình được chọn.

| Cấu hình | Epoch tốt nhất | Validation Accuracy | Validation Macro-F1 |
| --- | ---: | ---: | ---: |
| plain | 6 | 98.57% | 97.66% |
| aug | 12 | 99.09% | 98.29% |
| aug-weighted | 9 | 98.95% | 98.17% |

Chọn checkpoint **aug**, epoch **12**. Trên **2.850 ảnh Test**, cấu hình này đạt Accuracy **98.91%**, Macro-Precision **98.14%**, Macro-Recall **98.15%** và Macro-F1 **98.13%**. Kết quả chi tiết, cấu hình, lịch sử, biểu đồ và báo cáo phân loại nằm trong [thư mục kết quả](../results/mobilenetv2); bản tóm tắt là [summary.json](../results/mobilenetv2/summary.json).

Thí nghiệm chạy trên GPU **Tesla T4** với PyTorch **2.14.1+cu130**. Checkpoint được chọn lưu cục bộ tại `checkpoints/mobilenetv2/best_model.pth`; theo quy ước dự án, checkpoint không được commit lên Git.
