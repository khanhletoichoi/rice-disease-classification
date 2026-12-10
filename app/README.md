# Bàn giao Khanh Nguyen — ResNet18 và Streamlit

## 1. Huấn luyện Colab (khuyến nghị)
1. Upload `rice-resnet18-colab-source.zip` lên MyDrive (ZIP giải nén thẳng ra src/).
2. Mở `notebooks/03_resnet18_colab.ipynb` trên Colab, chọn GPU và chạy lần lượt.
3. Kiểm tra quyền đọc `MyDrive/processed_dataset` (lối tắt dataset nhóm; điều chỉnh nếu dùng vị trí khác) và ghi `MyDrive/RiceTrainingOutputs/resnet18`.
4. Chọn run theo validation Macro-F1, đánh giá Test cuối cùng. Không dùng Test để tuning.
5. Tải `resnet18-results.zip` từ run đã chọn, giải nén vào `results/resnet18/<run>/`.
6. Chia sẻ `checkpoints/best_model.pth` qua Drive với trưởng nhóm; không commit checkpoint.
7. Hoàn thiện `reports/resnet18.md` bằng metrics, biểu đồ và phân tích thật.

Có thể chạy bằng CLI từ thư mục gốc (sửa đường dẫn):

```sh
python -m src.train_resnet18 train --dataset-root /path/to/processed_dataset --run-dir /path/to/new-run --device cuda
python -m src.train_resnet18 evaluate --dataset-root /path/to/processed_dataset --run-dir /path/to/new-run --device cuda
```

Chỉ chạy lệnh evaluate sau khi chốt run. `--batch-size 16` nếu GPU thiếu RAM;
`--no-augmentation` hoặc `--class-weights` cho thí nghiệm riêng, `--lr` để đổi LR.
Các lần chạy phải dùng thư mục khác nhau. CLI không resume optimizer.

## 2. Chạy app trên Windows PowerShell

Tải checkpoint đã chọn từ Drive và đặt vào thư mục của mô hình tương ứng.
Git theo dõi cấu trúc thư mục, còn các tệp trọng số được lưu trên Drive và
trên máy chạy ứng dụng.

```text
checkpoints/
├── cnn/best_model.pth
├── mobilenetv2/best_model.pth
└── resnet18/best_model.pth
```
Tại thư mục gốc repo:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m tests.smoke_test
.\.venv\Scripts\python.exe -m tests.test_resnet18_app
$env:RICE_CHECKPOINT = (Resolve-Path '.\checkpoints\resnet18\best_model.pth').Path
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

Để thử CNN, đổi `resnet18` thành `cnn` trong đường dẫn. App mặc định tìm
`checkpoints/best_model.pth` nếu chưa đặt `RICE_CHECKPOINT`.
Dùng checkpoint từ lần huấn luyện của nhóm. App chạy trên CPU.
Mở `http://localhost:8501`. Test upload ảnh lúa, xem nhãn, confidence, top-3,
thử ảnh không hợp lệ và checkpoint thiếu. Không dùng checkpoint ngẫu nhiên để demo chất lượng.

## 3. Thỏa thuận với Phat Duong
API đề xuất: `src.inference.load_predictor(checkpoint_path, device='cpu')`
trả về callable nhận PIL RGB Image và trả về dict:

```python
{'label': '<key chính xác trong label_mapping.json>',
 'confidence': 0.8,
 'top3': [{'label': '<key>', 'confidence': 0.8}]}  # top3 tùy chọn, tối đa 3 mục
```

Confidence là số 0..1, không phải %. Ví dụ trên chỉ minh họa cấu trúc, không phải
kết quả. Nếu API cuối khác, sửa `app/predictor.py` để gọi đúng API, không sửa module
của Phat Duong. Khi chưa có shared module, fallback chỉ hỗ trợ CNN và ResNet18.

## 4. Git workflow
Giải nén ZIP bổ sung vào repo hiện có. Tạo nhánh từ origin/main khi working tree sạch:

```sh
git fetch origin
git switch -c feature/resnet18-app origin/main
# Sau đó chép file bổ sung từ ZIP vào đúng thư mục.
git add app/ src/models/resnet18.py src/train_resnet18.py notebooks/03_resnet18_colab.ipynb tests/test_resnet18_app.py reports/resnet18.md reports/streamlit_app.md
git commit -m "feat: add ResNet18 training and Streamlit app"
git push -u origin feature/resnet18-app
```

Nếu nhánh đã tồn tại, switch sang nhánh đó rồi cập nhật từ origin/main theo
CONTRIBUTING.md. Mở PR và yêu cầu trưởng nhóm review; không push thẳng main.
Sau khi train, add thư mục kết quả run được chọn và cập nhật báo cáo bằng commit riêng.

## 5. Trạng thái
- PASS: shared smoke test; ResNet18 forward/backward; checkpoint roundtrip;
  preprocessing, top-3, nhãn sai bị từ chối, adapter CNN/ResNet18 theo thiết kế
  (test tự động hiện kiểm ResNet18; không có checkpoint CNN thật).
- Hoàn thành training và đánh giá ResNet18 trên Tesla T4: run `finetune-20261210T162516405498Z`, epoch tốt nhất 7, Test Accuracy 97.65%, Macro-F1 96.08%. Xem [báo cáo](../reports/resnet18.md).
- Checkpoint: [best_model.pth](https://drive.google.com/file/d/1zpariDt1wa5bMrqunDBFtdcqZnxudomP/view?usp=drivesdk). Không commit trọng số; xác nhận quyền truy cập với trưởng nhóm.
- Chưa thực hiện: kiểm thử Streamlit UI với checkpoint thật, tích hợp module của Phat Duong, triển khai cloud.
- Proposal rộng hơn TASKS.md: Grad-CAM, kiểm soát chất lượng ảnh/ngưỡng từ chối
  có hiệu chỉnh, dashboard, mô tả chi tiết từng lớp. Cần phối hợp nhóm nếu các
  hạng mục đó vẫn bắt buộc. Không tuyên bố hoàn thành khi chưa kiểm chứng.
