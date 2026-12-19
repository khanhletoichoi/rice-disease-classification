# RiceCare · Ứng dụng Streamlit

## Chạy trên máy

Từ thư mục gốc repo, dùng Python 3.12 và cài phụ thuộc dành cho app.
`app/requirements.txt` khóa phiên bản Streamlit và cặp PyTorch/Torchvision CPU.

```powershell
python -m pip install -r app/requirements.txt
python -m streamlit run app/main.py
```

Mở `http://localhost:8501`. App mở Dashboard trước. Trong **Nhận diện**, chọn
**MobileNetV2**, **ResNet18** hoặc **Baseline CNN**. Mỗi mô hình dùng file
`checkpoints/<tên_mô_hình>/best_model.pth`. App chọn **MobileNetV2 aug, epoch 12**
theo mặc định. Có thể đặt `RICE_CHECKPOINT` để thay checkpoint mặc định.
Ví dụ, sau khi tải checkpoint ResNet18 từ Drive vào máy:

```powershell
$env:RICE_CHECKPOINT = (Resolve-Path '.\checkpoints\resnet18\best_model.pth').Path
python -m streamlit run app/main.py
```

Đặt file trọng số CNN và ResNet18 tại `checkpoints/cnn/` và
`checkpoints/resnet18/` để chuyển mô hình từ giao diện. Checkpoint ResNet18 được bàn giao ở
[Drive](https://drive.google.com/file/d/1zpariDt1wa5bMrqunDBFtdcqZnxudomP/view?usp=drivesdk).
Notebook huấn luyện và kết quả của run đã chọn nằm trong
[báo cáo ResNet18](../reports/resnet18.md) và
[báo cáo MobileNetV2](../reports/mobilenetv2.md).

## Chức năng và kiểm thử

- **Nhận diện** nhận JPG/JPEG/PNG hoặc chọn trực tiếp từ 21 ảnh mẫu có nhãn nguồn trong `sample/`, kiểm tra kích thước, độ sáng, độ tương phản và
  độ nét. App dùng `src.inference.load_predictor` để hiển thị Top-3 và điểm
  Softmax. Ngưỡng kiểm tra ảnh và ngưỡng Softmax hiện là các thiết lập minh họa
  chưa hiệu chuẩn. Ngưỡng Softmax mặc định là 70%. Thay đổi ngưỡng chỉ thay đổi
  quyết định hiển thị kết luận sơ bộ. Có thể bật Grad-CAM cho cả ba mô hình.
  Khi có dự đoán, bản đồ nhiệt giải thích lớp đứng đầu kể cả khi điểm thấp hơn ngưỡng.
- **Dashboard** đọc kết quả Test đã lưu và dùng run `aug` đã chốt cho
  MobileNetV2, hiện bảng latency CPU khớp run từ benchmark chung; nếu đã chạy đánh giá Quality/Confidence, hiển thị bảng ba phương án trong chi tiết run. Trang **Hướng dẫn** giải thích cách chọn ảnh và đọc kết quả.

```powershell
python -m tests.test_resnet18_app
python -m tests.test_app_features
```

Để chạy thêm `python -m tests.smoke_test`, cài các thư viện đánh giá trong
`requirements.txt` cùng bộ phụ thuộc của app.

## Cấu hình Streamlit Community Cloud

1. Đăng nhập bằng tài khoản GitHub có quyền quản trị repo và cấp cho Streamlit
   quyền đọc repo riêng tư. Trong **Create app**, chọn
   `khanhletoichoi/rice-disease-classification`, nhánh `main` và
   entrypoint `app/main.py`. Chọn **Python 3.12** trong **Advanced settings**.
2. App mặc định dùng checkpoint MobileNetV2 có trong repo. Nếu muốn ghi rõ
   đường dẫn, đặt trong **Secrets**:

   ```toml
   RICE_CHECKPOINT = "checkpoints/mobilenetv2/best_model.pth"
   ```

   Dùng `RICE_CHECKPOINT_SHA256` nếu cần xác minh checkpoint khi nạp. Bộ tải
   Drive tùy chọn cần cả `RICE_DRIVE_FILE_ID` và SHA-256 của checkpoint. Giữ
   thông tin xác thực trong phần cấu hình của môi trường chạy.
3. Sau khi build xong, kiểm tra ba trang, ảnh hợp lệ, ảnh mờ và tệp lỗi. Bật
   **Public** trong **Sharing** và thử URL bằng cửa sổ ẩn danh trước khi ghi
   vào báo cáo.

[Hướng dẫn tạo app](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
và [quyền xem](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app).


## Kiểm thử demo trước khi trình bày

Chạy tại root sau khi cài dependencies:

```powershell
python -m unittest -v tests.test_selective_evaluation tests.test_demo_samples tests.test_evaluation_artifacts
python -m tests.test_app_demo
python -m tests.test_app_features
python -m tests.test_resnet18_app
python -m tests.smoke_test
```

`test_app_demo` kiểm tra checkpoint thật của ba mô hình, Top-3, Grad-CAM và
chạy lại inference; có thể dự đoán sai nhãn ảnh mẫu mà pipeline vẫn hoạt động.
Không dùng kết quả của một ảnh mẫu để kết luận Accuracy.

Demo UI: Dashboard → chọn run ResNet18 → xem curves, confusion matrix, latency;
chuyển Nhận diện → ảnh mẫu Đốm Nâu hoặc ảnh khác qua quality gate → chọn
ResNet18 → Phân tích → Top-3, Grad-CAM → đổi ngưỡng → đổi mô hình và phân tích
lại → tải ảnh mờ / ảnh lỗi để minh họa kiểm soát đầu vào. Nếu ảnh mẫu không
qua quality gate, chọn ảnh khác; không vô hiệu hóa kiểm tra chỉ để demo.
Giải thích rằng ảnh mẫu đến từ cùng nguồn dữ liệu, không phải độc lập.
Các tính năng UI mới cần được thử trực tiếp trên Streamlit sau khi cài.

## Đánh giá tính năng kiểm tra chất lượng và ngưỡng tin cậy

Chạy sau khi chọn checkpoint, không huấn luyện lại. Ví dụ với ResNet18:

```powershell
python -m app.evaluate_selective --dataset "D:\RiceProject\processed_dataset" --checkpoint checkpoints/resnet18/best_model.pth --output results/resnet18/finetune-20261210T162516405498Z/selective --threads 2
```

Sửa đường dẫn dataset theo nơi lưu thực tế. Output phải là thư mục mới, tránh
ghi đè kết quả. Với MobileNetV2 đã chọn, thay checkpoint bằng
`checkpoints/mobilenetv2/best_model.pth` và output bằng
`results/mobilenetv2/aug/selective`. Có thể chạy trên Colab theo notebook
`notebooks/04_ricecare_selective_colab.ipynb` (cần source ZIP và file checkpoint
trên Drive). Số mẫu, 21 lớp và mapping phải khớp dataset đã xử lý.

- Lựa chọn ngưỡng chỉ trên Validation 2.858 ảnh, từ 0.50 đến 0.95 cách 0.05.
- Tiêu chí đề xuất: tối đa hóa Macro-F1 trên ảnh chấp nhận với coverage tối
  thiểu 90% *trong số ảnh qua quality gate*; sau đó mới chạy Test 2.850 ảnh.
  Nếu không đạt floor, dừng và xem xét Validation; không dùng Test để sửa ngưỡng.
- `protocol.json`: model, epoch, checksum, ngưỡng, điều kiện đo.
  `validation_thresholds.csv`: sweep Validation.
  `metrics.json`: ba phương án trên Validation và Test. Copy cả ba file vào
  thư mục `selective/` của đúng run; commit các file nhỏ đó, không commit trọng số.
- Kết quả Test trong dashboard không phải độ chính xác của ảnh chụp ngoài thực địa.
  Đọc Macro-F1 trên ảnh chấp nhận cùng coverage/ tỷ lệ từ chối và tỷ lệ lỗi còn lại.
  Không tự động đổi ngưỡng UI 70% trước khi nhóm xem kết quả Validation.
