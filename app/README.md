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

- **Nhận diện** nhận JPG/JPEG/PNG, kiểm tra kích thước, độ sáng, độ tương phản và
  độ nét. App dùng `src.inference.load_predictor` để hiển thị Top-3 và điểm
  Softmax. Ngưỡng kiểm tra ảnh và ngưỡng Softmax hiện là các thiết lập minh họa
  chưa hiệu chuẩn. Ngưỡng Softmax mặc định là 70%. Thay đổi ngưỡng chỉ thay đổi
  quyết định hiển thị kết luận sơ bộ. Có thể bật Grad-CAM cho cả ba mô hình.
  Khi có dự đoán, bản đồ nhiệt giải thích lớp đứng đầu kể cả khi điểm thấp hơn ngưỡng.
- **Dashboard** đọc kết quả Test đã lưu và dùng run `aug` đã chốt cho
  MobileNetV2. Trang **Hướng dẫn** giải thích cách chọn ảnh và đọc kết quả.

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
