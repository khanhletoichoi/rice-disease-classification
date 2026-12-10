# RiceCare – ResNet18 và Streamlit

## Chạy local

Tại thư mục gốc repo trên PowerShell, với Python 3.11 hoặc 3.12 và môi trường đã cài dependencies:

```powershell
python -m pip install -r requirements.txt
python -m tests.smoke_test
python -m tests.test_resnet18_app
python -m tests.test_app_features
python -m streamlit run app/main.py
```

Nếu Streamlit cũ, nâng cấp `python -m pip install "streamlit>=1.45,<2"`. Đặt checkpoint đáng tin cậy tại `checkpoints/best_model.pth` hoặc dùng biến môi trường `RICE_CHECKPOINT`. Mở http://localhost:8501. Không commit checkpoint, dữ liệu hoặc secrets. Chạy CPU, không cần huấn luyện lại.

Checkpoint ResNet18 đã chọn: [best_model.pth](https://drive.google.com/file/d/1zpariDt1wa5bMrqunDBFtdcqZnxudomP/view?usp=drivesdk), epoch 7, 44.83 MB, SHA-256 `74eea26349f6615d08a5a94fb3bd06c56e1237e21e691427cd011a560350c726`. Run `finetune-20261210T162516405498Z`; Accuracy 97.65%, Macro-F1 96.08%. Xem [báo cáo](../reports/resnet18.md).

## Chức năng

- Nhận diện 21 lớp; Top-3 khi backend cung cấp; hiển thị điểm Softmax, ngưỡng từ chối mặc định 0.70 (điều chỉnh từ 0.50–0.95).
- Kiểm tra dữ liệu JPG/PNG thật, 10 MB, 25 triệu pixel; kiểm tra kích thước, độ sáng, độ tương phản và độ nét bằng Laplacian. Ảnh không đạt bị chặn dự đoán. Các ngưỡng cố định chỉ là heuristic chưa hiệu chuẩn; không phải bộ phát hiện ảnh ngoài phân bố.
- Grad-CAM cho ResNet18, tính gradient của logit theo activation `layer4[-1]`. Overlay đúng hệ tọa độ ảnh đã padding 224×224. Không kết luận vị trí tổn thương từ heatmap. Nếu shared predictor trả top-1 khác local explainer, không hiển thị Grad-CAM.
- Dashboard đọc `results/<model>/<run>/test_metrics.json`, cấu hình, report và biểu đồ PNG thật. MobileNetV2 chỉ xuất hiện sau khi có results thật; không tự chọn run theo Test hay bịa số liệu.

## Handoff inference với Phat Duong

App ưu tiên `src.inference.load_predictor(checkpoint_path, device='cpu')` trả callable nhận PIL RGB image. Contract:

```python
{'label': 'Healthy', 'confidence': 0.8,
 'top3': [{'label': 'Healthy', 'confidence': 0.8}]}
```

`label` phải là key trong mapping, confidence là fraction [0,1], top3 tùy chọn tối đa 3 mục sắp xếp giảm dần, top1 khớp result. Nếu module thật không có, fallback hỗ trợ ResNet18/CNN. Nếu module tồn tại nhưng API khác hoặc thiếu dependency, báo lỗi thay vì âm thầm fallback. Không sửa file do Phat Duong sở hữu. Sau khi merge, chạy lại 3 bộ test và xác nhận UI ghi `src.inference (shared)`; kiểm tra Top-3/Grad-CAM với checkpoint do nhóm chọn. Grad-CAM hiện chỉ hỗ trợ ResNet18; checkpoint MobileNetV2 cần shared backend và cơ chế giải thích tương ứng.

## Cloud – Streamlit Community Cloud

1. Commit các file patch lên nhánh `feature/resnet18-app`; giữ results CNN/ResNet18 trên Git. Không commit file `.pth`.
2. Chỉ nếu trưởng nhóm đồng ý công khai **riêng file checkpoint**, đặt quyền Drive của file là Anyone with the link / Viewer. Không mở quyền cả dataset hoặc thư mục nhóm. Nếu không được phép chia sẻ, cần chọn giải pháp lưu model có xác thực khác; bản gdown này không hỗ trợ file private.
3. Đăng nhập https://share.streamlit.io bằng GitHub có quyền repo, Create app, chọn repo `khanhletoichoi/rice-disease-classification`, branch `feature/resnet18-app` (hoặc main sau merge), main file `app/main.py`. Đặt Python 3.12 trong Advanced settings.
4. Trong Advanced settings → Secrets, nhập:

```toml
RICE_DRIVE_FILE_ID = "1zpariDt1wa5bMrqunDBFtdcqZnxudomP"
RICE_CHECKPOINT_SHA256 = "74eea26349f6615d08a5a94fb3bd06c56e1237e21e691427cd011a560350c726"
```

Không ghi secrets vào Git. App tải qua gdown lần đầu khi thiếu local checkpoint, kiểm tra SHA-256 trước khi chuyển file và nạp bằng `weights_only=True`. Nếu đổi checkpoint, cập nhật ID và checksum đồng thời, khởi động lại với cache/file cũ được xóa. `app/requirements.txt` ưu tiên cho cloud và dùng PyTorch CPU 2.10.0 + torchvision 0.25.0 (cặp đã test logic CPU trong môi trường kiểm thử); dependency cloud/Streamlit chưa chạy thực tế. Nếu lỗi tải Drive, xác minh quyền, quota và file đúng; không tắt checksum. Local không cần gdown nếu checkpoint tồn tại.
5. Deploy, xem log, kiểm tra cả 3 trang, 3 ảnh có nhãn, ảnh lỗi, ảnh mờ và Grad-CAM; ghi lại URL thực tế. Không tuyên bố deploy thành công trước khi có URL hoạt động.

Tài liệu: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Kiểm thử đã thực hiện

- `tests.smoke_test`: PASS; `tests.test_resnet18_app`: PASS; `tests.test_app_features`: 6/6 PASS. Bridge test dùng module giả lập; download cloud dùng gdown giả lập.
- Checkpoint thật SHA-256 khớp metadata Drive; nạp CPU weights_only thành công. 3 ảnh Test cố định lấy từ lớp 15/9/0 dự đoán đúng, điểm Softmax lần lượt 99.9947%, 99.9976%, 99.9986%; quality pass và heatmap 224×224 cho cả ba. Đây là smoke test, không phải phép đánh giá độc lập hay cơ sở điều chỉnh ngưỡng.
- Dashboard đọc hai run thực tế, cùng dataset revision và Test N=2850.
- Chưa test trực tiếp UI phiên bản mới (môi trường thiếu Streamlit); chưa xác minh API thật của Phat Duong, chưa triển khai cloud hoặc thay đổi quyền Drive.
