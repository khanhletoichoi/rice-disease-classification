# Ứng dụng RiceCare – Khanh Nguyen

## Kiến trúc
Streamlit (nhận diện / dashboard / hướng dẫn) → kiểm tra tệp, định dạng và chất lượng → PIL RGB → adapter inference → resize giữ tỷ lệ, padding và chuẩn hóa theo checkpoint → mô hình → Softmax → ánh xạ 21 lớp → ngưỡng chấp nhận → Top-3 và Grad-CAM (CNN, MobileNetV2, ResNet18).

Checkpoint được cache theo đường dẫn, thời gian sửa và kích thước. Khi dùng checkpoint Drive trên Cloud, tải vào file tạm và kiểm tra SHA-256 trước khi chuyển vào checkpoints/. Ảnh người dùng được xử lý trong bộ nhớ của server, không được ghi vào Git hoặc gửi sang API phân loại bên ngoài. Với bản cloud, ảnh vẫn được upload lên server Streamlit.

## Chức năng mở rộng
- Kiểm tra ảnh hợp lệ (JPG/PNG, tối đa 10 MB và 25 triệu pixel). Cạnh ngắn ≥128 px; brightness 35–225, contrast ≥12, Laplacian variance ≥25 trên ảnh xám thumbnail tối đa 384 px. Các ngưỡng thực nghiệm minh họa chưa được hiệu chuẩn trên Validation; có thể từ chối nhầm ảnh hợp lệ.
- Từ chối kết luận nếu Softmax tối đa dưới 0.70 theo mặc định. Có thể điều chỉnh ngưỡng minh họa 0.50–0.95. Không coi Softmax là xác suất chẩn đoán đúng; chưa có calibration hoặc OOD detector. Không dùng tập Test để lựa chọn ngưỡng.
- Grad-CAM sử dụng gradient logit lớp mục tiêu theo tensor activation ở residual block cuối của ResNet18, lớp convolution cuối của MobileNetV2 và khối convolution thứ ba (cuối) của Baseline CNN. Lấy trung bình gradient theo chiều không gian, tổng có trọng số theo channel, ReLU, chuẩn hóa và nội suy về 224×224; chồng màu nóng lên ảnh đã padding. Heatmap là giải thích tương đối, không xác định chính xác vùng bệnh.
- Dashboard đọc các file metrics, báo cáo từng lớp và biểu đồ thực tế. Kết quả MobileNetV2 dùng run đã chốt trong `results/mobilenetv2/summary.json`.

## Inference dùng chung
Adapter trên `main` dùng `src.inference.load_predictor` của Phát cho cả ba mô hình. App mặc định nạp MobileNetV2 `aug` epoch 12. Người dùng có thể chuyển sang ResNet18 hoặc CNN. Bộ giải thích tính Grad-CAM trên cùng checkpoint và hiển thị khi nhãn top-1 khớp với bộ dự đoán chung; bản đồ có thể hiển thị khi điểm Softmax thấp hơn ngưỡng, nhưng ứng dụng vẫn từ chối kết luận.

## Kết quả kiểm thử đã ghi nhận trước đợt bổ sung

| Hạng mục | Kết quả |
|---|---|
| Shared pipeline / ResNet18 synthetic | PASS |
| Kiểm tra ảnh, từ chối, Grad-CAM, dashboard, mocked adapter và checksum | 6/6 PASS |
| Checkpoint thật ResNet18 | SHA-256 khớp, epoch 7, nạp CPU thành công |
| Ảnh Test lớp 15 | Dự đoán 15, Softmax 99.9947%, quality pass, Grad-CAM thành công |
| Ảnh Test lớp 9 | Dự đoán 9, Softmax 99.9976%, quality pass, Grad-CAM thành công |
| Ảnh Test lớp 0 | Dự đoán 0, Softmax 99.9986%, quality pass, Grad-CAM thành công |
| Dashboard | CNN 84.63% Accuracy / 78.19% Macro-F1; ResNet18 97.65% / 96.08%; MobileNetV2 aug 98.91% / 98.13% |
| Streamlit UI phiên bản mới | Kiểm thử cục bộ bằng Python 3.12, PyTorch 2.10.0+cpu và Streamlit 1.68.0. Ảnh PNG giả lập cho kết quả, ảnh mờ và tệp sai định dạng bị chặn. Dashboard hiển thị ba mô hình và trang Hướng dẫn mở được. |
| API thật của Phat Duong | Kiểm tra nạp MobileNetV2 aug epoch 12 trên CPU, bấm Phân tích ảnh và hiển thị Top-3. |
| Cloud | Đã chuẩn bị cấu hình và hướng dẫn; chưa deploy thực tế |

Ba ảnh chỉ để smoke test pipeline, không đại diện cho toàn bộ khả năng nhận diện. Kết quả Test chính thức xem [ResNet18](resnet18.md). Không công bố URL cloud khi chưa kiểm tra ứng dụng hoạt động.


## Bổ sung demo và đánh giá cơ chế từ chối (19/12/2026)

- Chọn ảnh từ 21 mẫu đã có trong `sample/` thay vì phải tải thủ công; hiển thị
  nhãn nguồn và sự khớp/không khớp của Top-1. Đây không phải phép đánh giá
  độc lập; mẫu lấy từ nguồn dataset cũ trước khi nhóm xử lý/chia lại.
- Dashboard hiển thị latency CPU có sẵn, chỉ ghép bản ghi benchmark với đúng
  model/run; phân biệt forward-only và thời gian toàn bộ ứng dụng.
- Theo đề cương, bổ sung so sánh ba phương án: không lọc, lọc chất lượng,
  lọc chất lượng + từ chối theo Softmax. `app/evaluate_selective.py` chạy mọi
  ảnh Validation, chọn ngưỡng trong 50–95% bước 5% dựa trên Macro-F1 của các
  ảnh được chấp nhận, với coverage tối thiểu 90% **trong số ảnh đã qua kiểm
  tra chất lượng** (quy tắc đề xuất trước khi chạy, không phải yêu cầu có sẵn
  của nhóm). Nếu không ngưỡng nào đạt, dừng trước Test. Khi bằng điểm F1,
  ưu tiên coverage cao hơn, rồi ngưỡng thấp hơn. Không dùng Test để chỉnh ngưỡng.
- Kết quả gồm coverage/ tỷ lệ từ chối, Macro-F1 21 lớp trên ảnh được chấp nhận
  (lớp vắng được điểm 0), tỷ lệ sai trên toàn bộ ảnh, tỷ lệ sai trong ảnh được
  chấp nhận, và thời gian xử lý ước tính. Nếu không chấp nhận ảnh nào,
  Accuracy/Macro-F1/tỷ lệ sai trong ảnh được nhận là không xác định.
- Thời gian ước tính là tổng các stage được đo cùng một lượt chạy trên CPU:
  tải/đọc/giải mã ảnh, kiểm tra chất lượng (nếu áp dụng), inference (nếu ảnh
  qua gate hoặc baseline). Không gồm Grad-CAM hay web. Dataset JPEG 224×224
  đã làm sạch nên không đại diện cho ảnh chụp ngoài thực địa, mạng chậm,
  ảnh ngoài phân bố hoặc điều kiện đầu vào kém chất lượng.
- Notebook `notebooks/04_ricecare_selective_colab.ipynb` dùng checkpoint
  ResNet18 đã huấn luyện, xuất ba file (protocol, metrics, Validation sweep)
  để copy vào thư mục `selective/` trong run ResNet18. Dashboard chỉ hiện
  kết quả nếu có file và đúng model, epoch, dataset revision, số lượng Test.

| Kiểm tra của đợt này | Trạng thái |
|---|---|
| Kiểm tra công thức / floor coverage / lựa chọn Validation / trường hợp không nhận ảnh | 5/5 PASS |
| Tìm đủ 21 mẫu / bỏ qua tên sai / phát hiện trùng mẫu | 2/2 PASS |
| Đọc latency thật / đọc artifact đúng run và từ chối artifact sai | 2/2 PASS |
| Compile các module và test Python; đối chiếu SHA-256 ResNet18 | PASS |
| Chạy lại các test PyTorch cũ và smoke test checkpoint thật mới | Chưa chạy được: môi trường thiếu PyTorch, cài dependencies thất bại |
| Streamlit UI cập nhật, Validation/Test của protocol mới | Chưa chạy thực tế; thiếu dependencies và dataset Drive trong workspace |
| Cloud | Tạm hoãn kiểm tra theo yêu cầu |

Ngưỡng UI vẫn giữ mặc định 70% (minh họa), không tự động đổi sau khi chạy
notebook; nhóm cần xem kết quả Validation và thống nhất mới thay đổi cấu hình.
Không phát sinh metrics thực nghiệm mới trong đợt này.
