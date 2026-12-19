# Ảnh mẫu RiceCare

Bộ mẫu gồm 21 ảnh JPG, mỗi lớp trong `config/label_mapping.json` có một ảnh.
Tên ảnh dùng dạng `<mã_lớp>_<số_thứ_tự>.jpg`, thí dụ `06_01.jpg`.

Để demo, mở [RiceCare](https://rice-disease-classification.streamlit.app/) và tải
[ảnh Đốm Nâu `06_01.jpg`](06-brown-spot/06_01.jpg). Bật **Hiển thị Grad-CAM** và
bấm **Phân tích ảnh**. Bản đồ nhiệt giải thích dự đoán đứng đầu kể cả khi điểm
thấp hơn ngưỡng kết luận. Bấm phân tích lại sau khi chuyển mô hình.

Ảnh lấy từ split `test` của [minhhungg/rice-disease-dataset](https://huggingface.co/datasets/minhhungg/rice-disease-dataset)
tại revision `c8ed15d1572a5bdcd6368cb5aa6e2b0de36a44c3`, theo [giấy phép Apache 2.0](LICENSE.txt).
Bộ mẫu dùng để thử thao tác trên web. Ảnh đến từ cùng nguồn với đồ án,
nên không dùng bộ mẫu này để báo cáo chất lượng trên dữ liệu độc lập.

| Mã lớp | Nhãn nguồn | Ảnh | Dòng nguồn |
| ---: | --- | --- | ---: |
| 00 | Bệnh Bạc lá (Bacterial leaf blight) | [00_01.jpg](00-bacterial-leaf-blight/00_01.jpg) | [8](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=8) |
| 01 | Bệnh Cháy lá ( Leaf scald ) | [01_01.jpg](01-leaf-scald/01_01.jpg) | [123](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=123) |
| 02 | Bệnh Gạch Nâu ( Narrow Brown Spot ) | [02_01.jpg](02-narrow-brown-spot/02_01.jpg) | [7](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=7) |
| 03 | Bệnh Than Vàng ( False Smut ) | [03_01.jpg](03-false-smut/03_01.jpg) | [9](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=9) |
| 04 | Bệnh lúa von (lúa đực) (Rice bakanae disease) | [04_01.jpg](04-rice-bakanae/04_01.jpg) | [239](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=239) |
| 05 | Bệnh Đạo ôn lá và cổ bông (Rice leaf and neck blast) | [05_01.jpg](05-rice-blast/05_01.jpg) | [27](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=27) |
| 06 | Bệnh Đốm Nâu ( Brown spot ) | [06_01.jpg](06-brown-spot/06_01.jpg) | [18](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=18) |
| 07 | Bệnh Đốm Vằn ( Khô vằn ) ( Sheath Blight ) | [07_01.jpg](07-sheath-blight/07_01.jpg) | [1](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=1) |
| 08 | Bọ trĩ ( Thrips ) | [08_01.jpg](08-thrips/08_01.jpg) | [3](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=3) |
| 09 | Healthy | [09_01.jpg](09-healthy/09_01.jpg) | [0](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=0) |
| 10 | K | [10_01.jpg](10-potassium-deficiency/10_01.jpg) | [91](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=91) |
| 11 | N | [11_01.jpg](11-nitrogen-deficiency/11_01.jpg) | [14](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=14) |
| 12 | P | [12_01.jpg](12-phosphorus-deficiency/12_01.jpg) | [194](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=194) |
| 13 | Rầy Nâu (Brown Plant Hopper) | [13_01.jpg](13-brown-plant-hopper/13_01.jpg) | [42](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=42) |
| 14 | Sâu cuốn lá lớn ( Rice skipper) | [14_01.jpg](14-rice-skipper/14_01.jpg) | [68](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=68) |
| 15 | Sâu cuốn lá nhỏ ( Rice leaf folder) | [15_01.jpg](15-rice-leaf-folder/15_01.jpg) | [4](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=4) |
| 16 | Sâu gai ( Hispa ) | [16_01.jpg](16-hispa/16_01.jpg) | [17](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=17) |
| 17 | Sâu năn ( Muỗi hành )(Rice Gall Midge) | [17_01.jpg](17-rice-gall-midge/17_01.jpg) | [12](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=12) |
| 18 | Sâu đục thân (Rice yellow stem borer) | [18_01.jpg](18-rice-yellow-stem-borer/18_01.jpg) | [77](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=77) |
| 19 | Sâu đục thân (Sọc nâu )( Chilo suppressalis ) | [19_01.jpg](19-striped-stem-borer/19_01.jpg) | [58](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=58) |
| 20 | Tungro virus | [20_01.jpg](20-tungro/20_01.jpg) | [19](https://huggingface.co/datasets/minhhungg/rice-disease-dataset/viewer/default/test?row=19) |
