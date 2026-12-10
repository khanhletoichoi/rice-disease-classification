"""Run from root: python -m streamlit run app/main.py."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st
from PIL import Image, UnidentifiedImageError
from app.predictor import load_predictor, validate_prediction

st.set_page_config(page_title='Nhận diện tình trạng cây lúa', page_icon='🌾', layout='centered')

DISPLAY = {'Healthy': 'Cây lúa khỏe', 'K': 'Thiếu kali (K)', 'N': 'Thiếu đạm (N)',
           'P': 'Thiếu lân (P)', 'Tungro virus': 'Bệnh vàng lùn Tungro (Tungro virus)'}


def display_label(label):
    return DISPLAY.get(label, label)


@st.cache_resource
def cached_predictor(path, modified_ns, size):
    return load_predictor(path, device='cpu')


st.title('Nhận diện tình trạng cây lúa')
st.write('Tải ảnh cây lúa để nhận diện sơ bộ 21 tình trạng: khỏe, bệnh, sâu hại và thiếu dinh dưỡng.')
st.caption('Đồ án Học máy · Rice Disease Classification')
checkpoint = Path(os.environ.get('RICE_CHECKPOINT', str(ROOT/'checkpoints/best_model.pth'))).expanduser()
if not checkpoint.is_file():
    st.warning('Chưa có checkpoint đã huấn luyện. Hãy cấu hình RICE_CHECKPOINT hoặc đặt best_model.pth trong checkpoints/.')
    st.stop()
try:
    stat = checkpoint.stat()
    predictor = cached_predictor(str(checkpoint.resolve()), stat.st_mtime_ns, stat.st_size)
except Exception as exc:
    st.error(f'Không thể nạp mô hình: {exc}')
    st.stop()

uploaded = st.file_uploader('Chọn ảnh cây lúa', type=['jpg','jpeg','png'])
if uploaded is None:
    st.info('Chọn ảnh rõ nét, có đủ ánh sáng và tập trung vào vùng cần nhận diện.')
    st.stop()
try:
    if uploaded.size > 10 * 1024 * 1024:
        raise ValueError('Ảnh phải nhỏ hơn hoặc bằng 10 MB.')
    with Image.open(uploaded) as source:
        if source.width * source.height > 25_000_000:
            raise ValueError('Ảnh quá lớn (tối đa 25 triệu pixel).')
        source.verify()
    uploaded.seek(0)
    with Image.open(uploaded) as source:
        image = source.convert('RGB')
except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
    st.error(f'Không thể đọc ảnh: {exc}')
    st.stop()

st.image(image, caption='Ảnh đầu vào')
if st.button('Dự đoán', type='primary'):
    try:
        with st.spinner('Đang phân tích ảnh…'):
            result = validate_prediction(predictor(image))
        st.subheader('Kết quả nhận diện')
        st.write(f"**{display_label(result['label'])}**")
        score = float(result['confidence'])
        st.metric('Độ tin cậy (Softmax)', f'{score:.2%}')
        st.progress(score)
        if result.get('top3'):
            st.subheader('Ba dự đoán có điểm cao nhất')
            for item in result['top3']:
                st.write(f"{display_label(item['label'])}: {float(item['confidence']):.2%}")
                st.progress(float(item['confidence']))
        st.info('Điểm Softmax không phải xác suất chẩn đoán đúng đã được hiệu chuẩn. Kết quả chỉ hỗ trợ nhận diện sơ bộ, không thay thế chuyên gia bảo vệ thực vật.')
    except Exception as exc:
        st.error(f'Dự đoán không thành công: {exc}')
