"""Streamlit entrypoint: python -m streamlit run app/main.py."""
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st
from PIL import Image, UnidentifiedImageError

from app.checkpoint import resolve_checkpoint
from app.dashboard import MODELS, render as render_dashboard
from app.demo_samples import discover_samples
from src.dataset import load_label_mapping
from app.predictor import load_predictor
from app.quality import assess, decode_image, decide

DISPLAY = {
    'Healthy': 'Cây lúa khỏe',
    'K': 'Thiếu kali (K)',
    'N': 'Thiếu đạm (N)',
    'P': 'Thiếu lân (P)',
    'Tungro virus': 'Bệnh vàng lùn Tungro (Tungro virus)',
}
DEFAULT_MODEL = 'mobilenetv2'
MODEL_OPTIONS = ('mobilenetv2', 'resnet18', 'cnn')
CHECKPOINTS = {model: ROOT / 'checkpoints' / model / 'best_model.pth' for model in MODELS}
LEGACY_CHECKPOINT = ROOT / 'checkpoints/best_model.pth'


def label(name):
    return DISPLAY.get(name, name)


def setting(key):
    if key in os.environ:
        return os.environ[key]
    try:
        return str(st.secrets.get(key, ''))
    except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
        return ''


@st.cache_resource
def cached_predictor(path, modified_ns, size):
    return load_predictor(path, device='cpu')


@st.cache_resource
def cached_checkpoint(path, drive_id, digest, version):
    return resolve_checkpoint(path, drive_id, digest)


def prepare_predictor(checkpoint, drive_id='', digest=''):
    if checkpoint.is_file():
        stat = checkpoint.stat()
        version = (stat.st_mtime_ns, stat.st_size)
    else:
        version = None
    path = cached_checkpoint(str(checkpoint), drive_id, digest, version).resolve()
    stat = path.stat()
    return path, stat, cached_predictor(str(path), stat.st_mtime_ns, stat.st_size)


def checkpoint_settings():
    path = CHECKPOINTS[DEFAULT_MODEL]
    if not path.is_file() and LEGACY_CHECKPOINT.is_file():
        path = LEGACY_CHECKPOINT
    override = setting('RICE_CHECKPOINT')
    if override:
        path = (ROOT / Path(override).expanduser()).resolve()
    drive_id = setting('RICE_DRIVE_FILE_ID')
    digest = setting('RICE_CHECKPOINT_SHA256')
    model = next((name for name, candidate in CHECKPOINTS.items() if candidate == path), None)
    if model is None:
        # An existing deployment may point to a custom filename for any of the three models.
        _, _, predictor = prepare_predictor(path, drive_id, digest)
        model = predictor.model_name
    return model, path, drive_id, digest


def clear_prediction():
    st.session_state.pop('rice_result', None)
    st.session_state.pop('rice_cam', None)


def render_result(result, threshold, show_cam, predictor, image):
    score = float(result['confidence'])
    accepted = decide(result, threshold / 100)
    if accepted:
        st.success(f"Nhận diện sơ bộ · {label(result['label'])}")
    else:
        st.warning(f'Chưa đủ điểm để kết luận. Điểm cao nhất {score:.2%}, ngưỡng {threshold}%.')
    st.metric('Điểm Softmax cao nhất', f'{score:.2%}', border=True)
    st.subheader('Top-3 dự đoán tham khảo', anchor=False)
    for item in result.get('top3') or [result]:
        probability = float(item['confidence'])
        st.progress(probability, text=f"{label(item['label'])} · {probability:.2%}")
    if show_cam:
        with st.expander('Vùng ảnh mô hình chú ý · Grad-CAM', expanded=True):
            if not accepted:
                st.caption('Bản đồ giải thích dự đoán đứng đầu. Điểm chưa đạt ngưỡng kết luận.')
            try:
                if 'rice_cam' not in st.session_state:
                    with st.spinner('Đang tính bản đồ nhiệt…'):
                        st.session_state['rice_cam'] = predictor.gradcam(image, result['label'])[0]
                st.image(st.session_state['rice_cam'], caption='Bản đồ nhiệt trên ảnh đã đệm 224 × 224', width=320)
                st.caption('Vùng màu nóng đóng góp vào dự đoán của mô hình. Kết quả nhận diện chỉ mang tính tham khảo.')
            except Exception as exc:
                st.info(f'Grad-CAM chưa khả dụng cho kết quả này ({type(exc).__name__}).')
    st.caption('Điểm Softmax chưa được hiệu chuẩn thành xác suất chẩn đoán đúng.')


def predict_page():
    st.header('Nhận diện từ ảnh', anchor=False)
    st.caption('21 tình trạng · Cây khỏe, bệnh, sâu hại và thiếu dinh dưỡng')
    try:
        default, configured_path, drive_id, digest = checkpoint_settings()
    except Exception as exc:
        st.error(f'Không thể nạp checkpoint đã cấu hình ({type(exc).__name__}).')
        return

    with st.container(border=True):
        model = st.segmented_control(
            'Mô hình nhận diện', MODEL_OPTIONS, format_func=MODELS.__getitem__,
            default=default, required=True, key='rice_model', on_change=clear_prediction,
        )
    if model == default:
        checkpoint = configured_path
    else:
        checkpoint = CHECKPOINTS[model]
        drive_id = digest = ''
    input_col, output_col = st.columns([1, 1.15], gap='large')
    image = quality = data = None
    sample_label = None
    with input_col, st.container(border=True):
        st.subheader('Ảnh đầu vào', anchor=False)
        mapping = load_label_mapping(ROOT / 'config/label_mapping.json')
        names = {index: name for name, index in mapping.items()}
        try:
            samples = discover_samples(ROOT / 'sample', mapping)
        except ValueError as exc:
            st.warning(f'Không thể dùng bộ ảnh mẫu ({exc}).')
            samples = {}
        source = st.radio('Nguồn ảnh', ['Tải ảnh lên', 'Ảnh mẫu có sẵn'],
                          horizontal=True, key='rice_source', on_change=clear_prediction) if samples else 'Tải ảnh lên'
        if source == 'Ảnh mẫu có sẵn':
            sample_ids = sorted(samples)
            selected_id = st.selectbox('Chọn ảnh mẫu', sample_ids,
                                       index=sample_ids.index(6) if 6 in samples else 0,
                                       format_func=lambda i: label(names[i]),
                                       key='rice_sample', on_change=clear_prediction)
            sample_label = names[selected_id]
            try:
                data = samples[selected_id].read_bytes()
            except OSError:
                st.error('Không thể đọc ảnh mẫu. Hãy chọn ảnh khác hoặc tải ảnh lên.')
            st.caption(f'Nhãn nguồn: {label(sample_label)}. Ảnh dùng để demo, không phải bộ Test độc lập.')
        else:
            uploaded = st.file_uploader('Chọn ảnh cây lúa (JPG/PNG, tối đa 10 MB)',
                                        type=['jpg', 'jpeg', 'png'], on_change=clear_prediction)
            if uploaded is not None:
                data = uploaded.getvalue()
        if data is not None:
            try:
                image = decode_image(data)
                quality = assess(image)
            except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
                st.error(f'Không thể đọc ảnh ({exc})')
        if quality is not None:
            st.image(image, width='stretch')
            if quality['passed']:
                st.badge('Ảnh qua kiểm tra cơ bản', icon=':material/check_circle:', color='green')
            for issue in quality['issues']:
                st.warning(issue)
            with st.expander('Chi tiết chất lượng ảnh'):
                st.write(f"Kích thước {quality['width']} × {quality['height']} px")
                st.write(f"Độ sáng {quality['brightness']:.1f}/255 · Độ nét {quality['sharpness']:.1f}")

    with output_col, st.container(border=True):
        st.subheader('Kết quả nhận diện', anchor=False)
        st.badge(MODELS[model], color='green')
        try:
            with st.spinner(f'Đang chuẩn bị {MODELS[model]}…'):
                path, stat, predictor = prepare_predictor(checkpoint, drive_id, digest)
                if predictor.model_name != model:
                    raise ValueError('Checkpoint ghi kiến trúc khác với mô hình được chọn.')
        except FileNotFoundError:
            st.warning(f'Chưa có checkpoint cho {MODELS[model]}. Chọn mô hình khác hoặc bổ sung file {checkpoint.name}.')
            return
        except Exception as exc:
            st.error(f'Không thể nạp {MODELS[model]} ({type(exc).__name__}). Kiểm tra checkpoint hoặc chọn mô hình khác.')
            return
        with st.expander('Ngưỡng chấp nhận và tùy chọn'):
            threshold = st.slider('Điểm Softmax tối thiểu (%)', 50, 95, 70, 5, key='rice_threshold')
            st.caption('Mặc định 70%. Ngưỡng cao hơn sẽ khiến app từ chối nhiều ảnh hơn. '
                       'Top-3 và điểm của từng lớp giữ nguyên khi bạn đổi ngưỡng.')
            show_cam = predictor.supports_gradcam and st.checkbox('Hiển thị Grad-CAM', value=True)
        if quality is None:
            clear_prediction()
            st.info('Tải ảnh rõ nét, đủ sáng để xem kết quả.')
            return

        key = (hashlib.sha256(data).hexdigest(), str(path), stat.st_mtime_ns, stat.st_size)
        if st.session_state.get('rice_key') != key:
            clear_prediction()
            st.session_state['rice_key'] = key
        if st.button('Phân tích ảnh', type='primary', disabled=not quality['passed'], width='stretch'):
            clear_prediction()
            try:
                with st.spinner('Đang dự đoán…'):
                    st.session_state['rice_result'] = predictor(image)
            except Exception as exc:
                st.error(f'Dự đoán thất bại ({type(exc).__name__}).')
        if quality['passed'] and 'rice_result' in st.session_state:
            result = st.session_state['rice_result']
            render_result(result, threshold, show_cam, predictor, image)
            if sample_label is not None:
                matches = result['label'] == sample_label
                st.caption(f"Nhãn Top-1 {'khớp' if matches else 'không khớp'} với nhãn nguồn của ảnh mẫu. "
                           'Không suy ra Accuracy từ một ảnh.')


st.set_page_config(page_title='RiceCare | Nhận diện cây lúa', page_icon='🌾', layout='wide')
st.sidebar.title('RiceCare')
if st.sidebar.button('Trang chủ', icon=':material/home:', width='stretch'):
    st.session_state['rice_page'] = 'Dashboard'
page = st.sidebar.radio('Điều hướng', ['Dashboard', 'Nhận diện', 'Hướng dẫn'], key='rice_page')
if page == 'Dashboard':
    render_dashboard(st, ROOT / 'results')
elif page == 'Nhận diện':
    predict_page()
else:
    st.header('Hướng dẫn sử dụng', anchor=False)
    st.markdown('''
1. Mở **Nhận diện**, chọn một mô hình, tải ảnh cây lúa JPG/PNG rõ nét hoặc chọn **Ảnh mẫu có sẵn**.
2. Bấm **Phân tích ảnh** để xem ba lớp có điểm Softmax cao nhất. Bật **Hiển thị Grad-CAM** để xem bản đồ nhiệt của dự đoán đứng đầu.
3. Giữ ngưỡng mặc định **70%** khi demo. Nếu điểm cao nhất thấp hơn ngưỡng, app thông báo chưa đủ điểm kết luận. Top-3 và Grad-CAM vẫn dùng được để tham khảo.
''')
    st.caption('Ngưỡng chất lượng ảnh và Softmax hiện là các thiết lập minh họa, chưa được hiệu chuẩn trên Validation.')
