"""Streamlit entrypoint: python -m streamlit run app/main.py"""
import hashlib
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import streamlit as st
from PIL import Image, UnidentifiedImageError
from app.predictor import load_predictor, validate_prediction
from app.quality import decode_image, assess, decide
from app.checkpoint import resolve_checkpoint
from app.dashboard import render as render_dashboard

st.set_page_config(page_title='RiceCare | Nhận diện cây lúa',page_icon='🌾',layout='wide')
st.markdown('''<style>.block-container {max-width:1120px;padding-top:2.3rem;padding-bottom:2rem;} [data-testid="stMetric"] {border:1px solid rgba(120,130,120,.25);border-radius:12px;padding:12px;} </style>''',unsafe_allow_html=True)
DISPLAY={'Healthy':'Cây lúa khỏe','K':'Thiếu kali (K)','N':'Thiếu đạm (N)','P':'Thiếu lân (P)','Tungro virus':'Bệnh vàng lùn Tungro (Tungro virus)'}
DEFAULT_CHECKPOINT = ROOT / 'checkpoints/mobilenetv2/best_model.pth'
LEGACY_CHECKPOINT = ROOT / 'checkpoints/best_model.pth'


def label(name): return DISPLAY.get(name,name)


def setting(key, default=''):
    if key in os.environ: return os.environ[key]
    try: return str(st.secrets.get(key,default))
    except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError): return default


@st.cache_resource
def cached_predictor(path,modified,size):
    return load_predictor(path,device='cpu')


@st.cache_resource
def cached_checkpoint(path,drive_id,digest):
    return resolve_checkpoint(path,drive_id,digest)


def predict_page():
    st.header('Nhận diện từ ảnh')
    st.caption('21 tình trạng · Cây khỏe, bệnh, sâu hại, thiếu dinh dưỡng')
    default = DEFAULT_CHECKPOINT
    if not default.is_file() and LEGACY_CHECKPOINT.is_file():
        default = LEGACY_CHECKPOINT
    checkpoint = ROOT / Path(setting('RICE_CHECKPOINT', str(default))).expanduser()
    drive_id = setting('RICE_DRIVE_FILE_ID')
    digest = setting('RICE_CHECKPOINT_SHA256')
    if not checkpoint.is_file() and not drive_id:
        st.warning('Chưa có checkpoint. Đặt best_model.pth trong checkpoints/mobilenetv2/ hoặc cấu hình RICE_CHECKPOINT.')
        return
    try:
        with st.spinner('Đang chuẩn bị mô hình…'):
            path = cached_checkpoint(str(checkpoint),drive_id,digest)
            stat = path.stat()
            predictor = cached_predictor(str(path.resolve()),stat.st_mtime_ns,stat.st_size)
    except Exception as exc:
        st.error(f'Không thể chuẩn bị mô hình: {type(exc).__name__}. Kiểm tra checkpoint và cấu hình.')
        return
    st.caption(f'Backend: {predictor.backend} · CPU')
    left,right = st.columns([1,1.15],gap='large')
    with left:
        uploaded = st.file_uploader('Chọn ảnh cây lúa (JPG/PNG, tối đa 10 MB)',type=['jpg','jpeg','png'])
        if not uploaded:
            st.info('Chụp ảnh rõ nét, đủ sáng, tập trung vào vùng cần nhận diện.')
            return
        data = uploaded.getvalue()
        try:
            image = decode_image(data)
            quality = assess(image)
        except (ValueError,OSError,UnidentifiedImageError,Image.DecompressionBombError) as exc:
            st.error(f'Không thể đọc ảnh: {exc}')
            return
        st.image(image,caption='Ảnh đầu vào',width='stretch')
        with st.expander('Kiểm tra chất lượng ảnh',expanded=True):
            st.write(f"Kích thước: {quality['width']} × {quality['height']} px")
            st.write(f"Độ sáng: {quality['brightness']:.1f}/255 · Độ nét (Laplacian): {quality['sharpness']:.1f}")
            if quality['passed']: st.success('Qua kiểm tra chất lượng cơ bản')
            else:
                for issue in quality['issues']: st.warning(issue)
                st.caption('Vui lòng chọn ảnh khác. Các ngưỡng chỉ là heuristic, chưa được hiệu chuẩn.')
    with right:
        threshold = st.slider('Ngưỡng chấp nhận điểm Softmax',0.50,0.95,0.70,0.05,help='Ngưỡng minh họa, chưa tối ưu trên Validation.')
        show_cam = predictor.supports_gradcam and st.checkbox('Hiển thị Grad-CAM',value=True)
        key = (hashlib.sha256(data).hexdigest(),str(path.resolve()),stat.st_mtime_ns,stat.st_size)
        if st.session_state.get('rice_key') != key:
            st.session_state.pop('rice_result',None)
            st.session_state.pop('rice_cam',None)
            st.session_state['rice_key'] = key
        if st.button('Phân tích ảnh',type='primary',disabled=not quality['passed'],width='stretch'):
            try:
                with st.spinner('Đang dự đoán…'):
                    st.session_state['rice_result'] = validate_prediction(predictor(image))
                    st.session_state.pop('rice_cam',None)
            except Exception as exc:
                st.session_state.pop('rice_result',None)
                st.error(f'Dự đoán thất bại: {type(exc).__name__}')
        result = st.session_state.get('rice_result') if quality['passed'] else None
        if result is None: return
        score = float(result['confidence'])
        accepted = decide(result,threshold)
        if accepted: st.success(f"Nhận diện sơ bộ: {label(result['label'])}")
        else: st.warning('Từ chối kết luận: điểm Softmax thấp hơn ngưỡng. Hãy chọn ảnh khác hoặc nhờ chuyên gia.')
        st.metric('Điểm Softmax cao nhất',f'{score:.2%}')
        st.progress(score)
        st.subheader('Top dự đoán tham khảo')
        for item in result.get('top3') or [result]:
            st.write(f"{label(item['label'])}: {float(item['confidence']):.2%}")
            st.progress(float(item['confidence']))
        if show_cam and accepted:
            st.subheader('Grad-CAM')
            try:
                if 'rice_cam' not in st.session_state:
                    with st.spinner('Đang tính bản đồ kích hoạt…'):
                        st.session_state['rice_cam'] = predictor.gradcam(image,result['label'])[0]
                st.image(st.session_state['rice_cam'],caption='Vùng kích hoạt trên ảnh đã padding 224 × 224',width=320)
                st.caption('Vùng màu nóng đóng góp vào logit lớp dự đoán; không phải phân vùng tổn thương hay bằng chứng chẩn đoán.')
            except Exception as exc: st.info(f'Grad-CAM chưa khả dụng cho kết quả này: {exc}')
        st.info('Điểm Softmax chưa được hiệu chuẩn; ảnh ngoài phân bố vẫn có thể có điểm cao. Kết quả không thay thế chuyên gia bảo vệ thực vật.')


st.title('RiceCare | Nhận diện tình trạng cây lúa')
st.caption('Đồ án Nhập môn Học máy · Rice Disease Classification')
page = st.sidebar.radio('Điều hướng',['Nhận diện','Dashboard','Hướng dẫn'],label_visibility='collapsed')
if page=='Dashboard': render_dashboard(st,ROOT/'results')
elif page=='Hướng dẫn':
    st.header('Hướng dẫn sử dụng')
    st.write('Chọn ảnh JPG/PNG rõ nét. Ứng dụng kiểm tra chất lượng, dự đoán và hiển thị Top-3 cùng Grad-CAM cho ResNet18. Nếu điểm dưới ngưỡng, ứng dụng không đưa kết luận.')
    st.write('Dashboard dùng kết quả Test đã lưu trong repository. Ngưỡng chất lượng và Softmax chỉ là thiết lập minh họa, không phải hệ thống xác thực bệnh ngoài thực địa.')
else: predict_page()
