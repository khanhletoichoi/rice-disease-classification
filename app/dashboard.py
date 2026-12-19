"""Read actual committed evaluation outputs, never manufacture metrics."""
import json
from pathlib import Path

import altair as alt
import pandas as pd
from app.evaluation_artifacts import read_latency, read_selective

METRICS = {'accuracy':'Accuracy','macro_precision':'Macro Precision','macro_recall':'Macro Recall','macro_f1':'Macro-F1'}
MODELS = {'cnn':'Baseline CNN','resnet18':'ResNet18','mobilenetv2':'MobileNetV2'}


def read_runs(root):
    root = Path(root)
    runs = {}
    for model, display in MODELS.items():
        folder = root / model
        files = sorted(folder.glob('*/test_metrics.json'))
        summary = folder / 'summary.json'
        if summary.is_file():
            try:
                selected = json.loads(summary.read_text(encoding='utf-8'))['selected_configuration']
            except (OSError, ValueError, TypeError, KeyError):
                continue
            files = [file for file in files if file.parent.name == selected]
        for file in files:
            try:
                metrics = json.loads(file.read_text(encoding='utf-8'))
                if not all(0<=float(metrics[key])<=1 for key in METRICS):
                    raise ValueError('metric outside [0,1]')
                cfg_path = file.parent/'config.json'
                config = json.loads(cfg_path.read_text(encoding='utf-8')) if cfg_path.is_file() else {}
                runs[f'{display} / {file.parent.name}'] = (file.parent, metrics, config)
            except (OSError, ValueError, TypeError, KeyError):
                continue
    return runs


def comparison(runs):
    return pd.DataFrame([{'Run':name,**{title:100*float(metrics[k]) for k,title in METRICS.items()},'Test N':metrics.get('num_samples'), 'Dataset revision':cfg.get('dataset_revision','Không ghi')} for name,(_,metrics,cfg) in runs.items()])


def comparison_chart(table):
    metrics = list(METRICS.values())
    model_names = table['Run'].str.split(' / ', n=1).str[0]
    series = model_names if model_names.is_unique else table['Run']
    data = table[metrics].assign(Model=series).melt(
        id_vars='Model', var_name='Metric', value_name='Score',
    )
    models = series.tolist()
    return alt.Chart(data).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X('Metric:N', sort=metrics, axis=alt.Axis(labelAngle=0), title=None),
        xOffset=alt.XOffset('Model:N', sort=models),
        y=alt.Y('Score:Q', title='Điểm (%)', scale=alt.Scale(domain=[0, 100])),
        color=alt.Color('Model:N', sort=models, title='Mô hình', legend=alt.Legend(orient='bottom')),
        tooltip=[alt.Tooltip('Model:N', title='Mô hình'), alt.Tooltip('Metric:N', title='Chỉ số'),
                 alt.Tooltip('Score:Q', title='Điểm (%)', format='.2f')],
    )


def render(st, root):
    runs = read_runs(root)
    st.header('Kết quả thực nghiệm')
    st.caption('So sánh Accuracy, Precision, Recall và Macro-F1 trên tập Test.')
    if not runs:
        st.info('Chưa có kết quả Test hợp lệ trong results/.')
        return
    table = comparison(runs)
    with st.container(border=True):
        st.altair_chart(comparison_chart(table), width='stretch', height=320,
                        alt='Bốn nhóm chỉ số Test, mỗi nhóm so sánh các mô hình bằng các cột liền kề.')
        st.dataframe(table, hide_index=True, width='stretch', column_config={
            'Dataset revision': None,
            **{metric: st.column_config.NumberColumn(format='%.2f%%') for metric in METRICS.values()},
        })
    if table['Dataset revision'].nunique()!=1 or 'Không ghi' in table['Dataset revision'].values or table['Test N'].nunique()!=1:
        st.warning('Cần kiểm tra cùng phiên bản dataset và tập Test trước khi so sánh.')
    latency, protocol = read_latency(root, [path for path, _, _ in runs.values()])
    if latency:
        with st.expander('Chi phí suy luận trên CPU'):
            latency_table = pd.DataFrame([
                {'Mô hình': MODELS[row['model']], 'Run': row['run'],
                 'Forward trung vị (ms)': row['median_ms']} for row in latency
            ])
            st.dataframe(latency_table, hide_index=True, width='stretch',
                         column_config={'Forward trung vị (ms)': st.column_config.NumberColumn(format='%.2f')})
            st.caption(f"Cùng CPU · {protocol['platform']} · PyTorch {protocol['torch_version']} · "
                       f"{protocol['torch_threads']} luồng · batch {protocol['batch_size']} · "
                       f"{protocol['repeats']} lần đo, mỗi lần {protocol['warmup_per_repeat']} warm-up và "
                       f"{protocol['images_per_repeat']} lượt forward. Không phải thời gian phản hồi web.")
    options = list(runs)
    preferred = next((name for name in options if name.startswith('MobileNetV2 /')), options[0])
    selected = st.selectbox('Chi tiết lần chạy', options, index=options.index(preferred),
                            filter_mode=None, required=True)
    path,metrics,cfg = runs[selected]
    cols = st.columns(4)
    for col,(key,title) in zip(cols,METRICS.items()):
        col.metric(title, f'{metrics[key]:.2%}', border=True)
    st.caption(f"Số ảnh Test: {metrics.get('num_samples','—')} · Loss: {metrics.get('loss','—')}")
    for filename,title in [('accuracy_curve.png','Accuracy'),('loss_curve.png','Loss'),('macro_f1_curve.png','Validation Macro-F1'),('confusion_matrix.png','Ma trận nhầm lẫn')]:
        if (path/filename).is_file():
            with st.expander(title,expanded=filename=='accuracy_curve.png'):
                st.image(str(path/filename))
    report = path/'classification_report.csv'
    if report.is_file():
        st.subheader('Chỉ số từng lớp')
        conditions = pd.read_csv(report, index_col=0).rename_axis('Condition').reset_index()
        st.dataframe(conditions, hide_index=True, width='stretch')
    with st.expander('Hiệu quả kiểm tra ảnh và từ chối dự đoán'):
        evaluation = read_selective(path, cfg, metrics)
        if evaluation is None:
            st.info('Chưa có kết quả đánh giá cơ chế từ chối cho run này. '
                    'Ngưỡng của giao diện vẫn là thiết lập minh họa.')
        else:
            protocol, rows = evaluation
            policy_names = {'baseline': 'Không lọc', 'quality_only': 'Lọc chất lượng',
                            'quality_confidence': 'Chất lượng + Softmax'}
            frame = pd.DataFrame([
                {'Phương án': policy_names[row['policy']], 'Chấp nhận': row['accepted'],
                 'Từ chối': row['rejected'], 'Coverage': 100 * row['coverage'],
                 'Macro-F1 (được nhận)': None if row['macro_f1_accepted'] is None else 100 * row['macro_f1_accepted'],
                 'Sai / toàn bộ': 100 * row['wrong_per_all'],
                 'Sai / được nhận': None if row['wrong_per_accepted'] is None else 100 * row['wrong_per_accepted'],
                 'Ước tính (ms/ảnh)': row['estimated_mean_ms']} for row in rows
            ])
            st.caption(f"Test · Ngưỡng chọn trên Validation: {protocol['selected_threshold']:.0%}. "
                       'Macro-F1 tính trên 21 lớp; các ảnh bị từ chối không được tính là dự đoán đúng.')
            percentages = ('Coverage', 'Macro-F1 (được nhận)', 'Sai / toàn bộ', 'Sai / được nhận')
            st.dataframe(frame, hide_index=True, width='stretch', column_config={
                **{name: st.column_config.NumberColumn(format='%.2f%%') for name in percentages},
                'Ước tính (ms/ảnh)': st.column_config.NumberColumn(format='%.2f'),
            })
            st.caption('Đánh giá trên JPEG đã xử lý 224×224. Thời gian ước tính gồm các bước đọc, '
                       'kiểm tra ảnh và dự đoán cần thiết; không gồm giao diện và Grad-CAM.')
    with st.expander('Cấu hình huấn luyện'):
        st.json(cfg)
