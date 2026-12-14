"""Read actual committed evaluation outputs, never manufacture metrics."""
import json
from pathlib import Path
import pandas as pd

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


def render(st, root):
    runs = read_runs(root)
    st.header('Kết quả thực nghiệm')
    st.caption('So sánh Accuracy, Precision, Recall và Macro-F1 trên tập Test.')
    if not runs:
        st.info('Chưa có kết quả Test hợp lệ trong results/.')
        return
    table = comparison(runs)
    model_names = table['Run'].str.split(' / ', n=1).str[0]
    chart = table[list(METRICS.values())].set_axis(model_names if model_names.is_unique else table['Run'])
    chart.index.name = 'Mô hình'
    with st.container(border=True):
        st.bar_chart(chart, y_label='Điểm (%)', stack=False, height=300)
        st.dataframe(table, hide_index=True, width='stretch', column_config={
            'Dataset revision': None,
            **{metric: st.column_config.NumberColumn(format='%.2f%%') for metric in METRICS.values()},
        })
    if table['Dataset revision'].nunique()!=1 or 'Không ghi' in table['Dataset revision'].values or table['Test N'].nunique()!=1:
        st.warning('Cần kiểm tra cùng phiên bản dataset và tập Test trước khi so sánh.')
    preferred = next((name for name in runs if name.startswith('MobileNetV2 /')),next(iter(runs)))
    selected = st.selectbox('Chi tiết lần chạy',list(runs),index=list(runs).index(preferred))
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
        st.dataframe(pd.read_csv(report),hide_index=True,width='stretch')
    with st.expander('Cấu hình huấn luyện'):
        st.json(cfg)
