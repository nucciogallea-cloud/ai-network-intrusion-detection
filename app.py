"""Offline UNSW-NB15-style intrusion detection demo.

Run from repository root: streamlit run app.py
Only load locally trained model artifacts; joblib is unsafe for untrusted files.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path('models/unified/rf_development.joblib')
REPORT_PATH = Path('reports/unified/development_comparison.json')
EXCLUDED = {'label', 'id', 'attack_cat'}
MAX_ROWS = 10_000
MAX_BYTES = 15 * 1024 * 1024

st.set_page_config(page_title='AI Network Intrusion Detection', page_icon='🛡️', layout='wide')
st.title('🛡️ AI Network Intrusion Detection')
st.caption('Offline research demo · UNSW-NB15 tabular flow records · Not a live network monitor')
st.info('This is an experimental classifier. Predictions are not verified security alerts and should not be used for operational decisions.')

if not MODEL_PATH.is_file() or not REPORT_PATH.is_file():
    st.error('Required local model/report not found. Run the unified comparison experiment first (`python -m src.compare_models --train data/raw/UNSW_NB15_training-set.csv --epochs 20 --min-recall 0.95`).')
    st.stop()

@st.cache_resource
def load_model():
    # WARNING: joblib uses pickle. Only load an artifact you generated locally and trust.
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
    report = json.loads(REPORT_PATH.read_text(encoding='utf-8'))
    threshold = float(report['models']['random_forest']['selection_metrics']['threshold'])
    if not 0 <= threshold <= 1:
        raise ValueError('Invalid model threshold')
    expected_features = list(model['preprocess'].feature_names_in_)
except Exception as exc:
    st.error(f'Unable to load the locally saved artifacts: {exc}')
    st.stop()

st.markdown(f'**Model:** Random Forest (unified experiment) · **Threshold:** `{threshold:.4f}` · **Features:** {len(expected_features)}')
with st.expander('Input format and safeguards'):
    st.write('Upload a CSV of UNSW-NB15-style tabular *flow features*. It must include the same input feature columns used during training. Optional `id`, `label`, and `attack_cat` columns are excluded from inference. No data is sent to an external API by this app.')
    st.write('Maximum upload: 15 MB; maximum records per run: 10,000. Only trusted locally trained model artifacts are loaded.')

uploaded = st.file_uploader('Upload a CSV of network-flow features', type=['csv'])
if uploaded is None:
    st.stop()
if uploaded.size > MAX_BYTES:
    st.error('File too large: upload a CSV under 15 MB.')
    st.stop()
try:
    frame = pd.read_csv(io.BytesIO(uploaded.getvalue()))
    if frame.empty:
        raise ValueError('CSV has no data rows')
    if len(frame) > MAX_ROWS:
        raise ValueError(f'Too many rows: maximum {MAX_ROWS:,}')
    if frame.columns.duplicated().any():
        raise ValueError('CSV contains duplicate column names')
    safe = frame.drop(columns=[x for x in EXCLUDED if x in frame.columns]).copy()
    missing = sorted(set(expected_features) - set(safe.columns))
    extra = sorted(set(safe.columns) - set(expected_features))
    if missing:
        raise ValueError('Missing required features: ' + ', '.join(missing[:20]) + (' ...' if len(missing) > 20 else ''))
    if extra:
        st.warning(f'Ignoring {len(extra)} extra columns not used by the model.')
    features = safe.loc[:, expected_features]
    # Convert absent numeric readings to NaN; reject nonnumeric strings instead of silently coercing.
    for name in model['preprocess'].transformers_:
        if name[0] == 'numeric':
            for col in name[2]:
                features[col] = pd.to_numeric(features[col], errors='raise')
    features = features.replace([np.inf, -np.inf], np.nan)
    attack_class_index = list(model.classes_).index(1)
    scores = model.predict_proba(features)[:, attack_class_index]
    predictions = np.where(scores >= threshold, 'Attack', 'Normal')
except Exception as exc:
    st.error(f'Could not analyze the CSV: {exc}')
    st.stop()

results = pd.DataFrame({'row': np.arange(1, len(scores) + 1), 'prediction': predictions, 'attack_score': scores.round(5)})
a, b, c = st.columns(3)
a.metric('Flow records', f'{len(results):,}')
b.metric('Predicted attacks', f'{(predictions == "Attack").sum():,}')
c.metric('Predicted normal', f'{(predictions == "Normal").sum():,}')
st.subheader('Predictions')
st.dataframe(results, use_container_width=True, hide_index=True)
st.download_button('Download predictions CSV', data=results.to_csv(index=False).encode('utf-8'), file_name='intrusion_predictions.csv', mime='text/csv')
st.caption('The attack score is a model output, not a calibrated real-world probability of an attack. This demo does not inspect raw PCAP files.')
