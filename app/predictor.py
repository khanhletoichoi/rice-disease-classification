"""Streamlit integration for shared rice checkpoint inference."""

import math

from src.dataset import load_label_mapping
from src.inference import ROOT, load_predictor, preprocess

local_predictor = load_predictor


def validate_prediction(result):
    mapping = load_label_mapping(ROOT/'config/label_mapping.json')
    rows = [result, *result.get('top3', [])]
    for row in rows:
        score = float(row['confidence'])
        if row['label'] not in mapping or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Invalid label or confidence from inference')
    return result
