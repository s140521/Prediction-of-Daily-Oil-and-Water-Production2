"""Constants shared by the data, model and UI layers.

Every value here comes from the notebook's export package (metadata.json) or
from the agreed scientific rules of the project. Nothing is tuned in the app.
"""
import os
from pathlib import Path

import pandas as pd

APP_TITLE = "ML-Based Prediction of Daily Oil and Water Production"
APP_SUBTITLE = "What did the model know, and when?"

ROOT = Path(__file__).resolve().parent.parent
# VTM_EXPORTS_DIR lets the tests run against another package before it replaces data/exports
EXPORTS_DIR = Path(os.environ.get("VTM_EXPORTS_DIR", ROOT / "data" / "exports"))

WELLS = ["F-1 C", "F-11", "F-12", "F-14", "F-15 D"]
FLUIDS = {"oil": "Oil", "wat": "Water"}

# The five evaluated per-well model families, in the notebook's order,
# mapped to their column in test_predictions.csv.
MODELS = {
    "Ridge": "pred_ridge",
    "Random Forest": "pred_random_forest",
    "SVR": "pred_svr",
    "ANN (MLP)": "pred_ann",
    "LSTM": "pred_lstm",
}

# Dates of the chronological split (metadata.json, "dates").
TEST_START = pd.Timestamp("2015-07-01")      # first test day; final models fitted on days before it
VALIDATION_START = pd.Timestamp("2015-01-01")

# Ratio-form rules (metadata.json, "targets").
RATIO_MAX = 3.0
FLOOR = {"oil": 5.0, "wat": 1.0}             # Sm3 per 24 on-stream hours

# Inputs a visitor may change in Model Senses (operating conditions of the day).
SLIDER_INPUTS = ["hrs", "choke", "whp", "wht", "dp_choke"]
INPUT_LABELS = {
    "hrs": "On-stream hours",
    "choke": "Choke opening",
    "whp": "Wellhead pressure",
    "wht": "Wellhead temperature",
    "dp_choke": "Pressure drop across the choke",
    "cum_hrs": "Cumulative on-stream hours",
}
INPUT_UNITS = {"hrs": "h", "choke": "%", "whp": "bar", "wht": "°C", "dp_choke": "bar", "cum_hrs": "h"}
PHYSICAL_LIMITS = {"hrs": (0.0, 25.0), "choke": (0.0, 100.0), "whp": (0.0, None),
                   "wht": (None, None), "dp_choke": (0.0, None)}

# Files of the package that the app never reads: they belong to analyses that
# were removed from the project (the naive / last-rate comparison).
UNUSED_FILES = {"bootstrap.csv"}
BASELINE_COLUMN_PREFIXES = ("baseline_", "naive")

# Colours (dark navy / teal / white identity).
COLORS = {
    "bg": "#0B1A2E",
    "panel": "#11243D",
    "grid": "#23395A",
    "text": "#E8EEF5",
    "muted": "#8FA3BC",
    "actual": "#FFFFFF",
    "teal": "#2BB3A3",
    "train": "rgba(143,163,188,0.10)",
    "val": "rgba(240,180,80,0.10)",
    "test": "rgba(43,179,163,0.10)",
    "warn": "#F0B450",
    # interface accents (visual only)
    "cyan": "#4FD1E8",
    "amber": "#FF9F43",
    "night": "#060E1C",
}
LAB_NAME = "Production Intelligence Lab"
MODEL_COLORS = {
    "Ridge": "#A78BFA",
    "Random Forest": "#2BB3A3",
    "SVR": "#F59E6B",
    "ANN (MLP)": "#F472B6",
    "LSTM": "#60A5FA",
}
