"""Test-period error measures of the five models, recomputed from the exported predictions.

Definitions follow the notebook: RMSE and MAE in Sm3 per well-day over all test
days (shut-in days included); R2 over all test days and over producing days
(hrs > 0) only. Tests check these against the notebook's own test_metrics.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def rmse(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs(y - p)))


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def model_scores(pred: pd.DataFrame, well: str, fluid: str) -> pd.DataFrame:
    """One row per model for one well and fluid; the validation-selected model is flagged."""
    g = pred[(pred.well == well) & (pred.fluid == fluid)]
    if g.empty:
        raise KeyError(f"no test rows for {well} / {fluid}")
    prod = g[g.hrs > 0]
    selected = g.selected_model.iloc[0]
    rows = []
    for name, col in C.MODELS.items():
        rows.append({
            "model": name,
            "selected on validation": name == selected,
            "RMSE (Sm³)": rmse(g.actual, g[col]),
            "MAE (Sm³)": mae(g.actual, g[col]),
            "R² all test days": r2(g.actual, g[col]),
            "R² producing days": r2(prod.actual, prod[col]),
        })
    out = pd.DataFrame(rows)
    out["rank by RMSE"] = out["RMSE (Sm³)"].rank(method="min").astype(int)
    return out


def test_summary(pred: pd.DataFrame, well: str, fluid: str) -> dict:
    g = pred[(pred.well == well) & (pred.fluid == fluid)]
    return {
        "first_day": g.date.min(), "last_day": g.date.max(),
        "days": int(len(g)), "producing_days": int((g.hrs > 0).sum()),
        "shut_in_days": int((g.hrs == 0).sum()),
        "selected_model": g.selected_model.iloc[0],
    }
