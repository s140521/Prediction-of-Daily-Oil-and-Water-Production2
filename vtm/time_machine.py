"""Chart data for the Time Machine tab. Pure pandas; no plotting here."""
from __future__ import annotations

import pandas as pd

from . import config as C
from .data_io import Package

SET_LABELS = {"train": "Training", "val": "Validation", "test": "Test"}


def measured_history(pkg: Package, well: str, fluid: str,
                     start=None, end=None) -> pd.DataFrame:
    """Measured daily volume of every modelled day (training, validation and test)."""
    mt = pkg.modelling
    g = mt[mt.well == well][["date", "set", "hrs", f"{fluid}_vol"]].rename(columns={f"{fluid}_vol": "actual"})
    if start is not None:
        g = g[g.date >= pd.Timestamp(start)]
    if end is not None:
        g = g[g.date <= pd.Timestamp(end)]
    g = g.assign(period=g["set"].map(SET_LABELS))
    return g.reset_index(drop=True)


def model_estimates(pkg: Package, well: str, fluid: str, models=None,
                    start=None, end=None) -> pd.DataFrame:
    """Exported test-period estimates in long form: date, model, estimate, selected."""
    models = list(C.MODELS) if models is None else list(models)
    unknown = set(models) - set(C.MODELS)
    if unknown:
        raise KeyError(f"unknown models: {sorted(unknown)}")
    p = pkg.predictions
    g = p[(p.well == well) & (p.fluid == fluid)]
    if start is not None:
        g = g[g.date >= pd.Timestamp(start)]
    if end is not None:
        g = g[g.date <= pd.Timestamp(end)]
    sel = g.selected_model.iloc[0] if len(g) else None
    long = g.melt(id_vars=["date"], value_vars=[C.MODELS[m] for m in models],
                  var_name="column", value_name="estimate")
    inv = {v: k for k, v in C.MODELS.items()}
    long["model"] = long["column"].map(inv)
    long["selected"] = long["model"] == sel
    return long[["date", "model", "estimate", "selected"]].sort_values(["model", "date"]).reset_index(drop=True)


def periods(pkg: Package, well: str) -> pd.DataFrame:
    """First and last modelled day of each period for one well (for shading)."""
    g = pkg.modelling[pkg.modelling.well == well]
    out = g.groupby("set").date.agg(["min", "max"]).reindex(["train", "val", "test"]).reset_index()
    out["period"] = out["set"].map(SET_LABELS)
    return out


def day_snapshot(pkg: Package, well: str, fluid: str, date) -> dict:
    """Everything shown for one test day: measured volume, the five estimates, the day's inputs."""
    date = pd.Timestamp(date)
    p = pkg.predictions
    row = p[(p.well == well) & (p.fluid == fluid) & (p.date == date)]
    if row.empty:
        raise KeyError(f"{date.date()} is not a test day of {well}")
    row = row.iloc[0]
    m = pkg.modelling
    inputs = m[(m.well == well) & (m.date == date)].iloc[0]
    return {
        "date": date,
        "actual": float(row.actual),
        "hrs": float(row.hrs),
        "selected_model": row.selected_model,
        "estimates": {name: float(row[col]) for name, col in C.MODELS.items()},
        "inputs": {k: (None if pd.isna(inputs[k]) else float(inputs[k])) for k in C.SLIDER_INPUTS},
    }


def test_days(pkg: Package, well: str) -> pd.Series:
    p = pkg.predictions
    return p[(p.well == well) & (p.fluid == "oil")].date.sort_values().reset_index(drop=True)
