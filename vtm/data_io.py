"""Read and check the notebook's export package (Step 8).

The package is read as it is; the files on disk are never changed. Columns and
files that belong to the removed naive / last-rate comparison are left out of
the tables handed to the rest of the app, so they cannot reach the interface.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import config as C

REQUIRED_FILES = [
    "metadata.json",
    "test_predictions.csv",
    "modelling_table.csv",
    "importance.csv",
    "feature_metadata.csv",
    "combined_rf_oil.joblib",
    "combined_rf_wat.joblib",
]


class PackageError(RuntimeError):
    """The export package is missing a file or does not pass a check."""


@dataclass
class Package:
    path: Path
    meta: dict
    predictions: pd.DataFrame       # test period, one row per well, day and fluid
    modelling: pd.DataFrame         # all well-days: inputs, targets, set label
    importance: pd.DataFrame        # 6.8: per-well selected models
    feature_meta: pd.DataFrame      # descriptions of the combined models' inputs
    model_config: pd.DataFrame | None = None
    dropped_columns: list = field(default_factory=list)


def _is_baseline(col: str) -> bool:
    c = col.lower()
    return c.startswith(C.BASELINE_COLUMN_PREFIXES) or "last-rate" in c or "naive" in c


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def integrity_report(path: Path | str = C.EXPORTS_DIR) -> pd.DataFrame:
    """SHA-256 of every file listed in metadata.json against the value recorded there."""
    path = Path(path)
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    rows = []
    for name, info in meta.get("files", {}).items():
        expected = info.get("sha256")
        f = path / name
        actual = sha256(f) if f.exists() else None
        rows.append({"file": name, "expected": expected, "actual": actual,
                     "used_by_app": name not in C.UNUSED_FILES,
                     "ok": actual is not None and actual == expected})
    return pd.DataFrame(rows)


def load_package(path: Path | str = C.EXPORTS_DIR) -> Package:
    path = Path(path)
    missing = [f for f in REQUIRED_FILES if not (path / f).exists()]
    if missing:
        raise PackageError(f"export package at {path} is missing: {', '.join(missing)}")

    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    dropped = []

    pred = pd.read_csv(path / "test_predictions.csv", parse_dates=["date"])
    drop = [c for c in pred.columns if _is_baseline(c)]
    dropped += [f"test_predictions.csv:{c}" for c in drop]
    pred = pred.drop(columns=drop).sort_values(["well", "fluid", "date"]).reset_index(drop=True)

    mt = pd.read_csv(path / "modelling_table.csv", parse_dates=["date"])
    drop = [c for c in mt.columns if _is_baseline(c)]
    dropped += [f"modelling_table.csv:{c}" for c in drop]
    mt = mt.drop(columns=drop).sort_values(["well", "date"]).reset_index(drop=True)

    imp = pd.read_csv(path / "importance.csv")
    fm = pd.read_csv(path / "feature_metadata.csv")

    mc = None
    if (path / "model_config.csv").exists():
        mc = pd.read_csv(path / "model_config.csv")
        drop = [c for c in mc.columns if _is_baseline(c)]
        dropped += [f"model_config.csv:{c}" for c in drop]
        mc = mc.drop(columns=drop)

    return Package(path=path, meta=meta, predictions=pred, modelling=mt, importance=imp,
                   feature_meta=fm, model_config=mc, dropped_columns=dropped)


def validate(pkg: Package) -> list[str]:
    """Consistency checks of the package; returns a list of problems (empty = all passed)."""
    p, mt = pkg.predictions, pkg.modelling
    problems = []

    if sorted(p.well.unique()) != sorted(C.WELLS):
        problems.append(f"wells in predictions: {sorted(p.well.unique())}")
    if set(p.fluid.unique()) != set(C.FLUIDS):
        problems.append(f"fluids in predictions: {sorted(p.fluid.unique())}")
    if p.date.min() != C.TEST_START:
        problems.append(f"first test day is {p.date.min().date()}, expected {C.TEST_START.date()}")
    first_test = pd.Timestamp(pkg.meta.get("dates", {}).get("first_test_day", C.TEST_START))
    if first_test != C.TEST_START:
        problems.append(f"metadata first_test_day is {first_test.date()}")
    if p.duplicated(["well", "fluid", "date"]).any():
        problems.append("duplicate (well, fluid, date) rows in predictions")

    cols = ["actual", "pred_selected", *C.MODELS.values()]
    absent = [c for c in cols if c not in p.columns]
    if absent:
        problems.append(f"prediction columns missing: {absent}")
    elif p[cols].isna().any().any():
        problems.append("missing values in predictions")
    if not set(p.selected_model.unique()) <= set(C.MODELS):
        problems.append(f"unknown selected models: {set(p.selected_model.unique()) - set(C.MODELS)}")

    # every test day of the modelling table appears once per fluid, with the same measured volume
    te = mt[mt.set == "test"]
    for fluid in C.FLUIDS:
        j = te[["well", "date", f"{fluid}_vol"]].merge(
            p[p.fluid == fluid][["well", "date", "actual"]], on=["well", "date"], how="outer", indicator=True)
        if (j["_merge"] != "both").any():
            problems.append(f"{fluid}: test days differ between modelling table and predictions")
        elif (j[f"{fluid}_vol"] - j["actual"]).abs().max() > 1e-9:
            problems.append(f"{fluid}: measured volumes differ between modelling table and predictions")

    # cumulative hours include today: cum_hrs(t) - cum_hrs(t-1) = hrs(t)
    d = mt.groupby("well")["cum_hrs"].diff() - mt["hrs"]
    if d.abs().max() > 1e-6:
        problems.append("cum_hrs is not the running sum of hrs")

    if (mt.date >= C.TEST_START).ne(mt.set == "test").any():
        problems.append("set labels do not match the 1 Jul 2015 boundary")
    return problems
