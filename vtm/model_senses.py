"""Model Senses: live what-if estimates from the saved combined Random Forest models.

How one estimate is made (notebook Step 7, ratio form, metadata.json "targets"):
    ratio  = combined RF prediction from the 33 inputs of the day
    volume = clip(ratio, 0, 3) * max(last rate, floor) * hrs / 24,   volume = 0 when hrs = 0
The 10 previous days of production (the lag inputs) and the last rate stay as
measured; only the operating inputs of the chosen day are changed. Changing the
on-stream hours also changes cumulative hours, which include the day itself.

What this shows is how the MODEL responds to the changed inputs. It is not a
prediction of how the well would physically respond.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from . import config as C
from .data_io import Package

SAVED_WITH_SKLEARN = "1.6.1"


# ---------------------------------------------------------------- models
def load_combined(path: Path | str, fluid: str):
    """Load combined_rf_<fluid>.joblib unchanged. Returns (pipeline, note or None)."""
    import sklearn
    note = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")           # version-mismatch warnings are reported via `note`
        model = joblib.load(Path(path) / f"combined_rf_{fluid}.joblib")
    if sklearn.__version__ != SAVED_WITH_SKLEARN:
        note = (f"scikit-learn {sklearn.__version__} is installed; the models were saved with "
                f"{SAVED_WITH_SKLEARN}. Install the pinned version from requirements.txt.")
        # Newer scikit-learn renamed a private SimpleImputer attribute. Copying it lets the
        # unchanged trees run; the tests confirm the exported predictions are still reproduced.
        for step in getattr(model, "named_steps", {}).values():
            if hasattr(step, "_fit_dtype") and not hasattr(step, "_fill_dtype"):
                step._fill_dtype = step._fit_dtype
    return model, note


def feature_names(pkg: Package, fluid: str) -> list[str]:
    return list(pkg.meta["features"][f"combined_{fluid}"])


# ---------------------------------------------------------------- one day
def day_row(pkg: Package, well: str, date) -> pd.Series:
    m = pkg.modelling
    r = m[(m.well == well) & (m.date == pd.Timestamp(date))]
    if r.empty:
        raise KeyError(f"no modelled day {pd.Timestamp(date).date()} for {well}")
    return r.iloc[0]


def apply_changes(row: pd.Series, changes: dict | None) -> pd.Series:
    """Copy of the day's row with changed operating inputs; cum_hrs follows hrs."""
    new = row.copy()
    for k, v in (changes or {}).items():
        if k not in C.SLIDER_INPUTS:
            raise KeyError(f"{k} cannot be changed in Model Senses")
        new[k] = np.nan if v is None else float(v)
    if "hrs" in (changes or {}):
        new["cum_hrs"] = float(row["cum_hrs"]) - float(row["hrs"]) + float(new["hrs"])
    return new


def estimate_many(model, rows: pd.DataFrame, fluid: str, feats: list[str]) -> pd.DataFrame:
    """Daily volumes (Sm3) from the combined model for many (possibly changed) days at once."""
    hrs = rows["hrs"].astype(float).to_numpy()
    last_rate = rows[f"{fluid}_last_rate"].astype(float).to_numpy()
    rate_used = np.maximum(last_rate, C.FLOOR[fluid])
    X = pd.DataFrame(rows[feats].astype(float).to_numpy(), columns=feats)
    ratio = model.predict(X)
    used = np.clip(ratio, 0.0, C.RATIO_MAX)
    volume = np.where(hrs == 0, 0.0, used * rate_used * hrs / 24.0)
    return pd.DataFrame({"volume": volume, "ratio": ratio, "ratio_used": used,
                         "ratio_capped": used != ratio, "last_rate": last_rate,
                         "rate_used": rate_used, "zero_by_rule": hrs == 0}, index=rows.index)


def estimate(model, row: pd.Series, fluid: str, feats: list[str]) -> dict:
    """Daily volume (Sm3) from the combined model for one (possibly changed) day."""
    r = estimate_many(model, row.to_frame().T, fluid, feats).iloc[0]
    return {k: (bool(r[k]) if k in ("ratio_capped", "zero_by_rule") else float(r[k])) for k in r.index}


# ---------------------------------------------------------------- ranges and support
class TrainingSupport:
    """What the combined model saw for one well: producing days before 1 Jul 2015."""

    def __init__(self, pkg: Package, well: str):
        m = pkg.modelling
        self.well = well
        t = m[(m.well == well) & (m.date < C.TEST_START) & (m.hrs > 0)]
        self.days = t
        x = t[C.SLIDER_INPUTS]
        q = x.quantile([0.01, 0.05, 0.5, 0.95, 0.99]).T
        q.columns = ["P1", "P5", "P50", "P95", "P99"]
        q["min"], q["max"] = x.min(), x.max()
        self.ranges = q
        all_t = m[(m.date < C.TEST_START) & (m.hrs > 0)][C.SLIDER_INPUTS]
        self.all_wells = pd.DataFrame({"min": all_t.min(), "max": all_t.max()})

        xs = x.dropna()
        self.mu, self.sd = xs.mean(), xs.std().replace(0, 1.0)
        z = ((xs - self.mu) / self.sd).values
        self.nn = NearestNeighbors(n_neighbors=2).fit(z)
        d, _ = self.nn.kneighbors(z)
        self.nn_p99 = float(np.percentile(d[:, 1], 99))   # distance to nearest OTHER training day
        tr = t[["whp", "dp_choke"]].dropna()
        self.dp_over_whp = (int((tr.dp_choke > tr.whp).sum()), int(len(tr)))

    def check(self, values: dict) -> list[dict]:
        """Warnings for a set of slider values. Each: {level, input, text}."""
        out = []
        for c in C.SLIDER_INPUTS:
            v = values.get(c)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            if c == "hrs" and v == 0:
                continue                               # shut-in: handled by the rule below
            lo, hi = C.PHYSICAL_LIMITS[c]
            r = self.ranges.loc[c]
            u = C.INPUT_UNITS[c]
            if (lo is not None and v < lo) or (hi is not None and v > hi):
                out.append({"level": "error", "input": c,
                            "text": f"{C.INPUT_LABELS[c]} = {v:g} {u} is outside physical limits."})
            elif v < r["min"] or v > r["max"]:
                seen_other = self.all_wells.loc[c, "min"] <= v <= self.all_wells.loc[c, "max"]
                extra = " It occurs in other wells' training days only." if seen_other else \
                        " No well had such a value in training."
                out.append({"level": "warning", "input": c,
                            "text": f"{C.INPUT_LABELS[c]} = {v:g} {u} is outside every training day of "
                                    f"{self.well} ({r['min']:.4g}–{r['max']:.4g} {u}).{extra} "
                                    "A Random Forest cannot extrapolate: its estimate stays near the edge value."})
            elif v < r["P1"] or v > r["P99"]:
                out.append({"level": "info", "input": c,
                            "text": f"{C.INPUT_LABELS[c]} = {v:g} {u} is rare for {self.well} "
                                    f"(outside the middle 98 % of training days)."})
        hrs = values.get("hrs")
        if hrs is not None and hrs == 0:
            out.append({"level": "info", "input": "hrs",
                        "text": "0 on-stream hours: the volume is 0 by the notebook's rule; the model is not used."})
        whp, dp = values.get("whp"), values.get("dp_choke")
        if whp is not None and dp is not None and dp > whp:
            n, tot = self.dp_over_whp
            out.append({"level": "warning", "input": "dp_choke",
                        "text": f"Pressure drop across the choke ({dp:g} bar) exceeds the wellhead pressure "
                                f"({whp:g} bar). This happened on {n} of {tot} training days of {self.well}."})
        full = {c: values.get(c) for c in C.SLIDER_INPUTS}
        if all(v is not None and not (isinstance(v, float) and np.isnan(v)) for v in full.values()):
            z = ((pd.Series(full)[C.SLIDER_INPUTS].astype(float) - self.mu) / self.sd).values.reshape(1, -1)
            d = float(self.nn.kneighbors(z, n_neighbors=1)[0][0, 0])
            if d > self.nn_p99:
                out.append({"level": "warning", "input": "combination",
                            "text": "Unusual combination of inputs: no training day of this well was this close to it "
                                    f"(distance {d:.2f} vs 99th percentile {self.nn_p99:.2f}, scaled units). "
                                    "This is a nearest-neighbour heuristic, not a physical rule."})
        return out


# ---------------------------------------------------------------- what-if
@dataclass
class Scenario:
    well: str
    fluid: str
    date: pd.Timestamp
    reported: float
    exported_combined: float | None
    original: dict
    changed: dict
    original_inputs: dict
    changed_inputs: dict
    warnings: list = field(default_factory=list)

    @property
    def difference(self) -> float:
        return self.changed["volume"] - self.original["volume"]


def run_scenario(pkg: Package, model, well: str, fluid: str, date, changes: dict | None,
                 support: TrainingSupport | None = None) -> Scenario:
    feats = feature_names(pkg, fluid)
    row = day_row(pkg, well, date)
    new = apply_changes(row, changes)
    p = pkg.predictions
    ex = p[(p.well == well) & (p.fluid == fluid) & (p.date == pd.Timestamp(date))]
    support = support or TrainingSupport(pkg, well)
    keys = C.SLIDER_INPUTS + ["cum_hrs"]
    return Scenario(
        well=well, fluid=fluid, date=pd.Timestamp(date),
        reported=float(row[f"{fluid}_vol"]),
        exported_combined=float(ex.pred_combined.iloc[0]) if len(ex) and "pred_combined" in ex else None,
        original=estimate(model, row, fluid, feats),
        changed=estimate(model, new, fluid, feats),
        original_inputs={k: _num(row[k]) for k in keys},
        changed_inputs={k: _num(new[k]) for k in keys},
        warnings=support.check({k: _num(new[k]) for k in C.SLIDER_INPUTS}),
    )


def response_curve(pkg: Package, model, well: str, fluid: str, date, vary: str,
                   base_changes: dict | None = None, n: int = 41,
                   support: TrainingSupport | None = None) -> pd.DataFrame:
    """Estimate while one input sweeps the well's training range, the other inputs held as set."""
    if vary not in C.SLIDER_INPUTS:
        raise KeyError(vary)
    support = support or TrainingSupport(pkg, well)
    r = support.ranges.loc[vary]
    lo, hi = float(r["min"]), float(r["max"])
    if vary == "hrs":
        lo, hi = 0.0, max(hi, 24.0)
    grid = np.linspace(lo, hi, n)
    feats = feature_names(pkg, fluid)
    row = day_row(pkg, well, date)
    days = []
    for v in grid:
        ch = dict(base_changes or {})
        ch[vary] = float(v)
        days.append(apply_changes(row, ch))
    est = estimate_many(model, pd.DataFrame(days).reset_index(drop=True), fluid, feats)
    return pd.DataFrame({"value": grid, "volume": est["volume"].to_numpy(),
                         "ratio_capped": est["ratio_capped"].to_numpy(),
                         "inside_P5_P95": (grid >= r["P5"]) & (grid <= r["P95"])})


# ---------------------------------------------------------------- importance
LAG_GROUPS = {"oil_lag": "oil history (lags)", "wat_lag": "water history (lags)"}


def per_well_importance(pkg: Package, well: str, fluid: str) -> pd.DataFrame:
    """Notebook 6.8: permutation importance of the SELECTED PER-WELL model (not the combined RF)."""
    imp = pkg.importance
    g = imp[(imp.well == well) & (imp.fluid == fluid)][["input", "RMSE increase %"]]
    return g.sort_values("RMSE increase %", ascending=False).reset_index(drop=True)


def combined_impurity_importance(model, feats: list[str]) -> pd.DataFrame:
    """Built-in (impurity-based) importance of the saved combined RF, lag inputs summed by group.

    Computed from the saved trees, i.e. on the model's training days. Different method
    and different model from 6.8; it describes what the trees split on, not causes.
    """
    rf = model.steps[-1][1]
    s = pd.Series(rf.feature_importances_, index=feats)

    def group(f):
        for k, v in LAG_GROUPS.items():
            if f.startswith(k):
                return v
        if f.startswith("is_"):
            return "well indicator"
        if f in ("inj", "inj_7d"):
            return "injection"
        return f
    out = s.groupby(group).sum().sort_values(ascending=False)
    return out.rename("share of impurity reduction").reset_index().rename(columns={"index": "input"})


def _num(v):
    return None if pd.isna(v) else float(v)
