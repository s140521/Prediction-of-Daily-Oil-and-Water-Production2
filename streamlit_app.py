"""ML-Based Prediction of Daily Oil and Water Production: Production Intelligence Lab.

Interface layer only. Data loading, checks and model logic live in the vtm package
(data_io, metrics, time_machine, model_senses); vtm.ui and vtm.charts only draw
what those modules return. Run locally with:  streamlit run streamlit_app.py
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from vtm import charts
from vtm import config as C
from vtm import ui
from vtm.data_io import PackageError, integrity_report, load_package, validate
from vtm.metrics import model_scores, test_summary
from vtm.model_senses import (TrainingSupport, combined_impurity_importance, feature_names, load_combined,
                              per_well_importance, response_curve, run_scenario)
from vtm.time_machine import day_snapshot, measured_history, model_estimates, periods, test_days

st.set_page_config(page_title=f"{C.LAB_NAME} · Volve", page_icon="🛢️", layout="wide",
                   initial_sidebar_state="collapsed")
st.html(f"<style>{ui.load_asset('theme.css')}</style>")
st.html(f"<script>{ui.load_asset('pulse.js')}</script>", unsafe_allow_javascript=True)


# ------------------------------------------------------------------ cached loaders
@st.cache_resource(show_spinner="Loading the verified export package…")
def get_package():
    pkg = load_package(C.EXPORTS_DIR)
    return pkg, validate(pkg)


@st.cache_data(show_spinner=False)
def get_integrity():
    return integrity_report(C.EXPORTS_DIR)


@st.cache_resource(show_spinner="Loading the combined Random Forest models…")
def get_models():
    loaded = {f: load_combined(C.EXPORTS_DIR, f) for f in C.FLUIDS}
    return {f: m for f, (m, _) in loaded.items()}, list(dict.fromkeys(n for _, n in loaded.values() if n))


@st.cache_resource
def get_support(well: str):
    pkg, _ = get_package()
    return TrainingSupport(pkg, well)


def fmt_vol(v: float) -> str:
    return f"{v:,.1f} Sm³"


def day_label(d) -> str:
    return f"{d:%d %b %Y}"


# ------------------------------------------------------------------ callbacks (run before the rerun)
def keep_choice(key: str, fallback):
    """Segmented controls can be clicked off; keep the last choice instead of an empty one."""
    if st.session_state.get(key) is None:
        st.session_state[key] = st.session_state.get(f"_last_{key}", fallback)
    st.session_state[f"_last_{key}"] = st.session_state[key]


def step_day(key: str, options: list, step: int):
    cur = st.session_state.get(key, options[0])
    i = options.index(cur) if cur in options else 0
    st.session_state[key] = options[min(max(i + step, 0), len(options) - 1)]
    st.session_state["_pulse_scroll"] = True


def timeline_clicked(day_key: str, options: list):
    """Production Pulse: a click on the timeline (sent by pulse.js as "YYYY-MM-DD|nonce") opens that test day."""
    raw = str(st.session_state.get("pulse_bridge") or "")
    try:
        day = pd.Timestamp(raw.split("|")[0]).date()
    except ValueError:
        return
    if day in options:
        st.session_state[day_key] = day
        st.session_state["_pulse_scroll"] = True
    else:
        st.session_state["_pulse_toast"] = (f"{day_label(day)} is not a test day. Estimates exist only from "
                                            "1 Jul 2015 on.")


# ------------------------------------------------------------------ load and check
try:
    pkg, problems = get_package()
except PackageError as e:
    st.error(f"The export package could not be loaded: {e}")
    st.stop()

integrity = get_integrity()
models, version_notes = get_models()
used = integrity[integrity.used_by_app]
package_failed = bool(problems) or not used.ok.all()

# ------------------------------------------------------------------ command center
hero_slot = st.empty()                      # filled once the well and fluid are known

deck_well, deck_fluid, deck_hint = st.columns([3.4, 1.4, 2.2], vertical_alignment="bottom")
with deck_well:
    st.html('<div class="pl-deck-label">Well</div>')
    well = st.segmented_control("Well", C.WELLS, default="F-12", key="well", label_visibility="collapsed",
                                on_change=keep_choice, args=("well", "F-12")) or "F-12"
with deck_fluid:
    st.html('<div class="pl-deck-label">Fluid</div>')
    fluid = st.segmented_control("Fluid", list(C.FLUIDS), default="oil", format_func=C.FLUIDS.get, key="fluid",
                                 label_visibility="collapsed", on_change=keep_choice, args=("fluid", "oil")) or "oil"
with deck_hint:
    st.html(ui.note_html("<b>Production Pulse:</b> click any test day on the timeline to see the measured "
                         "volume and the five models' estimates for that day."))

hist_all = measured_history(pkg, well, fluid)
hero_slot.html(ui.hero_html(well, fluid, hist_all, int(used.ok.sum()), int(len(used))))
st.html(ui.wave_style(hist_all))            # the well's measured history, drawn behind the hero

if package_failed:                          # shown only when the data package fails a check
    st.error("The data package failed a check. Results may not match the notebook.")
    for prob in problems:
        st.caption(f"• {prob}")
    for f in used[~used.ok].file:
        st.caption(f"• changed file: {f}")

summ = test_summary(pkg.predictions, well, fluid)
scores = model_scores(pkg.predictions, well, fluid)
sel_row = scores[scores.model == summ["selected_model"]].iloc[0]
st.html(ui.kpi_html(summ, sel_row))

with st.sidebar:
    st.header(C.LAB_NAME)
    if package_failed:
        st.error("The data package failed a check. Results may not match the notebook.")
        for prob in problems:
            st.caption(f"• {prob}")
        for f in used[~used.ok].file:
            st.caption(f"• changed file: {f}")
    else:
        st.success(f"Export package verified: {int(used.ok.sum())} of {len(used)} files match their SHA-256.")
    for n in version_notes:
        st.warning(n)
    st.divider()
    st.caption("Group: Mithaa Al Hinai · Al Mazyoon Al Hanashi\n\nPNGE5106 Machine Learning for Petroleum and "
               "Chemical Engineers, Fall 2026")

if version_notes:                           # also visible with the sidebar collapsed
    for n in version_notes:
        st.warning(n)

tab_tm, tab_ms, tab_about = st.tabs([":material/timeline: Time Machine", ":material/science: Model Senses",
                                     ":material/info: About & method"])

# ================================================================== TIME MACHINE
with tab_tm:
    st.html(ui.section_html(
        "Model face-off", "Five models, one unseen test period",
        f"Test-period scores of each model for <b>{well}</b>, {C.FLUIDS[fluid].lower()}. Spotlight a model to "
        "follow it through the timeline and the charts below; the others stay visible."))
    spot = st.segmented_control("Spotlight a model", list(C.MODELS), default=summ["selected_model"],
                                key=f"spot_{well}_{fluid}") or summ["selected_model"]
    st.html(ui.faceoff_html(scores, spot))

    st.html(ui.section_html(
        "Production timeline", "Measured volume and the five models' estimates",
        "Shaded bands: the days the models learned from (training), the days used to choose them (validation) "
        "and the unseen test days. Estimates exist only for test days."))
    c1, c2 = st.columns([3, 2])
    with c1:
        chosen = st.pills("Models on the timeline", list(C.MODELS), selection_mode="multi",
                          default=list(C.MODELS), key="show_models")
    first_day, last_day = hist_all.date.min().date(), hist_all.date.max().date()
    with c2:
        window = st.slider("Date window", min_value=first_day, max_value=last_day,
                           value=(max(first_day, C.VALIDATION_START.date()), last_day), format="MMM YYYY")

    tdays = test_days(pkg, well)
    tlist = list(tdays.dt.date)
    day_key = f"tm_day_{well}"
    if st.session_state.get(day_key) not in tlist:
        st.session_state[day_key] = tlist[len(tlist) // 2]
    cursor = st.session_state[day_key]

    hist = measured_history(pkg, well, fluid, *window)
    est = model_estimates(pkg, well, fluid, chosen or [], *window)
    fig = charts.time_machine_figure(hist, est, periods(pkg, well), fluid, window, cursor, spotlight=spot)
    with st.container(key=ui.dom_key("pulse-scan", well, fluid)):      # remounts on a new well: the scan replays
        st.plotly_chart(fig, width="stretch", config=charts.CONFIG, key=f"tm_chart_{well}_{fluid}")
    with st.container(key="pulse_bridge_box"):                          # hidden; pulse.js types the clicked day here
        st.text_input("Production Pulse day", key="pulse_bridge", label_visibility="collapsed",
                      on_change=timeline_clicked, args=(day_key, tlist))
    st.caption("White line: measured daily volume. Coloured lines: each model's estimate for the test days, as "
               "exported by the notebook; the spotlight model is drawn bold. Amber line: the day open in the "
               "Production Pulse.")
    toast = st.session_state.pop("_pulse_toast", None)
    if toast:
        st.toast(toast)

    # ---------------------------------------------------------- Production Pulse
    st.html(ui.section_html(
        "Production Pulse", "One test day, up close",
        "The measured volume appears first, then each model's estimate for the same day. Every estimate "
        "uses only that day's measured inputs and the previous 10 days of production."))
    b_prev, b_slider, b_next = st.columns([1, 10, 1], vertical_alignment="center")
    b_prev.button("◀", key="tm_prev", help="Previous test day", on_click=step_day, args=(day_key, tlist, -1),
                  width="stretch")
    with b_slider:
        day = st.select_slider("Test day", options=tlist, key=day_key, format_func=day_label,
                               label_visibility="collapsed")
    b_next.button("▶", key="tm_next", help="Next test day", on_click=step_day, args=(day_key, tlist, 1),
                  width="stretch")

    snap = day_snapshot(pkg, well, fluid, day)
    scroll = st.session_state.pop("_pulse_scroll", False)
    p_left, p_right = st.columns([3, 2])
    with p_left:
        with st.container(key=ui.dom_key("pulse-day", well, fluid, day)):
            st.html(ui.pulse_day_html(snap, fluid, scroll))
        if snap["hrs"] == 0:
            st.info("Shut-in day (0 on-stream hours): every model's estimate is 0 by the notebook's rule.")
    with p_right:
        st.html('<div class="pl-deck-label">Operating inputs that day</div>')
        with st.container(key=ui.dom_key("pulse-gauges", well, day)):
            st.html(ui.gauges_html(snap["inputs"], get_support(well).ranges, well))
        d0 = max(pd.Timestamp(day) - pd.Timedelta(days=45), hist_all.date.min())
        d1 = min(pd.Timestamp(day) + pd.Timedelta(days=45), hist_all.date.max())
        ctx = charts.time_machine_figure(measured_history(pkg, well, fluid, d0, d1),
                                         model_estimates(pkg, well, fluid, chosen or [], d0, d1),
                                         periods(pkg, well), fluid, (d0, d1), day, spotlight=spot, height=290)
        ctx.update_layout(showlegend=False, margin=dict(l=60, r=16, t=30, b=36))
        st.plotly_chart(ctx, width="stretch", config=charts.CONFIG, key="tm_context")

    # ---------------------------------------------------------- scores
    st.html(ui.section_html(
        "Measured against estimated", "How close is each model over all test days?",
        "Each point is one test day. Points on the dotted diagonal are days where the estimate equals the "
        "measured volume."))
    s_left, s_right = st.columns([2, 3])
    with s_left:
        frame = ui.parity_frame(model_estimates(pkg, well, fluid), measured_history(pkg, well, fluid,
                                                                                   C.TEST_START))
        st.plotly_chart(charts.parity_figure(frame, spot, fluid), width="stretch", config=charts.CONFIG,
                        key="tm_parity")
        st.caption(f"Coloured: {spot}. Grey: the other four models.")
    with s_right:
        st.dataframe(
            scores, hide_index=True, width="stretch",
            column_config={
                "selected on validation": st.column_config.CheckboxColumn(),
                "RMSE (Sm³)": st.column_config.NumberColumn(format="%.1f"),
                "MAE (Sm³)": st.column_config.NumberColumn(format="%.1f"),
                "R² all test days": st.column_config.NumberColumn(format="%.2f"),
                "R² producing days": st.column_config.NumberColumn(format="%.2f"),
            })
        st.caption("RMSE and MAE: Sm³ per well-day over all test days. R² is shown for all test days and for "
                   "producing days only (on-stream hours > 0); shut-in days are easy to get right, so the "
                   "producing-day R² is the stricter measure. Scores of different wells or fluids are on "
                   "different scales and should not be compared directly.")

# ================================================================== MODEL SENSES
with tab_ms:
    st.html(ui.section_html(
        "Model Senses · simulation lab", "How does the combined Random Forest respond?",
        f"Change the operating inputs of one test day and watch the <b>combined Random Forest</b> for "
        f"{C.FLUIDS[fluid].lower()} respond. The previous 10 days of production stay as measured."))
    st.html(ui.note_html(
        "This shows the <b>model's response</b>, not how the well would physically respond: the data are "
        "observational, and a model can rely on an input without that input causing the change.", amber=True))

    support = get_support(well)
    ms_day_key = f"ms_day_{well}"
    if st.session_state.get(ms_day_key) not in tlist:
        st.session_state[ms_day_key] = tlist[len(tlist) // 3]
    t_left, t_right = st.columns([5, 1], vertical_alignment="bottom")
    with t_left:
        day_ms = st.select_slider("Test day", options=tlist, key=ms_day_key, format_func=day_label)
    base = run_scenario(pkg, models[fluid], well, fluid, day_ms, {}, support)
    prefix = f"ms_{well}_{day_ms}"
    with t_right:
        if st.button("↺ Reset inputs", help="Back to the day's measured inputs", width="stretch"):
            for k in C.SLIDER_INPUTS:
                st.session_state.pop(f"{prefix}_{k}", None)

    left, right = st.columns([2, 3], gap="large")
    changes = {}
    with left:
        with st.container(border=True, key="console"):
            st.html(f'<div class="pl-console-tag">Control console · {pd.Timestamp(day_ms):%d %b %Y} · {well}</div>')
            for k in C.SLIDER_INPUTS:
                r = support.ranges.loc[k]
                v0 = base.original_inputs[k]
                lo_phys, hi_phys = C.PHYSICAL_LIMITS[k]
                span = float(r["max"] - r["min"]) or 1.0
                lo = min(float(r["min"]) - 0.25 * span, v0 if v0 is not None else r["min"])
                hi = max(float(r["max"]) + 0.25 * span, v0 if v0 is not None else r["max"])
                if lo_phys is not None:
                    lo = max(lo, lo_phys)
                if hi_phys is not None:
                    hi = min(hi, hi_phys)
                if k == "hrs":
                    lo, hi = 0.0, 25.0
                if v0 is None:
                    st.caption(f"{C.INPUT_LABELS[k]}: missing on this day (the model fills the training median).")
                    continue
                val = st.slider(f"{C.INPUT_LABELS[k]} ({C.INPUT_UNITS[k]})", min_value=float(round(lo, 2)),
                                max_value=float(round(hi, 2)), value=float(v0), step=0.1 if k != "hrs" else 0.25,
                                key=f"{prefix}_{k}",
                                help=f"Training days of {well}: {r['min']:.3g}–{r['max']:.3g}; "
                                     f"middle 90 %: {r['P5']:.3g}–{r['P95']:.3g}")
                if abs(val - v0) > 1e-9:
                    changes[k] = val
                    st.html(ui.changed_chip(k, v0, val))
                else:
                    st.html(ui.range_hint(well, r, C.INPUT_UNITS[k]))

    sc = run_scenario(pkg, models[fluid], well, fluid, day_ms, changes, support)
    level_rank = {"error": 3, "warning": 2, "info": 1}
    worst = max((level_rank[w["level"]] for w in sc.warnings), default=0)
    level = ui.worst_level(sc.warnings)

    with right:
        st.html('<div class="pl-deck-label">Before → after</div>')
        st.html(ui.before_after_html(sc.reported, sc.original["volume"], sc.changed["volume"], bool(changes), level))
        st.html(ui.lamp_html(level))
        if worst >= 2:
            st.warning("Treat the changed estimate with caution: the inputs leave the region the model learned from.")
        for w in sorted(sc.warnings, key=lambda w: -level_rank[w["level"]]):
            {"error": st.error, "warning": st.warning, "info": st.info}[w["level"]](w["text"])
        if sc.changed["ratio_capped"]:
            st.info("The model's ratio output was clipped to the notebook's limits (0 to 3 times the last "
                    "producing-day rate).")
        if "hrs" in changes:
            st.caption(f"Cumulative on-stream hours updated with the hours: "
                       f"{sc.original_inputs['cum_hrs']:,.2f} h → {sc.changed_inputs['cum_hrs']:,.2f} h "
                       "(they include the day itself).")

        st.html('<div class="pl-deck-label" style="margin-top:14px">Response curve · sweep one input across '
                f'{well}\'s training range</div>')
        vary = st.segmented_control("Sweep one input", C.SLIDER_INPUTS, default="hrs", format_func=C.INPUT_LABELS.get,
                                    key="ms_vary", label_visibility="collapsed") or "hrs"
        curve = response_curve(pkg, models[fluid], well, fluid, day_ms, vary,
                               {k: v for k, v in changes.items() if k != vary}, n=41, support=support)
        cur_val = sc.changed_inputs[vary]
        st.plotly_chart(charts.response_figure(curve, vary, cur_val, support.ranges.loc[vary], fluid,
                                               sc.original["volume"],
                                               sc.changed["volume"] if cur_val is not None else None),
                        width="stretch", config=charts.CONFIG, key="ms_curve")
        st.caption("Other inputs are held at the values set on the left. Outside the shaded band the model has "
                   "seen few training days; beyond the training range a Random Forest cannot extrapolate, so "
                   "its estimate levels off at the edge value.")

    with st.expander("How this estimate is made"):
        lines = [
            "- The combined Random Forest predicts a **ratio**: the day's rate divided by the last producing-day "
            f"rate of the well ({sc.original['last_rate']:,.1f} Sm³ per 24 on-stream hours on this day).",
            f"- Daily volume = ratio (limited to 0–{C.RATIO_MAX:g}) × max(last producing-day rate, "
            f"{C.FLOOR[fluid]:g}) × on-stream hours / 24; the volume is 0 when on-stream hours are 0.",
            "- Part of the effect of on-stream hours is therefore built into this formula, not learned by the model.",
        ]
        if base.exported_combined is not None:
            lines.append("- With the day's own inputs the app reproduces the notebook's exported estimate "
                         f"({fmt_vol(base.exported_combined)}); the app shows {fmt_vol(base.original['volume'])}.")
        st.markdown("\n".join(lines))

    # ---------------------------------------------------------- inside the model
    st.html(ui.section_html(
        "Inside the model", "Which inputs do the models rely on?",
        "Two different models answer this with two different methods, so the two panels are kept apart."))
    i1, i2 = st.columns(2, gap="medium")
    with i1:
        pw = per_well_importance(pkg, well, fluid)
        st.html(ui.importance_card(
            "perwell", f"Per-well model · {summ['selected_model']}",
            f"Model selected for {well}, {C.FLUIDS[fluid].lower()}",
            "Notebook 6.8: test-period RMSE increase when an input group is shuffled.",
            ui.importance_html(pw, "RMSE increase %", True, C.COLORS["teal"])))
        st.caption("From the per-well models, not from the combined Random Forest used above. "
                   "Negative values: shuffling made the error slightly smaller.")
    with i2:
        ci = combined_impurity_importance(models[fluid], feature_names(pkg, fluid))
        st.html(ui.importance_card(
            "combined", "Combined Random Forest · used in the lab above",
            f"Combined Random Forest ({C.FLUIDS[fluid].lower()})",
            "Built-in impurity importance of the saved trees (training days), lag inputs grouped.",
            ui.importance_html(ci, "share of impurity reduction", False, C.COLORS["amber"])))
        st.caption("A different method and a different model from the left panel, so the numbers differ.")
    st.html(
        '<div class="pl-explain">'
        "<div><b>Shuffle test (left)</b>The values of one input group are scrambled across the test days and the "
        "model estimates again. If the error grows a lot, the model relies on that input. Nothing is retrained.</div>"
        "<div><b>Tree split share (right)</b>How much each input helped the saved trees separate the training days. "
        "The shares add up to 100 %. It describes the trees, not the wells.</div>"
        "<div><b>On-stream hours are partly built in</b>The volume is 0 at 0 hours and scales with hours / 24 in "
        "the formula itself, so part of the weight of the hours is not learned by the model.</div>"
        "</div>")
    st.info("Importance shows what a model uses to make its estimate. It is an association learned from "
            "historical data, not evidence that an input causes production to change.")

# ================================================================== ABOUT
with tab_about:
    st.html(ui.section_html("About & method", "What this app shows"))
    st.markdown(
        "- **Time Machine:** the measured daily volumes of each well and the estimates of the five models "
        "(Ridge, Random Forest, SVR, ANN (MLP), LSTM) on the test days, exactly as exported by the "
        "notebook. ANN and LSTM estimates come from the export; they are not run in the app.\n"
        "- **Production Pulse:** one test day at a time: the measured volume, the five exported estimates and "
        "the day's operating inputs.\n"
        "- **Model Senses:** live estimates from the two saved combined Random Forest models "
        "(one for oil, one for water), with training-range warnings.\n"
        "- **Split:** training up to 31 Dec 2014, validation 1 Jan – 30 Jun 2015 (model selection), final "
        "models fitted on all days before 1 Jul 2015, test from 1 Jul 2015 to each well's last day.\n"
        "- **Task:** same-day estimation from the day's operating inputs and the previous 10 days of "
        "production; this is not a forecast of future days.")
    st.markdown("**Reading the screen.** Teal and cyan mark data and the model in focus; amber marks a value "
                "you changed or a caution. Animations only reveal numbers that are already final; with "
                "reduced motion switched on in the operating system they are turned off.")
    st.html(ui.section_html("Run it", "How to run"))
    st.code("pip install -r requirements.txt\nstreamlit run streamlit_app.py", language="bash")
    st.markdown("Python 3.13 (as in the notebook run) or 3.12. The pinned scikit-learn version is needed to "
                "load the saved models. See README.md for deployment on Streamlit Community Cloud.")
    with st.expander("Export package fingerprints (SHA-256)"):
        st.dataframe(integrity[["file", "used_by_app", "ok"]], hide_index=True, width="stretch")
