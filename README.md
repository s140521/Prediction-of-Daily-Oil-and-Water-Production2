# ML-Based Prediction of Daily Oil and Water Production

Interactive companion to the PE-2 project (PNGE5106 Machine Learning for Petroleum and Chemical
Engineers, Fall 2026), by Mithaa Al Hinai and Al Mazyoon Al Hanashi.

The app shows how machine-learning models estimate the **daily oil and water volumes (Sm³)** of five
Equinor Volve producers (F-1 C, F-11, F-12, F-14, F-15 D). It is **same-day estimation**: each day's
volume is estimated from that day's operating inputs and the previous 10 days of production.
It is not a forecast of future days. All models were fitted on days before **1 July 2015**; every later day is a test day.

## What is inside

The interface is styled as the **Production Intelligence Lab**: a dark navy control-room theme with teal/cyan
for data and focus and amber for changed values and cautions.

| Part | What it does | Source of the numbers |
|---|---|---|
| Command center | Title, the selected well's measured history drawn behind it, status chips (same-day estimation, 1 Jul 2015 freeze, SHA-256 check), well and fluid selector, KPI cards | `test_predictions.csv`, `modelling_table.csv`, `metadata.json` |
| Time Machine | Model face-off cards with a spotlight model; measured daily volume with the estimates of Ridge, Random Forest, SVR, ANN (MLP) and LSTM; training / validation / test periods; measured-against-estimated chart; test-period scores | `test_predictions.csv` exactly as exported (ANN and LSTM are not run in the app) |
| Production Pulse | Click any test day on the timeline (or use the date slider and ◀ ▶): the measured volume appears, then the five estimates one after another, with the day's operating inputs and a zoomed chart | `test_predictions.csv`, `modelling_table.csv` |
| Model Senses | Change on-stream hours, choke, wellhead pressure and temperature and choke pressure drop for one test day; see the combined Random Forest's estimate before and after, a range monitor, training-range warnings, a response curve and feature importance | the saved `combined_rf_oil.joblib` / `combined_rf_wat.joblib`, run live |

Animations only reveal numbers that are already final: each number is rendered in its final form by the server
and `pulse.js` counts up to it, then restores the exact text. With "reduce motion" switched on in the operating
system the animations are turned off.

Model Senses shows how the **model** responds to changed inputs, not how the well would physically
respond. Feature importance describes what a model relies on, not what causes production to change.

## Project layout

```
streamlit_app.py        interface only (Streamlit)
vtm/config.py           constants: wells, models, split dates, ratio-form rules, colours
vtm/data_io.py          loads the export package, checks fingerprints and consistency
vtm/metrics.py          RMSE, MAE, R² of the exported estimates
vtm/time_machine.py     chart data for the Time Machine tab
vtm/model_senses.py     combined RF estimates, what-if scenarios, ranges and warnings, importance
vtm/charts.py           Plotly figures
vtm/ui.py               HTML building blocks of the interface (cards, Production Pulse panel, gauges)
vtm/assets/theme.css    visual theme and animations (respects reduced motion)
vtm/assets/pulse.js     count-up numbers and the timeline click of the Production Pulse
data/exports/           the notebook's export package, unchanged
tests/                  pytest tests
setup_windows.bat, run_app.bat   Windows setup and start
```

## How to run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app opens at http://localhost:8501. Use Python 3.13 (the version of the notebook run) or 3.12.
`scikit-learn==1.6.1` is required: the combined models were saved with it, and newer versions cannot load
them unchanged.

Run the tests:

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Testing on Windows

**Python version:** 3.13 (the version of the notebook run) or 3.12, **64-bit**, from python.org.
Do not use 3.14 or newer: the pinned scikit-learn 1.6.1 and pandas 2.2.3 have no ready-made packages for it,
so pip would try to compile them and fail.

1. Install Python from https://www.python.org/downloads/windows/ and tick **Add python.exe to PATH**.
2. Unzip the app to a short path without OneDrive sync, for example `C:\vtm_app`.
3. Double-click **`setup_windows.bat`**. It creates `.venv`, installs the packages and runs the tests;
   the last line should read `58 passed`.
4. Double-click **`run_app.bat`**. The app opens at http://localhost:8501. Stop it with Ctrl+C in the window.

The same by hand, in Command Prompt:

```bat
cd C:\vtm_app
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
.venv\Scripts\python -m streamlit run streamlit_app.py
```

### If installation fails

| Message | Cause and fix |
|---|---|
| `'py' is not recognized` or `Python was not found` | Python is not installed or not on PATH. Reinstall from python.org with "Add python.exe to PATH"; in Settings → Apps → Advanced app settings → App execution aliases, turn off the two "python" aliases of the Microsoft Store. |
| `Microsoft Visual C++ 14.0 or greater is required`, `metadata-generation-failed`, or pip building a package for many minutes | pip found no ready-made package for your Python version and tried to compile it. Check `py --list`; use 3.13 or 3.12 (64-bit), delete `.venv`, run the setup again. |
| `No matching distribution found for scikit-learn==1.6.1` | Same cause (unsupported or 32-bit Python), or an old pip: run `.venv\Scripts\python -m pip install --upgrade pip` first. |
| `running scripts is disabled on this system` (PowerShell, when activating) | Use the commands above, which call `.venv\Scripts\python` directly and need no activation, or run them in Command Prompt. |
| `OSError: [Errno 2]` / path too long | Move the folder to a short path such as `C:\vtm_app`. |
| SSL or proxy errors (university network) | Try another network, or `pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements-dev.txt`. |
| `'streamlit' is not recognized` | Start it with `.venv\Scripts\python -m streamlit run streamlit_app.py`. |
| `Port 8501 is already in use` | Close the other Streamlit window, or add `--server.port 8502`. |
| Sidebar says the models were saved with another scikit-learn version | The wrong scikit-learn is installed: `.venv\Scripts\python -m pip install scikit-learn==1.6.1`. |
| Windows Firewall asks about Python | Allow on private networks (only needed to open the app from another device). |

## Deploy on Streamlit Community Cloud (free)

1. Create a GitHub repository and upload this whole folder, including `data/exports/` (about 28 MB; every
   file is under GitHub's 100 MB limit).
2. Sign in at share.streamlit.io with the same GitHub account and choose **Create app → Deploy a public app
   from GitHub**.
3. Pick the repository and branch, and set the main file to `streamlit_app.py`.
4. Open **Advanced settings** and choose **Python 3.13** (or 3.12), then **Deploy**.
5. The first start installs the packages and takes a few minutes. A free app goes to sleep after a period
   without visitors; open the link a few minutes before the symposium so it is awake.

For the symposium, also keep a local copy running on a laptop (`streamlit run streamlit_app.py`), which
works without internet.

## Updating the export package

Replace the contents of `data/exports/` with the new package from the notebook and run `python -m pytest`.
The app checks every file against the SHA-256 recorded in `metadata.json` and shows a message only if one does not match.
