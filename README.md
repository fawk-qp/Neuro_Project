<p align="center">
  <img src="./docs/assets/banner.svg" alt="Neuro_Project — EEG Mental State Classification" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/fawk-qp/Neuro_Project/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/fawk-qp/Neuro_Project/ci.yml?branch=main&style=flat-square&label=CI&labelColor=0B0E14&color=141A24" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Python-3.14-141A24?style=flat-square&labelColor=0B0E14&logo=python&logoColor=F2F4F8" alt="Python 3.14" />
  <img src="https://img.shields.io/badge/XGBoost-98.06%25%20CV-141A24?style=flat-square&labelColor=0B0E14" alt="XGBoost 98.06% CV" />
  <img src="https://img.shields.io/badge/FastAPI-0.100%2B-141A24?style=flat-square&labelColor=0B0E14&logo=fastapi&logoColor=F2F4F8" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Streamlit-1.49%2B-141A24?style=flat-square&labelColor=0B0E14&logo=streamlit&logoColor=F2F4F8" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Tests-45%2F45%20Pass-141A24?style=flat-square&labelColor=0B0E14" alt="45/45 Tests Pass" />
  <img src="https://img.shields.io/badge/License-MIT-141A24?style=flat-square&labelColor=0B0E14" alt="MIT License" />
</p>

<p align="center">
  <strong>EEG Mental State Classification</strong> · Research software for EEG mental-state classification, Welch spectral rhythm analysis, and deterministic synthetic EEG inspection (ITMO Stars research prototype — <strong>not</strong> a medical diagnostic system).
</p>

**XGBoost CV: 98.06%** mean accuracy with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on `mental-state.csv`. Folds are row-level, not subject-held-out: the bundled CSV has no subject IDs.

## Offline Verification

```bash
python -B quick_check.py
python -B -m unittest discover -s tests -v
```

Local output with Python 3.14.6 (individual test lines omitted):

```text
[PASS] synthetic generator: 512 samples, relax alpha 180.5 > beta 12.1
[PASS] syntax: parsed 6 Python files
[PASS] model metadata: XGBoost, 989 features, 3 target classes
[PASS] model prediction: Relax/Neutral (confidence 0.9678, probability sum 1.000000; model and scaler loaded)
Quick check: 4 passed, 0 failed, 0 skipped
----------------------------------------------------------------------
Ran 45 tests in 0.463s

OK
```

<p align="center">
  <img src="./docs/assets/divider.svg" alt="" width="100%" />
</p>

## Live Dashboard Preview

<p align="center">
  <img src="./docs/screenshots/dashboard.png" alt="Light clinical EEG Telemetry workstation showing acquisition controls, 6-cell telemetry readout, and four stacked synthetic EEG traces labeled AF3, F3, FC5, and T7." width="100%" />
</p>

<p align="center">
  <em>The EEG Trace Viewer in the Streamlit sandbox (<code>?demo=1</code>) shows a reproducible Relax capture: 512 samples per channel over 4 seconds at 128 Hz, plotted on a shared amplitude scale (µV) with channel amplitude statistics.</em>
</p>

<p align="center">
  <img src="./docs/assets/divider.svg" alt="" width="100%" />
</p>

## Pipeline & Architecture

```mermaid
flowchart LR
    RAW["Synthetic / EEG Signals (AF3, F3, FC5, T7 · CSV 988 cols)"] --> FEAT["Spectral & Temporal Features (Welch PSD · 989-dim vector)"]
    FEAT --> MODEL["XGBoost Classifier (98.06% Row-Level Stratified 5-Fold CV · model.pkl)"]
    MODEL --> API["FastAPI Inference (POST /predict)"]
    RAW --> SANDBOX["Streamlit ?demo=1 Sandbox & Welch Band Plots"]
    API --> SANDBOX
```

- **Two isolated data paths:** CSV datasets (`mental-state.csv` or uploads) route a 989-feature vector (`spectral_entropy` zero-padded if 988 columns) to `POST /predict`, while `?demo=1` runs raw 4-channel synthetic captures locally for Welch spectral rhythm inspection with classification intentionally disabled.
- **Bundled artifacts:** `models/model.pkl` (XGBoost), `models/scaler.pkl` (applied only when metadata selects `LogisticRegression`), and `models/model_meta.json` (`989` feature names, `0.9806` CV accuracy).

<p align="center">
  <img src="./docs/assets/divider.svg" alt="" width="100%" />
</p>

## Deep-Dives

<details>
<summary><strong>Synthetic Sandbox Contract &amp; Dashboard Modes</strong></summary>

`analytics.generate_synthetic_eeg()` generates reproducible four-channel raw EEG segments (`AF3`, `F3`, `FC5`, `T7`, `Label`) via `numpy.random.default_rng`:

| Parameter | Generator / Dashboard Range | Default |
| :--- | :--- | :--- |
| Mental state | `relax` (`0`, 10 Hz alpha peak), `concentration` (`1`, 20 Hz beta peak), `fatigue` (`2`) | `relax` |
| Duration | `2–10` seconds | `4 s` |
| Sampling rate | `64–256` Hz | `128 Hz` |
| Additive noise | Dashboard slider: `0.0–0.5` RMS; generator cap: `analytics.MAX_NOISE = 10.0` | `0.25` |
| Seed | Integer seed | `42` |

- **CSV dataset mode:** Automatically loads `mental-state.csv` (988 numeric features + `Label`), pads `spectral_entropy = 0.0` to match the 989-feature contract, and queries `POST /predict` for predicted class, confidence, probabilities, and `EEGInterpreter` report.
- **Synthetic sandbox (`?demo=1`):** Opens directly at `http://127.0.0.1:8501/?demo=1` without requiring the FastAPI server; classification is explicitly blocked on raw channels to avoid invalid feature feeding.

</details>

<details>
<summary><strong>FastAPI Inference Contract &amp; Payload Examples</strong></summary>

- `GET /` returns service status (`degraded (model missing)` if `model.pkl` is absent), active model name, cross-validation accuracy, and expected feature count (`989`).
- `POST /predict` accepts either an ordered 989-float array or a partial/complete `dict[str, float]` keyed by feature name (missing features default to `0.0`; `NaN`/`Inf` sanitize to `0.0`; wrong-length lists return HTTP `400`; missing model returns HTTP `503`).

```json
// Request: POST /predict
{
  "features": {
    "lag1_mean_0": 0.0
  }
}
```

```json
// Illustrative response
{
  "class_index": 1,
  "prediction": "Concentration",
  "confidence": 0.9125,
  "probabilities": {
    "Relax/Neutral": 0.0521,
    "Concentration": 0.9125,
    "Mental Fatigue": 0.0354
  },
  "model_used": "XGBoost"
}
```

Environment variables: `API_URL` (set to `http://eeg-api:8000` in `docker-compose.yml`, defaults to `http://127.0.0.1:8000` locally).

</details>

<details>
<summary><strong>Dataset Metrics, Training Pipeline &amp; Full Test Matrix (45/45)</strong></summary>

| Artifact / Metric | Value | Source |
| :--- | :--- | :--- |
| Best model | `XGBoost` | `models/model_meta.json` |
| Row-level stratified 5-fold mean accuracy | `0.9806` (`98.06%`) | [`models/model_meta.json`](models/model_meta.json), [`neuro_project_v2.py`](neuro_project_v2.py) |
| Feature Schema | `989` features (`0` Relax/Neutral, `1` Concentration, `2` Mental Fatigue) | `models/model_meta.json` |
| Dataset (`mental-state.csv`) | `988` numeric EEG features + `Label` (Bird et al., IEEE 2018 feature scheme) | `mental-state.csv` |

The training script only takes the grouped CV branch when it detects a subject column with more than five unique subjects. That branch was not used for the published score.

### Test &amp; Verification Matrix

| Suite | Scope | Command | Result |
| :--- | :--- | :--- | :--- |
| `tests/test_synthetic.py` | 21 tests: determinism, band dominance, finite noise bounds, validation | `python -B -m unittest discover -s tests -v` | Pass |
| `tests/test_quick_check.py` | 16 tests: CLI exit codes, ASCII output, metadata/API/model contracts | `python -B -m unittest discover -s tests -v` | Pass |
| `tests/test_dashboard_contract.py` | 8 tests: English UI text, `?demo=1` isolation, figure cleanup | `python -B -m unittest discover -s tests -v` | Pass |
| `quick_check.py` | Synthetic band check, 6-file AST parse, metadata &amp; live XGBoost inference | `python -B quick_check.py` (`--dataset`, `--api-url`, `--skip-model`) | `4/4 PASS` |
| Compile &amp; CI | Syntax compile + import smoke + quick check + 45 unit tests (Python 3.14) | `python -m compileall -q analytics.py api.py dashboard.py neuro_project.py neuro_project_v2.py quick_check.py tests` | Pass |

Run `python neuro_project_v2.py` to retrain the model artifacts and regenerate all six figures in [`output/`](output/) (`01_eda_overview.png` through `06_shap_summary.png`).

</details>

<details>
<summary><strong>Repository Layout &amp; Limitations</strong></summary>

```text
.
├── analytics.py              # Synthetic EEG generator and Welch rhythm analysis
├── api.py                    # FastAPI health and prediction endpoints
├── dashboard.py              # Streamlit UI (CSV and ?demo=1 synthetic modes)
├── quick_check.py            # Offline-first verification CLI
├── neuro_project.py          # Baseline scikit-learn experiment
├── neuro_project_v2.py       # Feature engineering, CV, EDA/SHAP plots, artifact export
├── mental-state.csv          # Bundled engineered feature table
├── models/                   # Exported XGBoost model, scaler, and model_meta.json
├── output/                   # Clinical EDA, CV comparison, and SHAP plots (01–06)
├── tests/                    # 45 unittest specs
└── docs/                     # Screenshots and Echidna monochrome assets
```

- Research prototype only — not a medical or clinical diagnostic tool.
- No live headset streaming (Muse/Emotiv) and no classification on raw synthetic waveforms.

</details>

<p align="center">
  <img src="./docs/assets/divider.svg" alt="" width="100%" />
</p>

## Quick Start

```bash
git clone https://github.com/fawk-qp/Neuro_Project.git && cd Neuro_Project
python -m venv .venv && .venv\Scripts\activate   # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Offline verification (4 quick checks + 45 unit tests)
python -B quick_check.py && python -B -m unittest discover -s tests -v

# Local runtime (or use Docker: docker compose up -d --build)
uvicorn api:app --host 127.0.0.1 --port 8000
streamlit run dashboard.py   # Sandbox shortcut: http://127.0.0.1:8501/?demo=1
```

MIT License · See [`LICENSE`](LICENSE) · Author: **Radim** ([`@fawk-qp`](https://github.com/fawk-qp)), ITMO Stars research project.
