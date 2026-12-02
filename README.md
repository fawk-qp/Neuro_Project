<p align="center">
  <img src="./docs/assets/banner.svg" alt="Neuro_Project — EEG Mental State Classification" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/fawk-qp/Neuro_Project/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/fawk-qp/Neuro_Project/ci.yml?branch=main&style=flat-square&label=CI&labelColor=090B10&color=34D399" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Python-3.14-090B10?style=flat-square&labelColor=00F0FF&logo=python&logoColor=090B10" alt="Python 3.14" />
  <img src="https://img.shields.io/badge/XGBoost-98.06%25%20CV-090B10?style=flat-square&labelColor=8B5CF6" alt="XGBoost 98.06% CV" />
  <img src="https://img.shields.io/badge/FastAPI-0.100%2B-090B10?style=flat-square&labelColor=FF2A85&logo=fastapi&logoColor=FFFFFF" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Streamlit-1.49%2B-090B10?style=flat-square&labelColor=E2E8F0&logo=streamlit&logoColor=090B10" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Docker-Compose-090B10?style=flat-square&labelColor=00F0FF&logo=docker&logoColor=090B10" alt="Docker Compose" />
  <img src="https://img.shields.io/badge/License-MIT-090B10?style=flat-square&labelColor=34D399" alt="MIT License" />
</p>

<p align="center">
  <strong>EEG Mental State Classification</strong> · Research software for EEG-based mental state classification, Welch spectral rhythm analysis, and interactive inspection of synthetic EEG captures (ITMO Stars research prototype — <strong>not</strong> a medical diagnostic system).
</p>

<p align="center">
  <img src="./docs/assets/divider.svg" alt="" width="100%" />
</p>

## Live Dashboard Preview

<p align="center">
  <img src="./docs/screenshots/dashboard.png" alt="Synthetic EEG analytics dashboard" width="100%" />
</p>

<p align="center">
  <em>Streamlit dashboard running the deterministic synthetic sandbox (<code>?demo=1</code>): raw AF3/F3/FC5/T7 channels, dataset metrics, and the rendered EEG plot.</em>
</p>

<p align="center">
  <img src="./docs/assets/divider.svg" alt="" width="100%" />
</p>

## What is implemented

- **Two dashboard data sources**
  - **CSV dataset** - loads the bundled `mental-state.csv`, or a user-uploaded
    CSV, and displays the engineered feature table.
  - **Synthetic EEG sandbox** - generates a reproducible four-channel raw EEG
    capture in the Streamlit Python process, with no network dependency.
- **Signal and feature inspection** - data preview, dataset metrics, raw channel
  line plot for synthetic captures, and grouped feature exploration for CSV
  data.
- **State classification through the API** - the CSV path sends a 989-value
  engineered feature vector to `POST /predict` and renders the predicted state,
  confidence, class probabilities, and an interpretation report.
- **Spectral rhythm analysis** - Welch power spectral density for the delta,
  theta, alpha, beta, and gamma bands, with per-channel tables, bar charts, and
  a heatmap.
- **Offline quick-check CLI** - validates the synthetic generator, Python
  syntax, bundled model metadata, and one real model prediction without network
  access. Dataset and live API checks are opt-in.
- **CI** - GitHub Actions runs a compile check, an import smoke test, the quick
  check, and the unit test suite on Python 3.14.

### Synthetic sandbox contract

`analytics.generate_synthetic_eeg()` builds a deterministic multi-channel
segment from a seed:

| Parameter | Range / values | Default |
| :--- | :--- | :--- |
| Mental state | `relax` (label 0), `concentration` (1), `fatigue` (2) | `relax` |
| Duration | 2-10 seconds | 4 s |
| Sampling rate | 64-256 Hz | 128 Hz |
| Additive noise | Dashboard: 0.0-0.5 of per-channel RMS; generator: 0.0-10.0 | 0.25 |
| Seed | `numpy.random.default_rng` seed | 42 |

The generator accepts noise fractions up to `analytics.MAX_NOISE = 10.0` and
raises `ValueError` above that bound; the dashboard slider deliberately exposes
only the narrower 0.0-0.5 range.

Each state uses a different band-amplitude profile. For example, relax
emphasises the 10 Hz alpha band, while concentration emphasises the 20 Hz beta
band. The generator returns the channels `AF3`, `F3`, `FC5`, `T7`, and a `Label`
column.

Classification is intentionally **disabled in synthetic mode**. The trained
artifact expects 989 engineered tabular features, while the sandbox produces raw
EEG channels. The dashboard explains this in the classification tab instead of
sending incompatible data to the model. Classification is available only for
the CSV source.

<p align="center">
  <img src="./docs/assets/divider.svg" alt="" width="100%" />
</p>

## Architecture

| Component | Technology | Role |
| :--- | :--- | :--- |
| Dashboard | Streamlit 1.49+ | CSV inspection, synthetic sandbox, plots, spectral analysis |
| API | FastAPI + Uvicorn | Health endpoint and model inference |
| Analytics | NumPy, pandas, SciPy | Synthetic generator and Welch band power |
| Model artifacts | scikit-learn / XGBoost + joblib | Exported classifier, scaler, and feature metadata |
| Training pipeline | scikit-learn, XGBoost, optional PyTorch/SHAP imports | `neuro_project_v2.py` experiments and artifact export |
| Tests | `unittest` | Generator, dashboard contract, quick-check CLI |

The exported production classifier is **XGBoost** (`models/model.pkl`) with 989
feature names and three target classes recorded in `models/model_meta.json`.
`models/scaler.pkl` is also shipped; the API applies it only when the recorded
best model is `LogisticRegression`, matching the training and quick-check
contracts. The optional PyTorch and SHAP imports in the training script are
dependencies for experimentation and are not used by the deployed API.

---

## Getting started

### Requirements

- Python 3.14 (the version used by CI and the Docker image)
- `pip`
- Optional: Docker with Compose

Install dependencies without changing the pinned major versions:

```bash
git clone https://github.com/fawk-qp/Neuro_Project.git
cd Neuro_Project
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

`requirements.txt` pins NumPy 2.x, XGBoost 3.3.x, and Streamlit 1.49+. The
dashboard uses Streamlit's `width="stretch"` API, which requires a recent
Streamlit release.

### Run locally

Start the API and the dashboard in separate terminals:

```bash
# Terminal 1 - inference API on port 8000
uvicorn api:app --host 127.0.0.1 --port 8000

# Terminal 2 - Streamlit dashboard on port 8501
streamlit run dashboard.py
```

Then open <http://127.0.0.1:8501>. The API documentation is available at
<http://127.0.0.1:8000/docs>.

On Windows, `start.bat` creates or activates `.venv`, installs dependencies on
first use, starts the API, and then launches Streamlit.

### Docker Compose

```bash
docker compose up -d --build
```

| Service | URL |
| :--- | :--- |
| Streamlit dashboard | <http://localhost:8501> |
| FastAPI docs | <http://localhost:8000/docs> |

The Compose stack runs the API and dashboard as separate containers on a shared
network and passes `API_URL=http://eeg-api:8000` to the dashboard.

### Open the synthetic sandbox directly

The dashboard selects the synthetic source when the `demo` query parameter is
`1`:

```text
http://127.0.0.1:8501/?demo=1
```

This is the mode used for the screenshot above. It does not require the API.

---

## Using the dashboard

### CSV dataset mode

1. Leave **Data source** set to `CSV dataset`.
2. Either upload a CSV or rely on the bundled `mental-state.csv`, which is
   loaded automatically when present.
3. Inspect the feature preview and grouped feature plots in **Signal
   distribution**.
4. Open **State classification** and press **Run classification**. The
   dashboard samples one row, drops `Label`, and pads or truncates the vector to
   exactly 989 features before calling the API. The bundled CSV has 988 numeric
   features; the missing final model feature, `spectral_entropy`, is appended as
   `0.0` by that padding step.
5. Open **Spectral analysis** and press **Compute rhythms** to calculate band
   power for every numeric channel.

Classification requires a reachable API. If the API is unavailable, the
dashboard reports a connection error and leaves the rest of the analysis
usable.

### Synthetic EEG sandbox

1. Set **Data source** to `Synthetic EEG sandbox`, or open `?demo=1`.
2. Choose the mental state, duration, sampling rate, noise level, and seed.
3. Inspect the generated channel plot and dataset metrics.
4. Use **Spectral analysis** to compute the five frequency bands. For the
   default relax capture, alpha is expected to dominate beta.

Changing a sidebar parameter regenerates the capture. The same seed and
parameters produce identical samples.

---

## FastAPI service

The service loads `models/model.pkl`, `models/scaler.pkl`, and
`models/model_meta.json` at startup when they are present. Only `model.pkl` is
required for inference: if it is missing, `GET /` reports
`degraded (model missing)` and `POST /predict` returns HTTP 503. The other
artifacts are optional. The scaler is applied only when the metadata records
`LogisticRegression` as the best model; if it is absent, LogisticRegression
inference runs on unscaled features. Without `model_meta.json`, the service has
no expected feature names, so it skips feature-count and order validation and
uses the built-in target names.

### `GET /`

Returns service status, the loaded model name, the recorded cross-validation
accuracy, and the expected feature count.

### `POST /predict`

Request body:

```json
{
  "features": {
    "lag1_mean_0": 0.0
  }
}
```

`features` may be:

- a list of **exactly 989** floats, in the order stored in
  `models/model_meta.json`; or
- an object keyed by feature name. Missing feature names are filled with `0.0`,
  so a partial object is a valid request.

A list with the wrong length returns HTTP 400. Non-finite values (NaN and
infinities) are replaced with `0.0` before inference.

Example response:

```json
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

The values above are illustrative. Run the endpoint with a real feature vector
to obtain actual probabilities.

<p align="center">
  <img src="./docs/assets/divider.svg" alt="" width="100%" />
</p>

## Verification

### Offline quick check

```bash
python -B quick_check.py
```

The default run executes four checks:

1. deterministic synthetic generation and relax/concentration band contrast;
2. AST parsing of every Python entry point;
3. model metadata validation (989 features, three target names);
4. one real 989-feature prediction through the bundled artifacts.

Optional checks:

```bash
# Validate the CSV schema and first row
python -B quick_check.py --dataset

# Validate an explicit dataset path
python -B quick_check.py --dataset path/to/data.csv

# Check a running API
python -B quick_check.py --api-url http://127.0.0.1:8000

# Skip loading the model artifacts
python -B quick_check.py --skip-model
```

Every result is printed as `PASS`, `FAIL`, or `SKIP`. The process exits with
code `0` unless at least one check fails; skipped checks do not fail the run.

### Unit tests

```bash
python -B -m unittest discover -s tests -v
```

The suite covers the synthetic generator, the dashboard source contract, and
the quick-check CLI, including its reporting and exit-code behaviour.

### Compile check

```bash
python -m compileall -q analytics.py api.py dashboard.py neuro_project.py neuro_project_v2.py quick_check.py tests
```

---

## Dataset and model

`mental-state.csv` contains 989 columns: 988 numeric engineered features plus
the `Label` target. The feature names follow the aggregation scheme of the EEG
brainwave mental state dataset described by Jordan J. Bird et al. (IEEE 2018).
`Label` values map as follows:

| Label | State |
| :---: | :--- |
| 0 | Relax / Neutral |
| 1 | Concentration |
| 2 | Mental Fatigue |

The bundled CSV has no subject column, so `neuro_project_v2.py` falls back to
5-fold `StratifiedKFold`. Subject-wise grouping (`StratifiedGroupKFold` or
`GroupKFold`) is used only when a subject column is present with more than five
distinct subjects; that reduces identity leakage. The CSV's 988 numeric
features are one short of the model's 989 inputs, so the dashboard pads the
vector with `0.0` for the model's final `spectral_entropy` feature. The recorded
XGBoost cross-validation accuracy in `models/model_meta.json` is **98.06%**:

| Metric | Value | Source |
| :--- | :--- | :--- |
| Best model | XGBoost | `models/model_meta.json` |
| Cross-validation accuracy | 0.9806 | `models/model_meta.json` |
| Input features | 989 | `models/model_meta.json` |
| Target classes | Relax/Neutral, Concentration, Mental Fatigue | `models/model_meta.json` |

This figure is a cross-validation result from the project pipeline, not an
independent held-out benchmark. Accuracy depends on the split protocol and the
dataset version, and should be re-measured before making comparative claims.

To regenerate artifacts and analysis plots:

```bash
python neuro_project_v2.py
```

The script reads `mental-state.csv`, writes `models/model.pkl`,
`models/scaler.pkl`, `models/model_meta.json`, and the figures under `output/`.

---

## Repository layout

```text
.
├── analytics.py              # Synthetic EEG generator and Welch rhythm analysis
├── api.py                    # FastAPI health and prediction endpoints
├── dashboard.py              # Streamlit UI (CSV and synthetic modes)
├── quick_check.py            # Offline-first verification CLI
├── neuro_project.py          # Baseline scikit-learn experiment
├── neuro_project_v2.py       # Feature engineering, CV, and artifact export
├── mental-state.csv          # Bundled engineered feature table
├── models/                   # Exported model, scaler, and metadata
├── output/                   # Pre-generated EDA and model figures
├── tests/                    # unittest suite
├── docs/screenshots/         # Documentation screenshots
├── .github/workflows/ci.yml  # Python 3.14 CI pipeline
├── .streamlit/config.toml    # Light dashboard theme
├── Dockerfile
└── docker-compose.yml
```

---

## Limitations

- The system is a research prototype and is not intended for medical or
  clinical diagnosis.
- Synthetic signals are deterministic mixtures of band-limited sinusoids plus
  noise. They are useful for UI and algorithm checks, not for physiological
  validity claims.
- The classifier consumes pre-engineered tabular features. It does not process
  raw EEG channels, and the synthetic sandbox therefore cannot be classified.
- There is no live device streaming integration (Muse, Emotiv, or otherwise).
- The deployed API uses the exported model artifact only. Training experiments,
  optional SHAP analysis, and model comparison are not part of the dashboard
  runtime.
- The bundled dataset does not include subject identifiers, which limits
  subject-wise evaluation unless an augmented CSV is supplied.

<p align="center">
  <img src="./docs/assets/divider.svg" alt="" width="100%" />
</p>

## License

MIT License. See [LICENSE](LICENSE).

**Author:** Radim ([`@fawk-qp`](https://github.com/fawk-qp)), ITMO Stars research project.
