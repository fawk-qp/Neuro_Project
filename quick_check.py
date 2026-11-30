"""Offline-first quick checks for the Neuro project.

The CLI verifies the pieces a deployment depends on without requiring a live
API or network access. Model checks load the bundled artifacts by default and
can be skipped with ``--skip-model``. The dataset and API checks are opt-in.

Exit code is 0 when no check fails; skipped checks do not fail the run.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, TextIO

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
DEFAULT_DATASET_PATH = Path("mental-state.csv")
MODEL_FEATURE_COUNT = 989
EXPECTED_TARGETS = {
    "0": "Relax/Neutral",
    "1": "Concentration",
    "2": "Mental Fatigue",
}
SYNTAX_FILES = (
    "analytics.py",
    "api.py",
    "dashboard.py",
    "neuro_project.py",
    "neuro_project_v2.py",
    "quick_check.py",
)

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one named quick check."""

    name: str
    status: str
    detail: str = ""


def _ascii(value: object) -> str:
    """Coerce an arbitrary value into printable, single-line ASCII."""
    text = " ".join(str(value).splitlines())
    return text.encode("ascii", "backslashreplace").decode("ascii")


def format_result(result: CheckResult) -> str:
    """Render one result as a single ASCII line."""
    suffix = f": {_ascii(result.detail)}" if result.detail else ""
    return f"[{result.status}] {_ascii(result.name)}{suffix}"


def print_results(results: Iterable[CheckResult], stream: TextIO | None = None) -> None:
    """Print results and a short summary to ``stream``."""
    target = stream or sys.stdout
    results = list(results)
    for result in results:
        print(format_result(result), file=target)

    passed = sum(result.status == PASS for result in results)
    failed = sum(result.status == FAIL for result in results)
    skipped = sum(result.status == SKIP for result in results)
    print(
        f"Quick check: {passed} passed, {failed} failed, {skipped} skipped",
        file=target,
    )


def check_synthetic_generator() -> CheckResult:
    """Verify deterministic generation and the 10 Hz alpha signature."""
    name = "synthetic generator"
    try:
        import numpy as np

        import analytics

        relax = analytics.generate_synthetic_eeg(
            duration_s=4.0, fs=128, state="relax", noise=0.25, seed=42
        )
        expected_shape = (512, len(analytics.SYNTHETIC_CHANNELS) + 1)
        if relax.shape != expected_shape:
            return CheckResult(
                name, FAIL, f"expected shape {expected_shape}, got {relax.shape}"
            )
        if list(relax.columns) != list(analytics.SYNTHETIC_CHANNELS) + ["Label"]:
            return CheckResult(name, FAIL, "unexpected synthetic column layout")
        channel_values = relax[list(analytics.SYNTHETIC_CHANNELS)].to_numpy()
        if not np.isfinite(channel_values).all():
            return CheckResult(name, FAIL, "generator produced non-finite samples")
        if set(relax["Label"].unique()) != {0}:
            return CheckResult(name, FAIL, "relax state label must be 0")

        concentration = analytics.generate_synthetic_eeg(
            duration_s=4.0, fs=128, state="concentration", noise=0.25, seed=42
        )
        if set(concentration["Label"].unique()) != {1}:
            return CheckResult(name, FAIL, "concentration state label must be 1")

        def mean_power(frame: object, low: float, high: float) -> float:
            values = [
                analytics.EEGRhythmAnalyzer.bandpower(
                    frame[channel].to_numpy(), 128, low, high
                )
                for channel in analytics.SYNTHETIC_CHANNELS
            ]
            return float(np.mean(values))

        relax_alpha = mean_power(relax, 8.0, 13.0)
        relax_beta = mean_power(relax, 13.0, 30.0)
        concentration_alpha = mean_power(concentration, 8.0, 13.0)
        concentration_beta = mean_power(concentration, 13.0, 30.0)

        if relax_alpha <= 2.0 * relax_beta:
            return CheckResult(
                name,
                FAIL,
                f"relax alpha ({relax_alpha:.1f}) does not dominate beta "
                f"({relax_beta:.1f})",
            )
        if concentration_beta <= 2.0 * concentration_alpha:
            return CheckResult(
                name,
                FAIL,
                f"concentration beta ({concentration_beta:.1f}) does not dominate "
                f"alpha ({concentration_alpha:.1f})",
            )
        return CheckResult(
            name,
            PASS,
            f"512 samples, relax alpha {relax_alpha:.1f} > beta {relax_beta:.1f}",
        )
    except Exception as error:  # noqa: BLE001 - checks must report, not crash
        return CheckResult(name, FAIL, f"{type(error).__name__}: {error}")


def check_syntax(root: Path = ROOT) -> CheckResult:
    """Parse the project's Python entry points into an AST."""
    name = "syntax"
    root = Path(root)
    try:
        parsed: list[str] = []
        missing: list[str] = []
        for filename in SYNTAX_FILES:
            path = root / filename
            if not path.is_file():
                missing.append(filename)
                continue
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            parsed.append(filename)
        if missing:
            return CheckResult(name, FAIL, f"missing files: {', '.join(missing)}")
        return CheckResult(name, PASS, f"parsed {len(parsed)} Python files")
    except SyntaxError as error:
        location = f"{error.filename}:{error.lineno}"
        return CheckResult(name, FAIL, f"syntax error at {location}: {error.msg}")
    except Exception as error:  # noqa: BLE001 - checks must report, not crash
        return CheckResult(name, FAIL, f"{type(error).__name__}: {error}")


def _read_metadata(model_dir: Path) -> tuple[dict[str, object] | None, str | None]:
    path = Path(model_dir) / "model_meta.json"
    if not path.is_file():
        return None, f"missing {path.name}"
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return None, f"invalid {path.name}: {error}"
    if not isinstance(metadata, dict):
        return None, f"{path.name} must contain a JSON object"
    return metadata, None


def check_model_metadata(model_dir: Path = MODEL_DIR) -> CheckResult:
    """Verify metadata feature count and target names."""
    name = "model metadata"
    metadata, error = _read_metadata(Path(model_dir))
    if metadata is None:
        return CheckResult(name, FAIL, error or "metadata unavailable")

    feature_names = metadata.get("feature_names")
    if not isinstance(feature_names, list) or not all(
        isinstance(feature, str) for feature in feature_names
    ):
        return CheckResult(name, FAIL, "feature_names must be a list of strings")
    if len(feature_names) != MODEL_FEATURE_COUNT:
        return CheckResult(
            name,
            FAIL,
            f"expected {MODEL_FEATURE_COUNT} features, found {len(feature_names)}",
        )

    target_names = metadata.get("target_names")
    if not isinstance(target_names, dict):
        return CheckResult(name, FAIL, "target_names must be a JSON object")
    if target_names != EXPECTED_TARGETS:
        return CheckResult(
            name, FAIL, f"target names differ from expected {sorted(EXPECTED_TARGETS)}"
        )

    best_model = metadata.get("best_model")
    if not isinstance(best_model, str) or not best_model:
        return CheckResult(name, FAIL, "best_model must be a non-empty string")

    return CheckResult(
        name,
        PASS,
        f"{best_model}, {len(feature_names)} features, "
        f"{len(target_names)} target classes",
    )


def check_model_prediction(model_dir: Path = MODEL_DIR) -> CheckResult:
    """Load the model and run one 989-feature prediction."""
    name = "model prediction"
    model_dir = Path(model_dir)
    model_path = model_dir / "model.pkl"
    if not model_path.is_file():
        return CheckResult(name, FAIL, f"missing {model_path.name}")

    metadata, error = _read_metadata(model_dir)
    if metadata is None:
        return CheckResult(name, FAIL, error or "metadata unavailable")
    feature_names = metadata.get("feature_names")
    target_names = metadata.get("target_names")
    if not isinstance(feature_names, list) or len(feature_names) != MODEL_FEATURE_COUNT:
        return CheckResult(
            name, FAIL, f"metadata must list {MODEL_FEATURE_COUNT} feature names"
        )
    if not isinstance(target_names, dict):
        return CheckResult(name, FAIL, "target_names must be a JSON object")

    try:
        import joblib
        import numpy as np
        import pandas as pd

        model = joblib.load(model_path)
        scaler_path = model_dir / "scaler.pkl"
        if not scaler_path.is_file():
            return CheckResult(name, FAIL, f"missing {scaler_path.name}")
        scaler = joblib.load(scaler_path)
        if not hasattr(scaler, "transform"):
            return CheckResult(name, FAIL, "loaded scaler has no transform method")

        features = pd.DataFrame(
            [[0.0] * len(feature_names)], columns=list(feature_names)
        )
        scaled_features = scaler.transform(features)
        if metadata.get("best_model") == "LogisticRegression":
            features = scaled_features

        if not hasattr(model, "predict"):
            return CheckResult(name, FAIL, "loaded artifact has no predict method")
        class_index = int(model.predict(features)[0])
        if str(class_index) not in target_names:
            return CheckResult(
                name, FAIL, f"predicted unknown class index {class_index}"
            )

        if not hasattr(model, "predict_proba"):
            return CheckResult(name, FAIL, "loaded artifact has no predict_proba")
        probabilities = np.asarray(model.predict_proba(features)[0], dtype=float)
        if len(probabilities) != len(target_names):
            return CheckResult(
                name,
                FAIL,
                f"got {len(probabilities)} probabilities for "
                f"{len(target_names)} targets",
            )
        probability_sum = float(probabilities.sum())
        if not np.isclose(probability_sum, 1.0, atol=1e-5):
            return CheckResult(
                name, FAIL, f"probabilities sum to {probability_sum:.6f}"
            )

        confidence = float(probabilities.max())
        state = str(target_names[str(class_index)])
        return CheckResult(
            name,
            PASS,
            f"{state} (confidence {confidence:.4f}, probability sum "
            f"{probability_sum:.6f}; model and scaler loaded)",
        )
    except Exception as error:  # noqa: BLE001 - checks must report, not crash
        return CheckResult(name, FAIL, f"{type(error).__name__}: {error}")


def check_dataset(path: Path = DEFAULT_DATASET_PATH) -> CheckResult:
    """Validate the CSV header and first row without loading the full file."""
    name = "dataset schema"
    resolved = Path(path)
    if not resolved.is_absolute() and not resolved.is_file():
        resolved = ROOT / resolved
    if not resolved.is_file():
        return CheckResult(name, FAIL, f"missing dataset {path}")

    try:
        with resolved.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            first_row = next(reader, None)
    except OSError as error:
        return CheckResult(name, FAIL, f"cannot read dataset: {error}")

    if not header:
        return CheckResult(name, FAIL, "dataset is empty")
    if "Label" not in header:
        return CheckResult(name, FAIL, "header is missing the Label column")

    feature_columns = [column for column in header if column != "Label"]
    if len(feature_columns) != MODEL_FEATURE_COUNT - 1:
        return CheckResult(
            name,
            FAIL,
            f"expected {MODEL_FEATURE_COUNT - 1} feature columns, "
            f"found {len(feature_columns)}",
        )
    if len(header) != MODEL_FEATURE_COUNT:
        return CheckResult(
            name,
            FAIL,
            f"expected {MODEL_FEATURE_COUNT} columns including Label, "
            f"found {len(header)}",
        )
    if first_row is None:
        return CheckResult(name, FAIL, "dataset has no data rows")
    if len(first_row) != len(header):
        return CheckResult(
            name,
            FAIL,
            f"first row has {len(first_row)} values for {len(header)} columns",
        )

    try:
        label = int(float(first_row[header.index("Label")]))
    except ValueError:
        return CheckResult(name, FAIL, "Label column is not numeric")
    if label not in {0, 1, 2}:
        return CheckResult(name, FAIL, f"unexpected label value {label}")

    return CheckResult(
        name,
        PASS,
        f"{len(feature_columns)} feature columns + Label, first label {label}",
    )


def check_api(api_url: str, timeout: float = 5.0) -> CheckResult:
    """Perform an opt-in live health request against the FastAPI service."""
    name = "api health"
    url = api_url.rstrip("/") + "/"
    try:
        import requests

        response = requests.get(url, timeout=timeout)
        if response.status_code != 200:
            return CheckResult(
                name, FAIL, f"{url} returned HTTP {response.status_code}"
            )
        payload = response.json()
        if not isinstance(payload, dict):
            return CheckResult(name, FAIL, "health response is not a JSON object")
        status = payload.get("status")
        if status != "active":
            return CheckResult(
                name, FAIL, f"status is {status!r}, expected 'active'"
            )
        model_loaded = payload.get("model_loaded")
        if model_loaded in (None, "", "None"):
            return CheckResult(
                name, FAIL, "status is active but model_loaded is empty"
            )
        return CheckResult(
            name,
            PASS,
            f"{url} status active, model {model_loaded!r}",
        )
    except Exception as error:  # noqa: BLE001 - checks must report, not crash
        return CheckResult(name, FAIL, f"{type(error).__name__}: {error}")


def run_checks(
    *,
    skip_model: bool = False,
    dataset_path: Path | None = None,
    api_url: str | None = None,
    root: Path = ROOT,
    model_dir: Path | None = None,
) -> list[CheckResult]:
    """Run the selected checks in display order."""
    model_directory = Path(model_dir) if model_dir is not None else Path(root) / "models"
    results = [check_synthetic_generator(), check_syntax(root)]

    if skip_model:
        results.extend(
            [
                CheckResult("model metadata", SKIP, "disabled by --skip-model"),
                CheckResult("model prediction", SKIP, "disabled by --skip-model"),
            ]
        )
    else:
        results.extend(
            [
                check_model_metadata(model_directory),
                check_model_prediction(model_directory),
            ]
        )

    if dataset_path is not None:
        results.append(check_dataset(dataset_path))
    if api_url:
        results.append(check_api(api_url))
    return results


def main(argv: list[str] | None = None) -> int:
    """Run the quick checks and return a process exit code."""
    parser = argparse.ArgumentParser(
        description="Run offline-first checks for the Neuro project."
    )
    parser.add_argument(
        "--skip-model",
        action="store_true",
        help="skip loading the bundled model artifacts",
    )
    parser.add_argument(
        "--dataset",
        nargs="?",
        const=str(DEFAULT_DATASET_PATH),
        default=None,
        metavar="PATH",
        help="also validate the CSV dataset schema (default: mental-state.csv)",
    )
    parser.add_argument(
        "--api-url",
        default=None,
        metavar="URL",
        help="also perform a live GET request against the API base URL",
    )
    args = parser.parse_args(argv)

    dataset_path = Path(args.dataset) if args.dataset else None
    results = run_checks(
        skip_model=args.skip_model,
        dataset_path=dataset_path,
        api_url=args.api_url,
    )
    print_results(results)
    return 1 if any(result.status == FAIL for result in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
