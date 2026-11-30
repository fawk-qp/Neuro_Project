"""Unit tests for the offline quick-check CLI.

The tests never touch the network and never require the production artifacts:
model checks are pointed at temporary directories, and the CLI runner is
injected where a full process run would be wasteful.
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import joblib
import numpy as np

import quick_check

EXPECTED_TARGETS = {
    "0": "Relax/Neutral",
    "1": "Concentration",
    "2": "Mental Fatigue",
}


class _FakeModel:
    """Minimal classifier that satisfies the prediction-check contract."""

    def predict(self, features: object) -> np.ndarray:
        return np.array([2])

    def predict_proba(self, features: object) -> np.ndarray:
        return np.array([[0.2, 0.3, 0.5]])


class _FakeScaler:
    """Stand-in for the serialized scaler artifact."""

    def transform(self, features: object) -> object:
        return features


class _FakeResponse:
    def __init__(self, status_code: int, payload: object) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> object:
        return self._payload


def _write_metadata(model_dir: Path, feature_count: int = 989) -> None:
    metadata = {
        "best_model": "FakeModel",
        "cv_accuracy": 0.99,
        "feature_names": [f"feature_{index}" for index in range(feature_count)],
        "target_names": EXPECTED_TARGETS,
    }
    (model_dir / "model_meta.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )


class QuickCheckCliTests(unittest.TestCase):
    def test_format_result_is_ascii_and_tagged(self) -> None:
        line = quick_check.format_result(
            quick_check.CheckResult("generator", "PASS", "ok")
        )
        self.assertEqual(line, "[PASS] generator: ok")
        self.assertTrue(line.isascii())

    def test_format_result_sanitizes_non_ascii_details(self) -> None:
        line = quick_check.format_result(
            quick_check.CheckResult("api health", "FAIL", "ошибка\nсети")
        )
        self.assertTrue(line.isascii())
        self.assertNotIn("\n", line)

    def test_failed_check_makes_main_return_nonzero(self) -> None:
        results = [
            quick_check.CheckResult("generator", "PASS", "ok"),
            quick_check.CheckResult("model", "FAIL", "missing artifact"),
        ]
        output = io.StringIO()
        with mock.patch.object(quick_check, "run_checks", return_value=results):
            with redirect_stdout(output):
                exit_code = quick_check.main([])

        self.assertEqual(exit_code, 1)
        self.assertIn("[FAIL] model: missing artifact", output.getvalue())

    def test_skip_model_flag_marks_model_checks_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            results = quick_check.run_checks(
                skip_model=True, model_dir=Path(directory)
            )

        statuses = {result.name: result.status for result in results}
        self.assertEqual(statuses.get("model metadata"), "SKIP")
        self.assertEqual(statuses.get("model prediction"), "SKIP")
        self.assertNotIn("FAIL", statuses.values())

    def test_main_passes_flags_to_the_runner(self) -> None:
        result = [quick_check.CheckResult("generator", "PASS", "ok")]
        with mock.patch.object(
            quick_check, "run_checks", return_value=result
        ) as runner:
            with redirect_stdout(io.StringIO()):
                exit_code = quick_check.main(
                    ["--skip-model", "--dataset", "--api-url", "http://localhost:9"]
                )

        self.assertEqual(exit_code, 0)
        runner.assert_called_once()
        kwargs = runner.call_args.kwargs
        self.assertTrue(kwargs["skip_model"])
        self.assertEqual(kwargs["dataset_path"], Path("mental-state.csv"))
        self.assertEqual(kwargs["api_url"], "http://localhost:9")

    def test_skip_output_is_ascii(self) -> None:
        results = [
            quick_check.CheckResult("model metadata", "SKIP", "disabled by flag")
        ]
        output = io.StringIO()
        quick_check.print_results(results, stream=output)
        self.assertTrue(output.getvalue().isascii())
        self.assertIn("[SKIP] model metadata: disabled by flag", output.getvalue())


class QuickCheckCheckTests(unittest.TestCase):
    def test_generator_check_passes(self) -> None:
        result = quick_check.check_synthetic_generator()
        self.assertEqual(result.status, "PASS", msg=result.detail)

    def test_metadata_check_accepts_expected_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            _write_metadata(model_dir)
            result = quick_check.check_model_metadata(model_dir)

        self.assertEqual(result.status, "PASS", msg=result.detail)
        self.assertIn("989", result.detail)

    def test_metadata_check_rejects_wrong_feature_count(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            _write_metadata(model_dir, feature_count=988)
            result = quick_check.check_model_metadata(model_dir)

        self.assertEqual(result.status, "FAIL")
        self.assertIn("989", result.detail)

    def test_prediction_check_accepts_temp_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            _write_metadata(model_dir)
            joblib.dump(_FakeModel(), model_dir / "model.pkl")
            joblib.dump(_FakeScaler(), model_dir / "scaler.pkl")
            result = quick_check.check_model_prediction(model_dir)

        self.assertEqual(result.status, "PASS", msg=result.detail)
        self.assertIn("Mental Fatigue", result.detail)

    def test_prediction_check_requires_scaler_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            _write_metadata(model_dir)
            joblib.dump(_FakeModel(), model_dir / "model.pkl")
            result = quick_check.check_model_prediction(model_dir)

        self.assertEqual(result.status, "FAIL")
        self.assertIn("scaler.pkl", result.detail)

    def test_api_check_requires_active_status(self) -> None:
        response = _FakeResponse(
            200, {"status": "active", "model_loaded": "XGBoost"}
        )
        with mock.patch("requests.get", return_value=response):
            result = quick_check.check_api("http://api.test")

        self.assertEqual(result.status, "PASS", msg=result.detail)
        self.assertIn("active", result.detail)

    def test_api_check_rejects_degraded_status(self) -> None:
        response = _FakeResponse(
            200,
            {
                "status": "degraded (model missing)",
                "model_loaded": "None",
            },
        )
        with mock.patch("requests.get", return_value=response):
            result = quick_check.check_api("http://api.test")

        self.assertEqual(result.status, "FAIL")
        self.assertIn("degraded", result.detail)

    def test_prediction_check_fails_without_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            _write_metadata(model_dir)
            result = quick_check.check_model_prediction(model_dir)

        self.assertEqual(result.status, "FAIL")
        self.assertIn("model.pkl", result.detail)

    def test_dataset_check_accepts_expected_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset_path = Path(directory) / "dataset.csv"
            header = [f"feature_{index}" for index in range(988)] + ["Label"]
            dataset_path.write_text(
                ",".join(header) + "\n" + ",".join(["0.0"] * 988 + ["1"]) + "\n",
                encoding="utf-8",
            )
            result = quick_check.check_dataset(dataset_path)

        self.assertEqual(result.status, "PASS", msg=result.detail)
        self.assertIn("988", result.detail)

    def test_dataset_check_rejects_missing_label(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset_path = Path(directory) / "dataset.csv"
            header = [f"feature_{index}" for index in range(989)]
            dataset_path.write_text(
                ",".join(header) + "\n" + ",".join(["0.0"] * 989) + "\n",
                encoding="utf-8",
            )
            result = quick_check.check_dataset(dataset_path)

        self.assertEqual(result.status, "FAIL")
        self.assertIn("Label", result.detail)


if __name__ == "__main__":
    unittest.main()
