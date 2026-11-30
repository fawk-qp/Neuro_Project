"""Static contract tests for the Streamlit dashboard.

The dashboard is a script, so these tests parse its source instead of importing
it (importing would execute Streamlit side effects).
"""

from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path

DASHBOARD_PATH = Path(__file__).resolve().parents[1] / "dashboard.py"
CYRILLIC = re.compile(r"[А-Яа-яЁё]")


def _call_name(node: ast.AST) -> str | None:
    """Return a dotted call/attribute name for common AST shapes."""
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _call_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def _walk_calls(node: ast.AST) -> list[ast.Call]:
    return [child for child in ast.walk(node) if isinstance(child, ast.Call)]


def _decorator_names(function: ast.FunctionDef) -> list[str]:
    names: list[str] = []
    for decorator in function.decorator_list:
        name = _call_name(decorator)
        if name:
            names.append(name)
    return names


def _references_name(node: ast.AST, name: str) -> bool:
    return any(
        isinstance(child, ast.Name) and child.id == name for child in ast.walk(node)
    )


class DashboardContractTests(unittest.TestCase):
    """Contract for the English CSV/synthetic dashboard modes."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.source = DASHBOARD_PATH.read_text(encoding="utf-8")
        cls.tree = ast.parse(cls.source, filename=str(DASHBOARD_PATH))
        cls.functions = {
            node.name: node
            for node in ast.walk(cls.tree)
            if isinstance(node, ast.FunctionDef)
        }
        cls.constants: dict[str, object] = {}
        for node in ast.walk(cls.tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if not isinstance(target, ast.Name):
                        continue
                    try:
                        cls.constants[target.id] = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        continue

    def test_source_options_are_english(self) -> None:
        self.assertEqual(self.constants.get("CSV_SOURCE"), "CSV dataset")
        self.assertEqual(
            self.constants.get("SYNTHETIC_SOURCE"), "Synthetic EEG sandbox"
        )

    def test_demo_query_parameter_selects_synthetic_mode(self) -> None:
        self.assertEqual(self.constants.get("DEMO_QUERY_PARAM"), "demo")
        self.assertEqual(self.constants.get("DEMO_QUERY_VALUE"), "1")
        self.assertIn("st.query_params", self.source)

    def test_classification_disabled_message_is_english(self) -> None:
        message = self.constants.get("CLASSIFICATION_DISABLED_MESSAGE")
        self.assertIsInstance(message, str)
        assert isinstance(message, str)
        self.assertIn("989", message)
        lowered = message.lower()
        self.assertIn("engineered features", lowered)
        self.assertIn("synthetic", lowered)
        self.assertIn("disabled", lowered)
        self.assertIsNone(CYRILLIC.search(message))

    def test_csv_and_synthetic_loaders_are_cached(self) -> None:
        for name in ("load_csv_data", "load_synthetic_data"):
            with self.subTest(loader=name):
                function = self.functions.get(name)
                self.assertIsNotNone(function, msg=f"{name} is missing")
                assert function is not None
                self.assertIn("st.cache_data", _decorator_names(function))

    def test_synthetic_loader_consumes_generator_contract(self) -> None:
        function = self.functions.get("load_synthetic_data")
        self.assertIsNotNone(function)
        assert function is not None
        calls = [
            call
            for call in _walk_calls(function)
            if _call_name(call) == "generate_synthetic_eeg"
        ]
        self.assertEqual(len(calls), 1)
        keywords = {keyword.arg for keyword in calls[0].keywords}
        self.assertTrue(
            {"duration_s", "fs", "state", "noise", "seed"}.issubset(keywords),
            msg=f"missing synthetic keyword arguments: {keywords}",
        )

    def test_prediction_request_is_isolated_from_the_synthetic_branch(self) -> None:
        prediction = self.functions.get("request_prediction")
        self.assertIsNotNone(prediction, msg="request_prediction helper is missing")
        assert prediction is not None
        self.assertTrue(
            any(
                _call_name(call) == "requests.post"
                for call in _walk_calls(prediction)
            ),
            msg="request_prediction must own the HTTP prediction call",
        )

        synthetic_guards = [
            node
            for node in ast.walk(self.tree)
            if isinstance(node, ast.If) and _references_name(node.test, "synthetic_mode")
        ]
        self.assertTrue(synthetic_guards, msg="no synthetic_mode guard found")
        for guard in synthetic_guards:
            body_calls = [
                call
                for statement in guard.body
                for call in _walk_calls(statement)
            ]
            called = {_call_name(call) for call in body_calls}
            self.assertNotIn("requests.post", called)
            self.assertNotIn("request_prediction", called)

        disabled_guards = [
            guard
            for guard in synthetic_guards
            if any(
                isinstance(child, ast.Call)
                and _call_name(child) == "st.info"
                and any(
                    isinstance(arg, ast.Name)
                    and arg.id == "CLASSIFICATION_DISABLED_MESSAGE"
                    for arg in child.args
                )
                for statement in guard.body
                for child in ast.walk(statement)
            )
        ]
        self.assertTrue(
            disabled_guards,
            msg="synthetic mode must render the classification-disabled message",
        )

    def test_figures_are_closed_after_rendering(self) -> None:
        closes = [
            call
            for call in _walk_calls(self.tree)
            if _call_name(call) == "plt.close"
        ]
        self.assertGreaterEqual(len(closes), 3)

    def test_dashboard_text_has_no_cyrillic(self) -> None:
        violations = [
            node.value
            for node in ast.walk(self.tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and CYRILLIC.search(node.value)
        ]
        self.assertEqual(violations, [])


if __name__ == "__main__":
    unittest.main()
