"""Tests for JSON export and import functionality."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def fitted_ebm():
    """Train a small EBM model for testing."""
    from interpret.glassbox import ExplainableBoostingClassifier
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=200, n_features=4, n_informative=3, random_state=42
    )
    ebm = ExplainableBoostingClassifier(
        feature_names=["f1", "f2", "f3", "f4"],
        max_bins=32,
        max_rounds=50,
        random_state=42,
    )
    ebm.fit(X, y)
    return ebm


@pytest.fixture
def fitted_ebm_regressor():
    """Train a small EBM regressor for testing."""
    from interpret.glassbox import ExplainableBoostingRegressor
    from sklearn.datasets import make_regression

    X, y = make_regression(
        n_samples=200, n_features=4, n_informative=3, random_state=42
    )
    ebm = ExplainableBoostingRegressor(
        feature_names=["f1", "f2", "f3", "f4"],
        max_bins=32,
        max_rounds=50,
        random_state=42,
    )
    ebm.fit(X, y)
    return ebm


class TestJsonExport:
    """Tests for to_json and to_json_file."""

    def test_to_json_minimal(self, fitted_ebm):
        from src.export.json_export import to_json

        result = to_json(fitted_ebm, detail="minimal")
        assert "version" in result
        assert result["version"] == "1.0"
        assert "ebm" in result

        ebm_data = result["ebm"]
        assert "features" in ebm_data
        assert "terms" in ebm_data
        assert "intercept" in ebm_data
        assert "outputs" in ebm_data

        # Minimal should NOT include standard_deviations or bagged_scores
        for term in ebm_data["terms"]:
            assert "standard_deviations" not in term
            assert "bagged_scores" not in term
            assert "bin_weights" not in term

    def test_to_json_interpretable(self, fitted_ebm):
        from src.export.json_export import to_json

        result = to_json(fitted_ebm, detail="interpretable")
        ebm_data = result["ebm"]

        # Interpretable should include standard_deviations and bin_weights
        for term in ebm_data["terms"]:
            assert "bin_weights" in term

    def test_to_json_all(self, fitted_ebm):
        from src.export.json_export import to_json

        result = to_json(fitted_ebm, detail="all")
        ebm_data = result["ebm"]

        assert "implementation" in ebm_data
        assert ebm_data["implementation"] == "python"
        assert "implementation_params" in ebm_data

    def test_to_json_classification_has_classes(self, fitted_ebm):
        from src.export.json_export import to_json

        result = to_json(fitted_ebm)
        output = result["ebm"]["outputs"][0]
        assert output["task"] == "classification"
        assert "classes" in output

    def test_to_json_regression(self, fitted_ebm_regressor):
        from src.export.json_export import to_json

        result = to_json(fitted_ebm_regressor)
        output = result["ebm"]["outputs"][0]
        assert output["task"] == "regression"

    def test_to_json_is_json_serializable(self, fitted_ebm):
        from src.export.json_export import to_json

        result = to_json(fitted_ebm)
        # Should not raise
        json_str = json.dumps(result)
        assert len(json_str) > 0

    def test_to_json_file(self, fitted_ebm, tmp_path):
        from src.export.json_export import to_json_file

        output = tmp_path / "test_model.json"
        result_path = to_json_file(fitted_ebm, output)

        assert result_path.exists()
        with open(result_path) as f:
            data = json.load(f)
        assert "version" in data
        assert "ebm" in data

    def test_invalid_detail_raises(self, fitted_ebm):
        from src.export.json_export import to_json

        with pytest.raises(ValueError, match="Unrecognized detail level"):
            to_json(fitted_ebm, detail="invalid")


class TestJsonRoundTrip:
    """Tests for JSON export -> import round-trip."""

    def test_roundtrip_classification(self, fitted_ebm, tmp_path):
        from interpret.glassbox import ExplainableBoostingClassifier
        from src.export.json_export import to_json_file
        from src.export.json_import import from_json_file

        # Export
        json_path = to_json_file(fitted_ebm, tmp_path / "model.json", detail="all")

        # Import
        new_ebm = ExplainableBoostingClassifier()
        from_json_file(new_ebm, json_path)

        # Verify attributes restored
        assert new_ebm.has_fitted_
        assert len(new_ebm.feature_names_in_) == len(fitted_ebm.feature_names_in_)
        assert len(new_ebm.term_features_) == len(fitted_ebm.term_features_)
        assert new_ebm.link_ == fitted_ebm.link_

    def test_roundtrip_regression(self, fitted_ebm_regressor, tmp_path):
        from interpret.glassbox import ExplainableBoostingRegressor
        from src.export.json_export import to_json_file
        from src.export.json_import import from_json_file

        json_path = to_json_file(
            fitted_ebm_regressor, tmp_path / "model.json", detail="all"
        )

        new_ebm = ExplainableBoostingRegressor()
        from_json_file(new_ebm, json_path)

        assert new_ebm.has_fitted_
        assert new_ebm.link_ == fitted_ebm_regressor.link_
