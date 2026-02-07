"""Tests for model validation utilities."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.validation import validate_fitted_ebm


class TestValidation:
    """Tests for validate_fitted_ebm."""

    def test_unfitted_model_raises(self):
        """An unfitted model should raise ValueError."""
        from interpret.glassbox import ExplainableBoostingClassifier

        ebm = ExplainableBoostingClassifier()
        with pytest.raises(Exception):
            validate_fitted_ebm(ebm)

    def test_fitted_model_passes(self):
        """A properly fitted model should pass validation."""
        from interpret.glassbox import ExplainableBoostingClassifier
        from sklearn.datasets import make_classification

        X, y = make_classification(n_samples=100, n_features=3, random_state=42)
        ebm = ExplainableBoostingClassifier(max_rounds=10, random_state=42)
        ebm.fit(X, y)

        # Should not raise
        validate_fitted_ebm(ebm)

    def test_missing_attribute_raises(self):
        """A model with a missing required attribute should raise ValueError."""

        class FakeModel:
            has_fitted_ = True

        with pytest.raises(ValueError, match="missing required attributes"):
            validate_fitted_ebm(FakeModel())
