"""Tests for helper utility functions."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.helpers import generate_term_names, identify_task, inv_link


class TestIdentifyTask:
    """Tests for identify_task."""

    def test_classification_links(self):
        assert identify_task("logit") == "classification"
        assert identify_task("mlogit") == "classification"
        assert identify_task("vlogit") == "classification"
        assert identify_task("monoclassification") == "classification"

    def test_regression_links(self):
        assert identify_task("identity") == "regression"
        assert identify_task("log") == "regression"

    def test_unknown_link_raises(self):
        with pytest.raises(ValueError, match="Unsupported link function"):
            identify_task("unknown")


class TestInvLink:
    """Tests for inv_link."""

    def test_identity(self):
        scores = np.array([1.0, 2.0, 3.0])
        result = inv_link(scores, "identity")
        np.testing.assert_array_equal(result, scores)

    def test_log(self):
        scores = np.array([0.0, 1.0])
        result = inv_link(scores, "log")
        np.testing.assert_array_almost_equal(result, [1.0, np.e])

    def test_logit(self):
        scores = np.array([0.0])
        result = inv_link(scores, "logit")
        np.testing.assert_array_almost_equal(result, [0.5])

    def test_unknown_raises(self):
        with pytest.raises(ValueError):
            inv_link(np.array([1.0]), "unknown")


class TestGenerateTermNames:
    """Tests for generate_term_names."""

    def test_single_feature_terms(self):
        names = generate_term_names(["age", "income"], [(0,), (1,)])
        assert names == ["age", "income"]

    def test_interaction_terms(self):
        names = generate_term_names(
            ["age", "income", "credit"],
            [(0,), (1,), (0, 2)],
        )
        assert names == ["age", "income", "age & credit"]

    def test_empty(self):
        names = generate_term_names([], [])
        assert names == []
