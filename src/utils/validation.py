"""Validation utilities for ensuring EBM models are fitted and exportable."""

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Required attributes on a fitted EBM model
_REQUIRED_ATTRIBUTES = [
    "has_fitted_",
    "term_scores_",
    "bins_",
    "feature_names_in_",
    "feature_types_in_",
    "term_features_",
    "intercept_",
    "link_",
    "link_param_",
]


def validate_fitted_ebm(ebm: Any) -> None:
    """Validate that an EBM model is fitted and has all required attributes for export.

    This checks that the model has been through the full training pipeline and
    that all necessary attributes (term scores, bins, feature metadata, intercept)
    are available for serialization.

    Args:
        ebm: A fitted ExplainableBoostingClassifier or ExplainableBoostingRegressor.

    Raises:
        ValueError: If the model is not fitted or is missing required attributes.
    """
    # Try sklearn's check_is_fitted first
    try:
        from sklearn.utils.validation import check_is_fitted
        check_is_fitted(ebm, "has_fitted_")
    except ImportError:
        # Fall back to manual check if sklearn is not available
        if not getattr(ebm, "has_fitted_", False):
            raise ValueError(
                "The EBM model has not been fitted. "
                "Call model.fit(X, y) before exporting."
            )

    missing = [attr for attr in _REQUIRED_ATTRIBUTES if not hasattr(ebm, attr)]
    if missing:
        raise ValueError(
            f"The EBM model is missing required attributes for export: {missing}. "
            "Ensure the model has completed the full training pipeline."
        )

    logger.info("EBM model validation passed - model is ready for export.")
