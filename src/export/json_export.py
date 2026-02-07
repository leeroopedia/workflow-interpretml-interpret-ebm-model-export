"""JSON export for fitted EBM models.

Serializes a fitted Explainable Boosting Machine into a JSON-compatible dictionary
structure. Supports multiple detail levels from minimal (core shape functions only)
to full (complete model state for reconstruction).
"""

import json
import logging
from itertools import groupby
from math import isnan
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from ..utils.helpers import identify_task
from ..utils.validation import validate_fitted_ebm

logger = logging.getLogger(__name__)

# Detail level mapping
_DETAIL_LEVELS = {
    "minimal": 0,
    "interpretable": 1,
    "mergeable": 2,
    "all": 3,
}


def _jsonify_item(val: float) -> Any:
    """Convert a float value to a JSON-safe representation.

    JSON does not support NaN or Infinity, so these are converted to string
    representations that can be round-tripped.

    Args:
        val: Float value to convert.

    Returns:
        The original value, or a string representation for special floats.
    """
    if isnan(val):
        return "nan"
    elif val == np.inf:
        return "+inf"
    elif val == -np.inf:
        return "-inf"
    return val


def _jsonify_lists(vals: list) -> list:
    """Recursively convert special float values in nested lists to JSON-safe strings.

    Args:
        vals: List of values (possibly nested) to convert.

    Returns:
        The modified list (modified in place and returned for convenience).
    """
    if len(vals) != 0:
        if isinstance(vals[0], float):
            for idx, val in enumerate(vals):
                if isnan(val):
                    vals[idx] = "nan"
                elif val == np.inf:
                    vals[idx] = "+inf"
                elif val == -np.inf:
                    vals[idx] = "-inf"
        else:
            for nested in vals:
                if isinstance(nested, list):
                    _jsonify_lists(nested)
    return vals


def _serialize_features(ebm: Any, level: int) -> list:
    """Serialize feature definitions (names, types, bins, bounds).

    Args:
        ebm: Fitted EBM model.
        level: Detail level (0=minimal, 1=interpretable, 2=mergeable, 3=all).

    Returns:
        List of feature dictionaries.
    """
    unique_val_counts = getattr(ebm, "unique_val_counts_", None)
    feature_bounds = getattr(ebm, "feature_bounds_", None)
    histogram_weights = getattr(ebm, "histogram_weights_", None)

    features = []
    for i in range(len(ebm.bins_)):
        feature = {}
        feature["name"] = ebm.feature_names_in_[i]
        feature_type = ebm.feature_types_in_[i]
        feature["type"] = feature_type

        if level >= 1 and unique_val_counts is not None:
            feature["num_unique_vals"] = int(unique_val_counts[i])

        if feature_type in ("nominal", "ordinal"):
            categories = []
            for bins in ebm.bins_[i]:
                leveled_categories = []
                feature_categories = list(map(tuple, map(reversed, bins.items())))
                feature_categories.sort()
                for _, category_iter in groupby(feature_categories, lambda x: x[0]):
                    category_group = [category for _, category in category_iter]
                    if len(category_group) == 1:
                        leveled_categories.append(category_group[0])
                    else:
                        leveled_categories.append(category_group)
                categories.append(leveled_categories)
            feature["categories"] = categories

        elif feature_type == "continuous":
            cuts = []
            for bins in ebm.bins_[i]:
                cuts.append(bins.tolist())
            feature["cuts"] = cuts
            if level >= 1:
                if feature_bounds is not None:
                    feature_min = feature_bounds[i, 0]
                    if not isnan(feature_min):
                        feature["min"] = _jsonify_item(feature_min)
                    feature_max = feature_bounds[i, 1]
                    if not isnan(feature_max):
                        feature["max"] = _jsonify_item(feature_max)
                if histogram_weights is not None:
                    feature_histogram_weights = histogram_weights[i]
                    if feature_histogram_weights is not None:
                        feature["histogram_weights"] = (
                            feature_histogram_weights.tolist()
                        )
        else:
            raise ValueError(f"Unsupported feature type: {feature_type}")

        features.append(feature)

    return features


def _serialize_terms(ebm: Any, level: int) -> list:
    """Serialize term definitions (feature associations, scores, weights).

    Args:
        ebm: Fitted EBM model.
        level: Detail level.

    Returns:
        List of term dictionaries.
    """
    standard_deviations_all = getattr(ebm, "standard_deviations_", None)
    bagged_scores_all = getattr(ebm, "bagged_scores_", None)

    terms = []
    for term_idx in range(len(ebm.term_features_)):
        term = {}
        term["term_features"] = [
            ebm.feature_names_in_[feature_idx]
            for feature_idx in ebm.term_features_[term_idx]
        ]
        term["scores"] = _jsonify_lists(ebm.term_scores_[term_idx].tolist())

        if level >= 1 and standard_deviations_all is not None:
            standard_deviations = standard_deviations_all[term_idx]
            if standard_deviations is not None:
                term["standard_deviations"] = _jsonify_lists(
                    standard_deviations.tolist()
                )

        if level >= 2 and bagged_scores_all is not None:
            bagged_scores = bagged_scores_all[term_idx]
            if bagged_scores is not None:
                term["bagged_scores"] = _jsonify_lists(bagged_scores.tolist())

        if level >= 1:
            term["bin_weights"] = _jsonify_lists(
                ebm.bin_weights_[term_idx].tolist()
            )

        terms.append(term)

    return terms


def _serialize_outputs(ebm: Any, level: int) -> list:
    """Serialize output configuration (task type, classes, link function).

    Args:
        ebm: Fitted EBM model.
        level: Detail level.

    Returns:
        List containing a single output configuration dictionary.
    """
    output = {}
    task = identify_task(ebm.link_)
    output["task"] = task

    if task == "classification":
        output["classes"] = ebm.classes_.tolist()
    elif task == "regression":
        if level >= 3:
            min_target = getattr(ebm, "min_target_", None)
            if min_target is not None and not isnan(min_target):
                output["min_target"] = _jsonify_item(min_target)
            max_target = getattr(ebm, "max_target_", None)
            if max_target is not None and not isnan(max_target):
                output["max_target"] = _jsonify_item(max_target)

    output["link"] = ebm.link_
    output["link_param"] = _jsonify_item(ebm.link_param_)

    return [output]


def _serialize_implementation_params(ebm: Any) -> Dict[str, Any]:
    """Extract implementation parameters from the model for full serialization.

    Args:
        ebm: Fitted EBM model.

    Returns:
        Dictionary of implementation parameters.
    """
    param_names = [
        "feature_names", "feature_types", "max_bins", "max_interaction_bins",
        "interactions", "exclude", "validation_size", "outer_bags", "inner_bags",
        "learning_rate", "greedy_ratio", "smoothing_rounds",
        "interaction_smoothing_rounds", "max_rounds", "early_stopping_rounds",
        "early_stopping_tolerance", "min_samples_leaf", "min_hessian",
        "reg_alpha", "reg_lambda", "max_delta_step", "max_leaves",
        "objective", "n_jobs", "random_state",
        "epsilon", "delta", "composition", "bin_budget_frac",
        "privacy_bounds", "privacy_target_min", "privacy_target_max",
    ]
    params = {}
    for name in param_names:
        if hasattr(ebm, name):
            params[name] = getattr(ebm, name)
    return params


def _to_json_inner(ebm: Any, detail: str = "all") -> Dict[str, Any]:
    """Convert the inner model state to a JSON-serializable dictionary.

    This is the core serialization function that traverses all model components
    and creates a structured dictionary representation.

    Args:
        ebm: Fitted EBM model.
        detail: Level of detail to include. One of:
            - "minimal": Core shape functions and feature definitions only.
            - "interpretable": Adds standard deviations, bin weights, histogram data.
            - "mergeable": Adds bagged scores for merge_ebms operations.
            - "all": Complete model state including implementation parameters.

    Returns:
        Dictionary containing the serialized model.

    Raises:
        ValueError: If detail level is not recognized.
    """
    level = _DETAIL_LEVELS.get(detail)
    if level is None:
        raise ValueError(
            f"Unrecognized detail level: '{detail}'. "
            f"Must be one of: {list(_DETAIL_LEVELS.keys())}"
        )

    j: Dict[str, Any] = {}

    # Output configuration (task, classes, link function)
    j["outputs"] = _serialize_outputs(ebm, level)

    # Intercept
    if isinstance(ebm.intercept_, float):
        j["intercept"] = [_jsonify_item(ebm.intercept_)]
    else:
        j["intercept"] = _jsonify_lists(ebm.intercept_.tolist())

    # Bagged intercept
    bagged_intercept = getattr(ebm, "bagged_intercept_", None)
    if bagged_intercept is not None:
        j["bagged_intercept"] = _jsonify_lists(bagged_intercept.tolist())

    # Privacy noise scales (level 3 only)
    if level >= 3:
        for attr_name in ("noise_scale_binning_", "noise_scale_boosting_"):
            val = getattr(ebm, attr_name, None)
            if val is not None:
                key = attr_name.rstrip("_")
                j[key] = _jsonify_item(val)

    # Bag weights (level 2+)
    if level >= 2:
        bag_weights = getattr(ebm, "bag_weights_", None)
        if bag_weights is not None:
            j["bag_weights"] = _jsonify_lists(bag_weights.tolist())

    # Best iteration (level 3 only)
    if level >= 3:
        best_iteration = getattr(ebm, "best_iteration_", None)
        if best_iteration is not None:
            j["best_iteration"] = best_iteration.tolist()

    # Implementation parameters (level 3 only)
    if level >= 3:
        j["implementation"] = "python"
        j["implementation_params"] = _serialize_implementation_params(ebm)

    # Feature definitions
    j["features"] = _serialize_features(ebm, level)

    # Term definitions
    j["terms"] = _serialize_terms(ebm, level)

    return j


def to_json(ebm: Any, detail: str = "all") -> Dict[str, Any]:
    """Export a fitted EBM model to a JSON-serializable dictionary.

    This is the primary entry point for JSON export. The resulting dictionary
    can be passed to ``json.dumps()`` for serialization.

    Args:
        ebm: A fitted ExplainableBoostingClassifier or ExplainableBoostingRegressor.
        detail: Level of detail to include. Options:
            - ``"minimal"``: Core shape functions and feature definitions.
              Suitable for lightweight deployment.
            - ``"interpretable"``: Adds standard deviations, bin weights,
              and histogram data. Suitable for visualization.
            - ``"mergeable"``: Adds bagged scores needed for ``merge_ebms()``.
              Suitable for federated learning.
            - ``"all"`` (default): Complete model state including
              implementation parameters. Suitable for full reconstruction.

    Returns:
        Dictionary with keys ``"version"`` and ``"ebm"`` containing the
        serialized model.

    Raises:
        ValueError: If the model is not fitted or the detail level is invalid.

    Example:
        >>> from interpret.glassbox import ExplainableBoostingClassifier
        >>> ebm = ExplainableBoostingClassifier()
        >>> ebm.fit(X_train, y_train)
        >>> from src.export import to_json
        >>> model_dict = to_json(ebm, detail="interpretable")
        >>> import json
        >>> json.dumps(model_dict, indent=2)
    """
    validate_fitted_ebm(ebm)

    logger.info("Exporting EBM model to JSON (detail=%s)...", detail)
    inner = _to_json_inner(ebm, detail)

    outer = {
        "version": "1.0",
        "ebm": inner,
    }

    n_features = len(inner.get("features", []))
    n_terms = len(inner.get("terms", []))
    logger.info(
        "JSON export complete: %d features, %d terms, detail=%s",
        n_features, n_terms, detail,
    )

    return outer


def to_json_file(
    ebm: Any,
    output_path: Union[str, Path],
    detail: str = "all",
    indent: int = 2,
) -> Path:
    """Export a fitted EBM model to a JSON file.

    Convenience wrapper around ``to_json()`` that writes directly to a file.

    Args:
        ebm: A fitted EBM model.
        output_path: Path for the output JSON file.
        detail: Level of detail (see ``to_json()``).
        indent: JSON indentation level for readability.

    Returns:
        Path to the written file.

    Example:
        >>> to_json_file(ebm, "model_export.json", detail="minimal")
    """
    output_path = Path(output_path)
    model_dict = to_json(ebm, detail=detail)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(model_dict, f, indent=indent)

    logger.info("Model written to %s", output_path)
    return output_path
