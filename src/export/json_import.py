"""JSON import for reconstructing EBM models from exported JSON.

Loads a JSON dictionary (produced by ``to_json`` / ``to_json_file``) back into
a functional EBM model object. This enables model sharing and round-trip
serialization.

Note: This functionality mirrors InterpretML's ``UNTESTED_from_jsonable``
and should be considered experimental.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from ..utils.helpers import generate_term_names, identify_task

logger = logging.getLogger(__name__)


def _dejsonify_item(val: Any) -> Any:
    """Convert JSON string representations of special floats back to float values.

    Args:
        val: Value to convert. String "nan", "+inf", "-inf" are converted.

    Returns:
        The numeric value, or the original value if not a special string.
    """
    if val == "nan":
        return np.nan
    if val == "+inf":
        return np.inf
    if val == "-inf":
        return -np.inf
    return val


def _dejsonify_lists(vals: list) -> list:
    """Recursively convert special float strings in nested lists back to floats.

    Args:
        vals: List of values (possibly nested) to convert.

    Returns:
        The modified list.
    """
    for idx, val in enumerate(vals):
        if isinstance(val, str):
            if val == "nan":
                vals[idx] = np.nan
            elif val == "+inf":
                vals[idx] = np.inf
            elif val == "-inf":
                vals[idx] = -np.inf
        elif isinstance(val, list):
            _dejsonify_lists(val)
    return vals


def from_json(ebm: Any, jsonable: Dict[str, Any]) -> None:
    """Populate an EBM model from a JSON dictionary.

    Takes an empty (unfitted) EBM model instance and restores all fitted
    attributes from the JSON representation, making it functional for
    predictions and explanations.

    Args:
        ebm: An empty EBM model instance (ExplainableBoostingClassifier,
            ExplainableBoostingRegressor, or EBMModel).
        jsonable: Dictionary with ``"version"`` and ``"ebm"`` keys,
            as produced by ``to_json()``.

    Raises:
        ValueError: If the JSON structure is invalid or incompatible with
            the provided model type.

    Example:
        >>> from interpret.glassbox import ExplainableBoostingClassifier
        >>> ebm = ExplainableBoostingClassifier()
        >>> from src.export import from_json
        >>> import json
        >>> with open("model.json") as f:
        ...     model_dict = json.load(f)
        >>> from_json(ebm, model_dict)
        >>> ebm.predict(X_test)  # model is now functional
    """
    logger.info("Loading EBM model from JSON...")

    data = jsonable["ebm"]

    # Parse outputs (link function, task, classes)
    link = None
    classes = None
    min_target = None
    max_target = None

    for output_json in data["outputs"]:
        if link is not None:
            raise ValueError("Multiple outputs not supported currently.")

        link = output_json["link"]
        link_param = _dejsonify_item(output_json["link_param"])
        task = identify_task(link)

        if task == "classification":
            classes = np.array(output_json["classes"], np.object_)
        elif task == "regression":
            min_target = output_json.get("min_target")
            max_target = output_json.get("max_target")

    # Parse intercept
    intercept = np.array(data["intercept"], np.float64)
    bagged_intercept = data.get("bagged_intercept")
    if bagged_intercept is not None:
        bagged_intercept = np.array(bagged_intercept, np.float64)

    # Parse bag weights and best iteration
    bag_weights = data.get("bag_weights")
    if bag_weights is not None:
        bag_weights = np.array(bag_weights, np.float64)

    best_iteration = data.get("best_iteration")
    if best_iteration is not None:
        best_iteration = np.array(best_iteration, np.int64)

    # Parse features
    names_to_idx: Dict[str, int] = {}
    bins: List[Any] = []
    feature_names: List[str] = []
    feature_types: List[str] = []
    feature_bounds_list: List[tuple] = []
    unique_val_counts_list: List[int] = []
    histogram_weights_list: List[Optional[np.ndarray]] = []

    for i, feature_json in enumerate(data["features"]):
        feature_name = feature_json["name"]
        feature_names.append(feature_name)
        names_to_idx[feature_name] = i

        feature_type = feature_json["type"]
        feature_types.append(feature_type)

        num_unique = feature_json.get("num_unique_vals", 0)
        unique_val_counts_list.append(num_unique)

        if feature_type in ["nominal", "ordinal"]:
            levels = []
            for level in feature_json["categories"]:
                idx = 1
                feature_bins: Dict[str, int] = {}
                for category in level:
                    if isinstance(category, list):
                        for item in category:
                            feature_bins[item] = idx
                    else:
                        feature_bins[category] = idx
                    idx += 1
                levels.append(feature_bins)
            bins.append(levels)
            feature_bounds_list.append((np.nan, np.nan))
            histogram_weights_list.append(None)

        elif feature_type == "continuous":
            levels = []
            for level in feature_json["cuts"]:
                levels.append(np.array(level, np.float64))
            bins.append(levels)

            feat_min = feature_json.get("min", np.nan)
            feat_max = feature_json.get("max", np.nan)
            feature_bounds_list.append((feat_min, feat_max))

            hist_w = feature_json.get("histogram_weights")
            if hist_w is not None:
                histogram_weights_list.append(np.array(hist_w, np.float64))
            else:
                histogram_weights_list.append(None)

    # Parse terms
    term_features: List[tuple] = []
    term_scores: List[np.ndarray] = []
    standard_deviations: List[Optional[np.ndarray]] = []
    bagged_scores: List[Optional[np.ndarray]] = []
    bin_weights: List[Optional[np.ndarray]] = []

    for term_json in data["terms"]:
        tf = tuple(names_to_idx[name] for name in term_json["term_features"])
        term_features.append(tf)

        scores = np.array(term_json["scores"], np.float64)
        term_scores.append(scores)

        stddev = term_json.get("standard_deviations")
        if stddev is not None:
            standard_deviations.append(np.array(stddev, np.float64))
        else:
            standard_deviations.append(None)

        bs = term_json.get("bagged_scores")
        if bs is not None:
            bagged_scores.append(np.array(bs, np.float64))
        else:
            bagged_scores.append(None)

        bw = term_json.get("bin_weights")
        if bw is not None:
            bin_weights.append(np.array(bw, np.float64))
        else:
            bin_weights.append(None)

    # Set model attributes
    term_names = generate_term_names(feature_names, term_features)
    feature_bounds = np.array(feature_bounds_list, np.float64)
    unique_val_counts = np.array(unique_val_counts_list, np.int64)

    ebm.n_features_in_ = len(bins)
    ebm.term_names_ = term_names
    ebm.bins_ = bins
    ebm.feature_names_in_ = feature_names
    ebm.feature_types_in_ = feature_types
    ebm.feature_bounds_ = feature_bounds
    ebm.unique_val_counts_ = unique_val_counts
    ebm.histogram_weights_ = histogram_weights_list
    ebm.term_features_ = term_features
    ebm.bin_weights_ = bin_weights
    ebm.bagged_scores_ = bagged_scores
    ebm.term_scores_ = term_scores
    ebm.standard_deviations_ = standard_deviations
    ebm.intercept_ = intercept
    ebm.link_ = link
    ebm.link_param_ = link_param

    if bagged_intercept is not None:
        ebm.bagged_intercept_ = bagged_intercept
    if bag_weights is not None:
        ebm.bag_weights_ = bag_weights
    if best_iteration is not None:
        ebm.best_iteration_ = best_iteration

    if task == "classification" and classes is not None:
        ebm.classes_ = classes
    elif task == "regression":
        if min_target is not None:
            ebm.min_target_ = min_target
        if max_target is not None:
            ebm.max_target_ = max_target

    ebm.has_fitted_ = True

    logger.info(
        "Model loaded: %d features, %d terms", len(feature_names), len(term_features)
    )


def from_json_file(ebm: Any, json_path: Union[str, Path]) -> None:
    """Load a JSON file and populate an EBM model from it.

    Convenience wrapper around ``from_json()`` that reads from a file.

    Args:
        ebm: An empty EBM model instance to populate.
        json_path: Path to the JSON file.

    Example:
        >>> from interpret.glassbox import ExplainableBoostingClassifier
        >>> ebm = ExplainableBoostingClassifier()
        >>> from_json_file(ebm, "model.json")
    """
    json_path = Path(json_path)
    logger.info("Reading model from %s", json_path)

    with open(json_path, "r") as f:
        jsonable = json.load(f)

    from_json(ebm, jsonable)
