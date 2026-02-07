"""Helper utilities for EBM model export operations."""

import logging
from typing import List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_TASK_DICT = {
    "monoclassification": "classification",
    "logit": "classification",
    "vlogit": "classification",
    "mlogit": "classification",
    "identity": "regression",
    "log": "regression",
}


def identify_task(link: str) -> str:
    """Map a link function name to a task type.

    Args:
        link: Link function identifier (e.g., "logit", "identity").

    Returns:
        Task type string: "classification" or "regression".

    Raises:
        ValueError: If the link function is not recognized.
    """
    task = _TASK_DICT.get(link)
    if task is None:
        raise ValueError(f"Unsupported link function: {link}")
    return task


def inv_link(scores: np.ndarray, link: str, link_param: float = np.nan) -> np.ndarray:
    """Apply the inverse link function to convert raw scores to predictions.

    Args:
        scores: Raw model scores as a numpy array.
        link: Link function name (e.g., "logit", "identity", "log").
        link_param: Optional numeric parameter for the link function.

    Returns:
        Predictions transformed by the inverse link function.

    Raises:
        ValueError: If the link function is not supported.
    """
    if link == "identity":
        return scores
    elif link == "log":
        return np.exp(scores)
    elif link == "logit":
        # Sigmoid transformation for binary classification
        exp_scores = np.exp(scores)
        return exp_scores / (1.0 + exp_scores)
    elif link == "mlogit":
        # Softmax for multiclass
        exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        return exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    elif link == "vlogit":
        exp_scores = np.exp(scores)
        return exp_scores / (1.0 + exp_scores)
    elif link == "monoclassification":
        return scores
    else:
        raise ValueError(f"Unsupported link function for inverse: {link}")


def generate_term_names(
    feature_names: List[str], term_features: List[Tuple[int, ...]]
) -> List[str]:
    """Create human-readable term names from feature indices.

    For single-feature terms, returns the feature name. For interaction terms,
    joins feature names with " & ".

    Args:
        feature_names: List of feature name strings.
        term_features: List of tuples, each containing feature indices for a term.

    Returns:
        List of formatted term name strings.

    Example:
        >>> generate_term_names(["age", "income", "credit"], [(0,), (1, 2)])
        ["age", "income & credit"]
    """
    return [
        " & ".join(feature_names[i] for i in term_idx)
        for term_idx in term_features
    ]
