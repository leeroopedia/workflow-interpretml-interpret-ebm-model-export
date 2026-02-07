#!/usr/bin/env python3
"""Inspect the structure and contents of an exported EBM JSON file.

Prints a human-readable summary of the model without needing InterpretML
installed. Useful for quick validation of exported models.

Usage:
    python scripts/inspect_json.py model_export.json
    python scripts/inspect_json.py model_export.json --verbose
    python scripts/inspect_json.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def inspect_model(model_dict: dict, verbose: bool = False) -> None:
    """Print a summary of the model structure.

    Args:
        model_dict: Parsed JSON dictionary.
        verbose: Whether to print detailed term information.
    """
    print(f"EBM JSON Version: {model_dict.get('version', 'unknown')}")
    print()

    ebm = model_dict["ebm"]

    # Output info
    for output in ebm.get("outputs", []):
        print(f"Task: {output.get('task', 'unknown')}")
        print(f"Link: {output.get('link', 'unknown')}")
        if "classes" in output:
            print(f"Classes: {output['classes']}")
    print()

    # Intercept
    intercept = ebm.get("intercept", [])
    print(f"Intercept: {intercept}")
    print()

    # Features
    features = ebm.get("features", [])
    print(f"Features ({len(features)}):")
    for feat in features:
        feat_type = feat.get("type", "unknown")
        extra = ""
        if feat_type == "continuous":
            n_cuts = len(feat.get("cuts", [[]])[0])
            feat_min = feat.get("min", "N/A")
            feat_max = feat.get("max", "N/A")
            extra = f" | {n_cuts} cuts | range=[{feat_min}, {feat_max}]"
        elif feat_type in ("nominal", "ordinal"):
            n_cats = len(feat.get("categories", [[]])[0])
            extra = f" | {n_cats} categories"
        print(f"  {feat['name']} ({feat_type}){extra}")
    print()

    # Terms
    terms = ebm.get("terms", [])
    print(f"Terms ({len(terms)}):")
    for i, term in enumerate(terms):
        features_str = " & ".join(term.get("term_features", []))
        scores = term.get("scores", [])
        if isinstance(scores, list) and len(scores) > 0:
            if isinstance(scores[0], list):
                shape = f"{len(scores)}x{len(scores[0])}"
            else:
                shape = str(len(scores))
        else:
            shape = "empty"

        has_stddev = "standard_deviations" in term
        has_bagged = "bagged_scores" in term
        has_weights = "bin_weights" in term

        extras = []
        if has_stddev:
            extras.append("stddev")
        if has_bagged:
            extras.append("bagged")
        if has_weights:
            extras.append("weights")
        extra_str = f" [{', '.join(extras)}]" if extras else ""

        print(f"  [{i}] {features_str} (shape={shape}){extra_str}")

        if verbose and not isinstance(scores[0], list):
            min_score = min(
                s for s in scores if not isinstance(s, str)
            ) if scores else 0
            max_score = max(
                s for s in scores if not isinstance(s, str)
            ) if scores else 0
            print(f"       Score range: [{min_score:.4f}, {max_score:.4f}]")
    print()

    # Detail level indicators
    has_impl = "implementation" in ebm
    has_bag_weights = "bag_weights" in ebm
    has_bagged_intercept = "bagged_intercept" in ebm

    if has_impl:
        detail = "all"
    elif has_bag_weights:
        detail = "mergeable+"
    elif any("standard_deviations" in t for t in terms):
        detail = "interpretable+"
    else:
        detail = "minimal"

    print(f"Estimated detail level: {detail}")
    if has_impl:
        print(f"Implementation: {ebm.get('implementation', 'unknown')}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "json_path",
        type=str,
        help="Path to the JSON model file.",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print detailed term information including score ranges.",
    )

    args = parser.parse_args()

    json_path = Path(args.json_path)
    if not json_path.exists():
        logger.error("File not found: %s", json_path)
        sys.exit(1)

    with open(json_path) as f:
        model_dict = json.load(f)

    inspect_model(model_dict, verbose=args.verbose)


if __name__ == "__main__":
    main()
