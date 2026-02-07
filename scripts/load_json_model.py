#!/usr/bin/env python3
"""Load an EBM model from a JSON export and verify it works.

Demonstrates the round-trip capability: export to JSON, then load back
into a functional EBM model that can make predictions.

Usage:
    python scripts/load_json_model.py model_export.json
    python scripts/load_json_model.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.export.json_import import from_json_file

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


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
        "--summary",
        action="store_true",
        default=True,
        help="Print a model summary after loading (default: True).",
    )

    args = parser.parse_args()

    try:
        from interpret.glassbox import ExplainableBoostingClassifier
    except ImportError:
        logger.error(
            "InterpretML is required. Install with: pip install interpret"
        )
        sys.exit(1)

    # Read the JSON to determine model type
    with open(args.json_path) as f:
        model_dict = json.load(f)

    task = model_dict["ebm"]["outputs"][0]["task"]

    if task == "classification":
        from interpret.glassbox import ExplainableBoostingClassifier
        ebm = ExplainableBoostingClassifier()
    else:
        from interpret.glassbox import ExplainableBoostingRegressor
        ebm = ExplainableBoostingRegressor()

    from_json_file(ebm, args.json_path)

    if args.summary:
        logger.info("Model loaded successfully!")
        logger.info("  Task: %s", task)
        logger.info("  Link function: %s", ebm.link_)
        logger.info("  Features: %d", ebm.n_features_in_)
        logger.info("  Terms: %d", len(ebm.term_features_))
        logger.info("  Feature names: %s", ebm.feature_names_in_)

        # Show intercept
        logger.info("  Intercept: %s", ebm.intercept_)

        if task == "classification":
            logger.info("  Classes: %s", ebm.classes_)

    logger.info("Model is ready for predictions.")


if __name__ == "__main__":
    main()
