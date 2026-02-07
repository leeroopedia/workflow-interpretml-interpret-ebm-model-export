#!/usr/bin/env python3
"""Export a fitted EBM model to JSON and/or Excel format.

This is the main entry point for the EBM Model Export workflow.
It trains a sample EBM model (or loads one from a pickle file)
and exports it to the specified format(s).

Usage:
    python scripts/export_model.py --format json --output model.json
    python scripts/export_model.py --format excel --output model.xlsx
    python scripts/export_model.py --format both --output-dir exports/
    python scripts/export_model.py --model model.pkl --format json --output model.json
    python scripts/export_model.py --help
"""

import argparse
import logging
import pickle
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.export.json_export import to_json_file
from src.export.excel_export import to_excel
from src.utils.validation import validate_fitted_ebm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_or_train_model(model_path: str = None):
    """Load a model from pickle or train a sample EBM on synthetic data.

    Args:
        model_path: Optional path to a pickled EBM model.

    Returns:
        A fitted EBM model.
    """
    if model_path:
        logger.info("Loading model from %s", model_path)
        with open(model_path, "rb") as f:
            ebm = pickle.load(f)
        validate_fitted_ebm(ebm)
        return ebm

    logger.info("No model provided - training a sample EBM on synthetic data...")

    try:
        from interpret.glassbox import ExplainableBoostingClassifier
    except ImportError:
        logger.error(
            "InterpretML is required to train a sample model. "
            "Install with: pip install interpret"
        )
        sys.exit(1)

    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=500,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        random_state=42,
    )

    feature_names = [
        "income", "age", "credit_score",
        "debt_ratio", "employment_years", "num_accounts",
    ]

    ebm = ExplainableBoostingClassifier(
        feature_names=feature_names,
        max_bins=64,
        max_rounds=300,
        random_state=42,
    )
    ebm.fit(X, y)

    logger.info("Sample model trained with %d features.", len(feature_names))
    return ebm


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to a pickled EBM model. If not provided, a sample model is trained.",
    )
    parser.add_argument(
        "--format",
        choices=["json", "excel", "both"],
        default="json",
        help="Export format: json, excel, or both (default: json).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path. Required for json or excel format.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="exports",
        help="Output directory when using --format both (default: exports/).",
    )
    parser.add_argument(
        "--detail",
        choices=["minimal", "interpretable", "mergeable", "all"],
        default="all",
        help="JSON detail level (default: all).",
    )
    parser.add_argument(
        "--description",
        type=str,
        default="",
        help="Model description for Excel overview sheet.",
    )

    args = parser.parse_args()

    ebm = load_or_train_model(args.model)

    if args.format == "json":
        output = args.output or "model_export.json"
        path = to_json_file(ebm, output, detail=args.detail)
        logger.info("JSON export saved to: %s", path)

    elif args.format == "excel":
        output = args.output or "model_export.xlsx"
        path = to_excel(ebm, output, model_description=args.description)
        logger.info("Excel export saved to: %s", path)

    elif args.format == "both":
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        json_path = to_json_file(
            ebm, output_dir / "model_export.json", detail=args.detail
        )
        logger.info("JSON export saved to: %s", json_path)

        excel_path = to_excel(
            ebm, output_dir / "model_export.xlsx",
            model_description=args.description,
        )
        logger.info("Excel export saved to: %s", excel_path)

    logger.info("Export completed successfully!")


if __name__ == "__main__":
    main()
