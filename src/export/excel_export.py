"""Excel export for fitted EBM models.

Generates a richly formatted Excel workbook with multiple worksheets:
- Overview: Model summary, table of contents
- Variables: Feature summary table with contribution ranges
- Shape Plots: Per-feature shape function charts
- Variables Data: Hidden data sheet for chart coordinates
- Evaluation: Interactive worksheet for manual prediction exploration

This module wraps InterpretML's ``_excel.py`` functionality, providing
a streamlined interface for EBM-to-Excel export.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

from ..utils.validation import validate_fitted_ebm

logger = logging.getLogger(__name__)


def to_excel(
    ebm: Any,
    output_path: Union[str, Path],
    model_description: str = "",
    variables_description: Optional[Dict[str, str]] = None,
    default_evaluation: Optional[Dict[str, Any]] = None,
) -> Path:
    """Export a fitted EBM model to an Excel workbook.

    Creates a formatted ``.xlsx`` file with interactive charts, shape function
    plots, and an evaluation worksheet that allows manual prediction exploration.

    This function requires InterpretML's Excel export module (``interpret.glassbox._ebm._excel``),
    which in turn requires ``xlsxwriter``, ``pandas``, ``matplotlib``, ``seaborn``,
    and ``dotsi``.

    Args:
        ebm: A fitted ExplainableBoostingClassifier or ExplainableBoostingRegressor.
        output_path: Path for the output ``.xlsx`` file.
        model_description: Optional text description displayed on the Overview sheet.
        variables_description: Optional dictionary mapping feature names to
            human-readable descriptions.
        default_evaluation: Optional dictionary mapping feature names to default
            values for the Evaluation sheet.

    Returns:
        Path to the written Excel file.

    Raises:
        ValueError: If the model is not fitted.
        ImportError: If InterpretML's Excel module or its dependencies
            are not installed.

    Example:
        >>> from interpret.glassbox import ExplainableBoostingClassifier
        >>> ebm = ExplainableBoostingClassifier()
        >>> ebm.fit(X_train, y_train)
        >>> from src.export import to_excel
        >>> to_excel(
        ...     ebm,
        ...     "model_report.xlsx",
        ...     model_description="Credit risk model v2",
        ...     variables_description={"age": "Applicant age in years"},
        ... )
    """
    validate_fitted_ebm(ebm)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Exporting EBM model to Excel: %s", output_path)

    try:
        from interpret.glassbox._ebm._excel import ExportableEBMModel
    except ImportError:
        raise ImportError(
            "Excel export requires InterpretML with Excel support. "
            "Install with: pip install interpret xlsxwriter matplotlib seaborn dotsi"
        )

    workbook = ExportableEBMModel(ebm, str(output_path))

    if model_description:
        workbook.register_model_description(model_description)

    if default_evaluation:
        workbook.register_default_evaluation(default_evaluation)

    workbook.register_variables(variables_description)
    workbook.generate()
    workbook.save()

    logger.info("Excel export complete: %s", output_path)
    return output_path
