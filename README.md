# EBM Model Export

> Export fitted Explainable Boosting Machines (EBMs) to JSON and Excel formats for sharing, auditing, deployment, and domain expert review.

## Overview

### What is this?

This workflow takes a trained Explainable Boosting Machine (EBM) from [InterpretML](https://github.com/interpretml/interpret) and exports it into portable, human-readable formats. JSON export produces a structured representation of the complete model for programmatic use, while Excel export creates an interactive workbook where domain experts can explore model behavior without writing any code.

### Why use this?

Trained ML models often live in Python objects that are opaque to non-technical stakeholders. Regulatory auditors, domain experts, and production systems need model artifacts they can inspect, version-control, or consume independently. This workflow bridges the gap between a fitted model in memory and shareable, self-contained artifacts that work outside of Python.

### When to use this?

Use this workflow when you need to:

- **Share a model** with stakeholders who don't use Python
- **Audit or review** model behavior with domain experts using Excel
- **Deploy a model** to a system that consumes JSON configurations
- **Version control** a model alongside training code
- **Archive** a model for regulatory compliance
- **Reconstruct** a model in another environment from JSON

**Example use cases:**
- Exporting a credit risk EBM for review by risk analysts in Excel
- Serializing a healthcare prediction model to JSON for deployment in a Java service
- Archiving a trained model as a versioned JSON artifact in git
- Sharing model shape functions with a regulatory team via a self-contained spreadsheet

---

## Quick Start

### Prerequisites

- Python 3.10+
- A fitted EBM model from [InterpretML](https://github.com/interpretml/interpret)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-interpretml-interpret-ebm-model-export.git
cd workflow-interpretml-interpret-ebm-model-export
pip install -r requirements.txt
```

### Basic Usage

```bash
# Export a sample model to JSON (trains a demo model automatically)
python scripts/export_model.py --format json --output model_export.json

# Export to Excel
python scripts/export_model.py --format excel --output model_export.xlsx

# Export to both formats
python scripts/export_model.py --format both --output-dir exports/

# Export your own model from a pickle file
python scripts/export_model.py --model my_model.pkl --format json --output my_model.json

# Inspect an exported JSON file (no InterpretML needed)
python scripts/inspect_json.py model_export.json

# Load a JSON export back into a functional EBM
python scripts/load_json_model.py model_export.json
```

---

## Project Structure

```
workflow-interpretml-interpret-ebm-model-export/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── export_config.yaml      # Default export settings
├── src/
│   ├── __init__.py
│   ├── export/                  # Core export modules
│   │   ├── __init__.py
│   │   ├── json_export.py      # JSON serialization (to_json, to_json_file)
│   │   ├── json_import.py      # JSON deserialization (from_json, from_json_file)
│   │   └── excel_export.py     # Excel workbook generation (to_excel)
│   └── utils/                   # Shared utilities
│       ├── __init__.py
│       ├── validation.py       # Model fitness validation
│       └── helpers.py          # Link functions, term name generation
├── scripts/                     # Entry points
│   ├── export_model.py         # Main export script
│   ├── load_json_model.py      # Load and verify a JSON export
│   └── inspect_json.py         # Inspect JSON structure without InterpretML
├── tests/                       # Test suite
│   ├── __init__.py
│   ├── test_json_export.py     # JSON export/import round-trip tests
│   ├── test_validation.py      # Validation tests
│   └── test_helpers.py         # Helper function tests
└── examples/
    └── quick_start.py          # End-to-end example
```

**Why this structure?** This is a model export/serialization workflow, so the code is organized around the two export formats (JSON and Excel) in `src/export/`, with shared validation and helper utilities in `src/utils/`. Entry points in `scripts/` provide CLI access to each operation. This separation keeps the serialization logic independent from the entry points, making it easy to use programmatically or via the command line.

---

## Configuration

The default configuration is in `config/export_config.yaml`.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `json.detail` | JSON detail level (`minimal`, `interpretable`, `mergeable`, `all`) | `all` |
| `json.indent` | JSON indentation for readability | `2` |
| `excel.enable_evaluation` | Include the interactive Evaluation worksheet | `true` |
| `excel.display_probability` | Show probability output in Evaluation (classification) | `true` |
| `excel.display_distribution` | Overlay data distribution on shape plots | `true` |

### JSON Detail Levels

| Level | Contents | Use Case |
|-------|----------|----------|
| `minimal` | Shape functions, feature definitions, intercept | Lightweight deployment |
| `interpretable` | + standard deviations, bin weights, histograms | Visualization reconstruction |
| `mergeable` | + bagged per-bag scores | Federated learning (`merge_ebms`) |
| `all` | + implementation parameters, training config | Full model reconstruction |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Train or load an EBM model

```python
from interpret.glassbox import ExplainableBoostingClassifier

ebm = ExplainableBoostingClassifier(max_rounds=500)
ebm.fit(X_train, y_train)
```

#### 2. Export to JSON

```python
from src.export import to_json, to_json_file

# Get a dictionary (for API serving, further processing, etc.)
model_dict = to_json(ebm, detail="interpretable")

# Write directly to a file
to_json_file(ebm, "model.json", detail="all")
```

#### 3. Export to Excel

```python
from src.export import to_excel

to_excel(
    ebm,
    "model_report.xlsx",
    model_description="Credit risk model trained on Q4 2024 data",
    variables_description={"income": "Annual income in USD"},
    default_evaluation={"income": 50000, "age": 35},
)
```

The Excel workbook contains:
- **Overview**: Model title, description, table of contents
- **Variables**: Feature summary with min/max contribution ranges
- **Shape Plots**: Per-feature shape function charts
- **Evaluation**: Interactive sheet where you enter values and see predictions

#### 4. Load a model from JSON

```python
from interpret.glassbox import ExplainableBoostingClassifier
from src.export import from_json_file

ebm = ExplainableBoostingClassifier()
from_json_file(ebm, "model.json")

# Model is now functional
predictions = ebm.predict(X_test)
```

### Advanced Options

```bash
# Export with minimal detail (smallest file size)
python scripts/export_model.py --format json --detail minimal --output model_minimal.json

# Add a model description to the Excel overview
python scripts/export_model.py --format excel --description "Production model v3" --output report.xlsx

# Inspect a JSON export without needing InterpretML installed
python scripts/inspect_json.py model.json --verbose
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions (PEP 8). All public functions include type hints and docstrings.

---

## References

- [InterpretML Repository](https://github.com/interpretml/interpret) - Source library for EBM models
- [InterpretML Documentation](https://interpret.ml/docs) - Official documentation
- [EBM Paper](https://arxiv.org/abs/1909.09223) - "InterpretML: A Unified Framework for Machine Learning Interpretability"
- Source implementation: `interpret.glassbox._ebm._json` (JSON export) and `interpret.glassbox._ebm._excel` (Excel export)

---

## License

MIT License - See the [InterpretML License](https://github.com/interpretml/interpret/blob/develop/LICENSE) for the original source.
