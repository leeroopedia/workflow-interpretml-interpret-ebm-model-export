"""Quick Start Example: Export an EBM to JSON and Excel.

This example trains a simple EBM on synthetic data, then exports
it to both JSON and Excel formats, demonstrating the core workflow.

Usage:
    python examples/quick_start.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.datasets import make_classification

from src.export import to_json, to_json_file, to_excel

# 1. Train a sample EBM
print("Step 1: Training an EBM on synthetic data...")

X, y = make_classification(
    n_samples=500,
    n_features=5,
    n_informative=4,
    random_state=42,
)
feature_names = ["income", "age", "credit_score", "debt_ratio", "employment_years"]

ebm = ExplainableBoostingClassifier(
    feature_names=feature_names,
    max_bins=64,
    max_rounds=200,
    random_state=42,
)
ebm.fit(X, y)
print(f"  Trained with {len(feature_names)} features, {len(ebm.term_features_)} terms")

# 2. Export to JSON (minimal detail)
print("\nStep 2: Exporting to JSON (minimal detail)...")
model_dict = to_json(ebm, detail="minimal")
print(f"  Version: {model_dict['version']}")
print(f"  Features: {len(model_dict['ebm']['features'])}")
print(f"  Terms: {len(model_dict['ebm']['terms'])}")

# 3. Export to JSON file (full detail)
print("\nStep 3: Writing JSON file (full detail)...")
output_dir = Path("exports")
output_dir.mkdir(exist_ok=True)
json_path = to_json_file(ebm, output_dir / "model.json", detail="all")
print(f"  Written to: {json_path}")

# 4. Export to Excel
print("\nStep 4: Exporting to Excel...")
try:
    excel_path = to_excel(
        ebm,
        output_dir / "model.xlsx",
        model_description="Sample EBM trained on synthetic classification data",
    )
    print(f"  Written to: {excel_path}")
except ImportError as e:
    print(f"  Skipped (missing dependencies): {e}")

# 5. Inspect the JSON structure
print("\nStep 5: Inspecting exported JSON structure...")
with open(json_path) as f:
    data = json.load(f)

ebm_data = data["ebm"]
print(f"  Task: {ebm_data['outputs'][0]['task']}")
print(f"  Link: {ebm_data['outputs'][0]['link']}")
print(f"  Classes: {ebm_data['outputs'][0].get('classes', 'N/A')}")
print(f"  Intercept: {ebm_data['intercept']}")
print(f"  Implementation: {ebm_data.get('implementation', 'N/A')}")

print("\nDone! Check the exports/ directory for output files.")
