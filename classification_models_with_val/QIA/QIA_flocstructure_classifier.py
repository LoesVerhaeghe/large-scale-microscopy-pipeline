"""
Random-forest classifier: floc structure (STRU_VMF_2: Diffuus / Compact)
from floc QIA metrics.

Hyper-parameters are chosen on the validation sheet (macro F1); metrics are
reported on train, validation and test.

Split:   outputs/data_exploration/train_val_test_splits/flocstructure_train_val_test_split.xlsx
Output:  outputs/model_results/<run_name>/QIA/flocstructure/

Run from the project root:
    python classification_models_with_val/QIA/QIA_flocstructure_classifier.py
"""

from qia_common import SPLIT_DIR, run_classification_task

TASK = "flocstructure"
SPLIT_WORKBOOK = SPLIT_DIR / "flocstructure_train_val_test_split.xlsx"

FEATURES = [
    "n_flocs",
    "total_floc_area_um2",
    "mean_floc_area_um2",
    "median_floc_area_um2",
    "mean_floc_eq_diameter_um",
    "median_floc_eq_diameter_um",
    "mean_floc_crofton_perimeter_um",
    "median_floc_crofton_perimeter_um",
    "mean_major_axis_um",
    "mean_minor_axis_um",
    "fraction_microflocs",
    "eccentricity",
    "aspect_ratio",
    "form_factor",
    "roundness",
    "compactness",
    "dispersed_area_px",
    "fraction_area_dispersed",
]

# QIA features are mean-aggregated per experiment; one sample per experiment
VARIANTS = ["per_experiment"]


if __name__ == "__main__":
    run_classification_task(TASK, SPLIT_WORKBOOK, FEATURES, VARIANTS)
