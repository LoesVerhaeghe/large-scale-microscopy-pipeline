"""
Random-forest classifier: filament effect on floc structure (EFVS_FIG_2:
Brugvorming / Insnoering / Open vlokstructuur / Overheersing / Weinig of geen)
from floc QIA metrics.

Hyper-parameters are chosen on the validation sheet (macro F1, experiment level);
metrics are reported on train, validation and test.

Class names now follow label_id of the split workbook (the original script
listed them in a different order than label_id, so its report/plots were
mislabelled).

Split:   outputs/data_exploration/train_val_test_splits/filamenteffect_train_val_test_split.xlsx
Output:  outputs/model_results/<run_name>/QIA/filament_effect/

Run from the project root:
    python classification_models_with_val/QIA/QIA_filament_effect_classifier.py
"""

from qia_common import SPLIT_DIR, run_classification_task

TASK = "filament_effect"
SPLIT_WORKBOOK = SPLIT_DIR / "filamenteffect_train_val_test_split.xlsx"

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
