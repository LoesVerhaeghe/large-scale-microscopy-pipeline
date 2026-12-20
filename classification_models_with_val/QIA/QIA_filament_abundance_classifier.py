"""
Random-forest classifier: filament abundance (SSCO_FIG_2, majority labels:
Matig / Veel / Zeer veel) from filament QIA metrics.

Hyper-parameters are chosen on the validation sheet (macro F1); metrics are
reported on train, validation and test.

Split:   outputs/data_exploration/train_val_test_splits/filamentabundance_train_val_test_split_majority.xlsx
Output:  outputs/model_results/<run_name>/QIA/filament_abundance/

Run from the project root:
    python classification_models_with_val/QIA/QIA_filament_abundance_classifier.py
"""

from qia_common import SPLIT_DIR, run_classification_task

TASK = "filament_abundance"
SPLIT_WORKBOOK = SPLIT_DIR / "filamentabundance_train_val_test_split_majority.xlsx"

FEATURES = [
    "n_filaments",
    "total_filament_length_um",
    "total_filament_area_um2",
    "mean_filament_length_um",
    "median_filament_length_um",
    "max_filament_length_um",
    "filament_area_fraction",
    "filament_length_density",
    "filament_to_floc_ratio",
    "n_junctions",
    "branching_density",
]

# QIA features are mean-aggregated per experiment; one sample per experiment
VARIANTS = ["per_experiment"]

DISPLAY_NAMES = ["Moderate", "Many", "Very many"]   # label_id order: Matig, Veel, Zeer veel


if __name__ == "__main__":
    run_classification_task(TASK, SPLIT_WORKBOOK, FEATURES, VARIANTS, DISPLAY_NAMES)
