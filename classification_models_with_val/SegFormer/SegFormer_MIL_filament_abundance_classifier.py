"""
SegFormer-backbone MIL classifier: filament abundance (Matig / Veel / Zeer veel),
majority labels.

Best epoch is chosen on the validation sheet (macro F1, experiment level);
metrics are reported on train, validation and test.

Split:   outputs/data_exploration/train_val_test_splits/filamentabundance_train_val_test_split_majority.xlsx
Output:  outputs/model_results/<run_name>/SegFormer/filament_abundance/

Run from the project root (4 cores):
    taskset -c 0-3 python classification_models_with_val/SegFormer/SegFormer_MIL_filament_abundance_classifier.py
"""

from segformer_common import SPLIT_DIR, ClassificationTask, Config, run_task

TASK = ClassificationTask(
    "filament_abundance",
    SPLIT_DIR / "filamentabundance_train_val_test_split_majority.xlsx",
    display_names=["Moderate", "Many", "Very many"],   # label_id order: Matig, Veel, Zeer veel
)
CONFIG = Config(mil_arch="mean", epochs=200, lr=1e-4)

if __name__ == "__main__":
    run_task(TASK, CONFIG)
