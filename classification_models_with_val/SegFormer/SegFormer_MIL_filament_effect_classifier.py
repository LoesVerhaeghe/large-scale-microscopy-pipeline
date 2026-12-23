"""
SegFormer-backbone MIL classifier: filament effect on floc structure
(EFVS_FIG_2: Brugvorming / Insnoering / Open vlokstructuur / Overheersing /
Weinig of geen).

Best epoch is chosen on the validation sheet (macro F1, experiment level);
metrics are reported on train, validation and test.

Class names now follow label_id of the split workbook (the original script
listed them in a different order than label_id, so its report/plots were
mislabelled).

Split:   outputs/data_exploration/train_val_test_splits/filamenteffect_train_val_test_split.xlsx
Output:  outputs/model_results/<run_name>/SegFormer/filament_effect/

Run from the project root (4 cores):
    taskset -c 0-3 python classification_models_with_val/SegFormer/SegFormer_MIL_filament_effect_classifier.py
"""

from segformer_common import SPLIT_DIR, ClassificationTask, Config, run_task

TASK = ClassificationTask("filament_effect", SPLIT_DIR / "filamenteffect_train_val_test_split.xlsx")
CONFIG = Config(mil_arch="mean", epochs=200, lr=1e-4)

if __name__ == "__main__":
    run_task(TASK, CONFIG)
