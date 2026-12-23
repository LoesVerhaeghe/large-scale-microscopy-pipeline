"""
SegFormer-backbone MIL classifier: floc structure (STRU_VMF_2: Diffuus / Compact).

Best epoch is chosen on the validation sheet (macro F1, experiment level);
metrics are reported on train, validation and test.

Split:   outputs/data_exploration/train_val_test_splits/flocstructure_train_val_test_split.xlsx
Output:  outputs/model_results/<run_name>/SegFormer/flocstructure/

Run from the project root (4 cores):
    taskset -c 0-3 python classification_models_with_val/SegFormer/SegFormer_MIL_flocstructure_classifier.py
"""

from segformer_common import SPLIT_DIR, ClassificationTask, Config, run_task

TASK = ClassificationTask("flocstructure", SPLIT_DIR / "flocstructure_train_val_test_split.xlsx")
CONFIG = Config(mil_arch="mean", epochs=200, lr=1e-4)

if __name__ == "__main__":
    run_task(TASK, CONFIG)
