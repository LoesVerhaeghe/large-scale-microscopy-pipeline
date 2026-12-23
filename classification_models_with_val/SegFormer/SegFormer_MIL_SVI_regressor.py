"""
SegFormer-backbone MIL regressor: SVI (mL/g). Trained with MSE on raw SVI.

Best epoch is chosen on the validation sheet (MAE, same criterion as the QIA
SVI regressor; the original script selected on R2);
metrics are reported on train, validation and test.

Split:   outputs/data_exploration/train_val_test_splits/SVI_train_val_test_split.xlsx
Output:  outputs/model_results/<run_name>/SegFormer/SVI/

Run from the project root (4 cores):
    taskset -c 0-3 python classification_models_with_val/SegFormer/SegFormer_MIL_SVI_regressor.py
"""

from segformer_common import SPLIT_DIR, Config, RegressionTask, run_task

TASK = RegressionTask(
    "SVI",
    SPLIT_DIR / "SVI_train_val_test_split.xlsx",
    target_cols=["SVI"],
    target_names=["SVI"],
    unit="mL/g",
)
CONFIG = Config(mil_arch="mean", epochs=200, lr=1e-4)

if __name__ == "__main__":
    run_task(TASK, CONFIG)
