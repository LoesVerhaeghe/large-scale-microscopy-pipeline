"""
SegFormer-backbone MIL regressor: floc-size composition (Klein / Middelgroot /
Groot / Gedispergeerd, %). The head ends in softmax * 100, so predictions are
non-negative and sum to 100 %. Trained with MSE on the percentages.

Best epoch is chosen on the validation sheet (Total MAE, percentage points);
metrics are reported on train, validation and test.

Split:   outputs/data_exploration/train_val_test_splits/flocsizes_train_val_test_split.xlsx
Output:  outputs/model_results/<run_name>/SegFormer/flocsize/

Run from the project root (4 cores):
    taskset -c 0-3 python classification_models_with_val/SegFormer/SegFormer_MIL_flocsize_regressor.py
"""

from segformer_common import SPLIT_DIR, Config, RegressionTask, run_task

TASK = RegressionTask(
    "flocsize",
    SPLIT_DIR / "flocsizes_train_val_test_split.xlsx",
    target_cols=[
        "Klein (KLEI_VGR_3) [%]",
        "Middelgroot (MIDG_VGR_3) [%]",
        "Groot (GROO_VGR_3) [%]",
        "Gedispergeerd (GEDI_VGR_3) [%]",
    ],
    target_names=["Klein", "Middelgroot", "Groot", "Gedispergeerd"],
    unit="%",
    composition=True,
)
CONFIG = Config(mil_arch="mean", epochs=200, lr=1e-4)

if __name__ == "__main__":
    run_task(TASK, CONFIG)
