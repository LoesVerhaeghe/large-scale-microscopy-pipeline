"""
Random-forest regressor: SVI (mL/g) from floc + filament QIA metrics,
features mean-aggregated per experiment.

Hyper-parameters are chosen on the validation sheet (MAE); metrics are
reported on train, validation and test.

Split:   outputs/data_exploration/train_val_test_splits/SVI_train_val_test_split.xlsx
Output:  outputs/model_results/<run_name>/QIA/SVI/

Run from the project root:
    python classification_models_with_val/QIA/QIA_SVI_regressor.py
"""

from qia_common import (PARAM_GRID, RESULTS_ROOT, SPLIT_DIR, aggregate_per_experiment, load_split,
                        run_regression, write_run_info, write_summary, GROUP_COL)

TASK = "SVI"
SPLIT_WORKBOOK = SPLIT_DIR / "SVI_train_val_test_split.xlsx"
TARGET = "SVI"

FEATURES = [
    "n_flocs",
    "total_floc_area_um2",
    "mean_floc_area_um2",
    "median_floc_area_um2",
    "mean_floc_eq_diameter_um",
    "fraction_microflocs",
    "eccentricity",
    "aspect_ratio",
    "form_factor",
    "roundness",
    "compactness",
    "fraction_area_dispersed",
    "n_filaments",
    "total_filament_length_um",
    "mean_filament_length_um",
    "max_filament_length_um",
    "filament_area_fraction",
    "filament_length_density",
    "filament_to_floc_ratio",
    "n_junctions",
    "branching_density",
]


if __name__ == "__main__":
    output_dir = RESULTS_ROOT / TASK
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_split(SPLIT_WORKBOOK, FEATURES)
    X, y, ids = {}, {}, {}
    for split, df in data.items():
        agg = aggregate_per_experiment(df, FEATURES, [TARGET])
        X[split], y[split], ids[split] = agg[FEATURES], agg[TARGET].astype(float), agg[GROUP_COL]

    results = {"per_experiment": run_regression(
        X, y, ids, [TARGET], "SVI (mL/g)", output_dir, param_grid=PARAM_GRID,
        title="QIA feature importance -- SVI")}

    write_run_info(output_dir, task=TASK, split_workbook=str(SPLIT_WORKBOOK), features=FEATURES,
                   targets=[TARGET], param_grid=PARAM_GRID, selection_metric="validation MAE (mL/g)")
    write_summary(results, output_dir)
