"""Target-schema contracts, experiment validation and path resolution.

Adapted from the merged MIL ViT pipeline by Nusret (co-author), originally in
data/analysis/mergedModels/.
Source: common/data_svi.py (categorical labels, target_* proportions and
scalar SVI regression); unchanged apart from this header.
"""
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class TargetSpec:
    kind: str
    names: tuple
    columns: tuple

    @property
    def num_outputs(self):
        return len(self.names)

    @property
    def selection_metric(self):
        if self.kind == "classification":
            return "macro_f1"
        elif self.kind == "proportions":
            return "rmse_pp"
        elif self.kind == "regression":
            return "rmse"
        raise ValueError(f"Unknown target kind: {self.kind}")

    def metadata(self):
        return asdict(self)

    def target(self, row):
        if self.kind == "classification":
            return self.names.index(str(row["label"]).strip())
        if self.kind == "proportions":
            return row[list(self.columns)].to_numpy(dtype=np.float32, copy=True)
        if self.kind == "regression":
            return np.float32(row[self.columns[0]])
        raise ValueError(f"Unknown target kind: {self.kind}")


def infer_targets(train):
    numeric = tuple(name for name in train.columns if str(name).startswith("target_"))
    categorical = "label" in train.columns
    regression = "SVI" in train.columns
    if sum([bool(numeric), categorical, regression]) != 1:
        raise ValueError(
            "Use either a categorical 'label', proportion 'target_*' "
            "columns, or continuous 'SVI' column"
        )
    if numeric:
        if len(numeric) < 2:
            raise ValueError("This model requires a multi-component proportion vector")
        return TargetSpec("proportions", tuple(name.removeprefix("target_") for name in numeric), numeric)
    if regression:
        return TargetSpec("regression",("SVI",),("SVI",))
    if train.label.isna().any() or train.label.astype(str).str.strip().eq("").any():
        raise ValueError("Missing categorical labels")
    labels = train.label.astype(str).str.strip()
    if "label_id" in train:
        ids = pd.to_numeric(train.label_id, errors="raise").to_numpy(float)
        if not np.isfinite(ids).all() or not np.equal(ids, np.floor(ids)).all():
            raise ValueError("label_id must contain finite integer category IDs")
        pairs = pd.DataFrame({"label": labels, "id": ids.astype(int)}).drop_duplicates()
        if pairs.label.duplicated().any() or pairs.id.duplicated().any():
            raise ValueError("label and label_id must have a one-to-one mapping")
        pairs = pairs.sort_values("id")
        if pairs.id.tolist() != list(range(len(pairs))):
            raise ValueError("Training label IDs must be contiguous starting at zero")
        names = tuple(pairs.label)
    else:
        names = tuple(sorted(labels.unique()))
    if len(names) < 2:
        raise ValueError("Training must contain at least two categories")
    return TargetSpec("classification", names, ("label",))


def resolve_image(row, workbook):
    attempted = []
    for column in ("resolved_image_path", "image_path"):
        value = row.get(column)
        if pd.isna(value) or not str(value).strip():
            continue
        path = Path(str(value).strip()).expanduser()
        candidates = [path] if path.is_absolute() else [workbook.parent / path, PROJECT_ROOT / path]
        for candidate in candidates:
            attempted.append(str(candidate))
            if candidate.is_file():
                return str(candidate.resolve())
    raise FileNotFoundError(f"Image missing; tried {attempted}")


def validate_frame(frame, spec, name, workbook, check_paths=True):
    if frame.empty or "experiment_id" not in frame or frame.experiment_id.isna().any():
        raise ValueError(f"{name}: empty data or missing experiment IDs")
    frame = frame.copy()
    frame["experiment_id"] = frame.experiment_id.astype(str).str.strip()
    if frame.experiment_id.eq("").any():
        raise ValueError(f"{name}: empty experiment ID")
    if not {"image_path", "resolved_image_path"}.intersection(frame.columns):
        raise ValueError(f"{name}: no image path column")
    if spec.kind == "classification":
        if "label" not in frame or frame.label.isna().any() or any(str(c).startswith("target_") for c in frame.columns):
            raise ValueError(f"{name}: inconsistent categorical target schema")
        frame["label"] = frame.label.astype(str).str.strip()
        unknown = set(frame.label) - set(spec.names)
        if unknown:
            raise ValueError(f"{name}: categories absent from training: {sorted(unknown)}")
        if not frame.groupby("experiment_id").label.nunique().eq(1).all():
            raise ValueError(f"{name}: conflicting labels within an experiment")
        if "label_id" in frame:
            expected = frame.label.map({label: i for i, label in enumerate(spec.names)})
            if not pd.to_numeric(frame.label_id, errors="raise").eq(expected).all():
                raise ValueError(f"{name}: label_id differs from training mapping")
    elif spec.kind == "proportions":
        columns = tuple(c for c in frame.columns if str(c).startswith("target_"))
        if columns != spec.columns or "label" in frame:
            raise ValueError(f"{name}: target columns/order differ from training")
        values = frame[list(spec.columns)].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError(f"{name}: targets must be finite fractions in [0, 1]")
        if not np.allclose(values.sum(1), 1, rtol=0, atol=1e-6):
            raise ValueError(f"{name}: target fractions must sum to one")
        if not frame.groupby("experiment_id")[list(spec.columns)].nunique().eq(1).all().all():
            raise ValueError(f"{name}: conflicting experiment proportions")
    elif spec.kind == "regression":
        columns = spec.columns
        if tuple(columns) != ("SVI",) or "label" in frame:
            raise ValueError(f"{name}: inconsistent regression target schema")
        values = frame[list(columns)].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{name}: SVI targets must be finite")
        if frame.groupby("experiment_id")[list(columns)].nunique().gt(1).any().any():
            raise ValueError(f"{name}: conflicting SVI values within an experiment")
    if check_paths:
        frame["resolved_image_path"] = [resolve_image(row, workbook) for _, row in frame.iterrows()]
    else:
        column = "resolved_image_path" if "resolved_image_path" in frame else "image_path"
        if frame[column].isna().any():
            raise ValueError(f"{name}: missing image paths")
        frame["resolved_image_path"] = frame[column].astype(str)
    if frame.resolved_image_path.duplicated().any():
        raise ValueError(f"{name}: duplicate image paths")
    return frame.sort_values(["experiment_id", "resolved_image_path"]).reset_index(drop=True)


def group_tokens(frame, column):
    if column in ("experiment_id", "resolved_image_path"):
        return set(frame[column].dropna().astype(str))
    return {token.strip() for value in frame[column].dropna().astype(str)
            for token in value.split(";") if token.strip()}


def validate_isolation(frames):
    for (left_name, left), (right_name, right) in combinations(frames.items(), 2):
        for column in ("experiment_id", "sample_barcode", "group_id", "order_nr", "resolved_image_path"):
            if column in left and column in right:
                overlap = group_tokens(left, column) & group_tokens(right, column)
                if overlap:
                    raise ValueError(f"{left_name}/{right_name} overlap in {column}: {sorted(overlap)[:5]}")


def load_workbook(path, check_paths=True):
    path = Path(path).expanduser().resolve()
    with pd.ExcelFile(path) as workbook:
        sheets = workbook.sheet_names
        if "train" not in sheets or not {"validation", "test"}.intersection(sheets):
            raise ValueError("Workbook needs train and validation or test sheets")
        names = [name for name in ("train", "validation", "test") if name in sheets]
        frames = {name: pd.read_excel(workbook, name, dtype={"experiment_id": str}) for name in names}
    spec = infer_targets(frames["train"])
    frames = {name: validate_frame(frame, spec, name, path, check_paths) for name, frame in frames.items()}
    validate_isolation(frames)
    selection = "validation" if "validation" in frames else "test"
    if "validation" in frames and "test" in frames:
        policy = "validation selection; test untouched until final selected-model evaluation"
    elif "validation" in frames:
        policy = "validation selection; no untouched test set"
    else:
        policy = "test sheet used for selection; no untouched test set"
    merged = pd.concat([frame.assign(split=name) for name, frame in frames.items()], ignore_index=True)
    return spec, merged, selection, policy
