"""Experiment bags of cached DINO embeddings (with train-only map augmentation).

Adapted from the merged DINO pipeline by Nusret (co-author), originally in
data/analysis/mergedModels/DINO/.
Source: dino_data_svi.py. Image loading for feature extraction (Images,
image_transform) was removed; workbook loading is shared with ../ViT_MIL
(mil_workbook.py, the same code as common/data_svi.py).
"""
from pathlib import Path

import torch
from torch.utils.data import Dataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ViT_MIL"))
from mil_workbook import TargetSpec, load_workbook, validate_isolation  # noqa: F401  (re-exported)

from dino_model import FEATURE_DIM, MAP_SIDE, SEMANTIC_DIM


def augment_map(features):
    values = features.clone()
    for row in values:
        spatial = row[SEMANTIC_DIM:].reshape(MAP_SIDE, MAP_SIDE)
        spatial = torch.rot90(spatial, int(torch.randint(4, ()).item()), (0, 1))
        if torch.rand(()).item() < 0.5:
            spatial = spatial.flip(0)
        if torch.rand(()).item() < 0.5:
            spatial = spatial.flip(1)
        row[SEMANTIC_DIM:] = spatial.flatten()
    return values


class Bags(Dataset):
    def __init__(self, frame, features, spec, training=False):
        self.groups = list(frame.groupby("experiment_id", sort=True))
        self.features, self.spec, self.training = features, spec, training

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        key, rows = self.groups[index]
        features = self.features[rows.index.to_numpy(copy=True)].float()
        if self.training:
            features = augment_map(features)
        target = torch.as_tensor(self.spec.target(rows.iloc[0]))
        return features, target, str(key), len(rows)


def collate_bags(batch):
    features, targets, ids, counts = zip(*batch)
    values = torch.zeros(len(batch), max(counts), FEATURE_DIM)
    mask = torch.zeros(values.shape[:2], dtype=torch.bool)
    for i, bag in enumerate(features):
        values[i, :len(bag)] = bag
        mask[i, :len(bag)] = True
    return values, mask, torch.stack(targets), ids, counts
