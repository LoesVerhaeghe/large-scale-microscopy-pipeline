"""DINO bag network on frozen, pre-computed DINO embeddings, for every target schema.

Adapted from the merged DINO pipeline by Nusret (co-author), originally in
data/analysis/mergedModels/DINO/.
Source: dino_model_svi.py. The frozen-backbone loader and feature extractor
(load_backbone, FrozenDINOEncoder) were removed: embeddings are read from
the existing feature cache (see dino_features.py). Everything else is unchanged.
"""
from dataclasses import asdict, dataclass
import hashlib
import json

import torch
from torch import nn

IMAGE_SIZE = 512
PATCH_SIZE = 8
MAP_SIDE = IMAGE_SIZE // PATCH_SIZE
SEMANTIC_DIM = 770
FEATURE_DIM = SEMANTIC_DIM + MAP_SIDE ** 2


@dataclass(frozen=True)
class Recipe:
    epochs: int = 150
    patience: int = 25
    learning_rate: float = 3e-4
    weight_decay: float = 0.05
    batch_size: int = 32
    gradient_clip: float = 1.0
    minimum_lr_factor: float = 0.05
    seed: int = 0


FIXED_DESIGN = {
    "version": 1, "backbone": "DINO_v1_vit_small_patch8_teacher",
    "backbone_frozen": True, "image_size": IMAGE_SIZE, "normalization": "imagenet",
    "resize": "RGB_square_bicubic", "feature_dimension": FEATURE_DIM,
    "semantic_dimension": SEMANTIC_DIM, "map_side": MAP_SIDE,
    "projection_dimension": 128, "dropout": 0.25,
    "bag_statistics": "masked_mean_population_std", "all_images": True,
    "augmentation": "train_only_map_rot90_hflip_vflip",
    "initialization": "final_weights_normal_0.001_zero_bias; spatial_scale_zero",
    "prediction": "softmax", "feature_precision": "float32", "training_precision": "float32",
    "optimizer": "AdamW", "scheduler": "cosine", "sampler": "uniform_experiments",
    "classification_loss": "train_experiment_weighted_CE_power_0.5_smoothing_0.04",
    "proportion_loss": "MSE_fractions", "recipe": asdict(Recipe()),
}


def design_hash():
    return hashlib.sha256(json.dumps(FIXED_DESIGN, sort_keys=True).encode()).hexdigest()


def parse_head(value):
    if str(value).lower() == "mean":
        return "mean"
    try:
        index = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError("Head must be a zero-based index 0..5 or 'mean'") from error
    if str(index) != str(value) or not 0 <= index < 6:
        raise ValueError("Head must be a zero-based index 0..5 or 'mean'")
    return index


def masked_mean_std(features, mask):
    if mask.dtype != torch.bool or mask.shape != features.shape[:2] or not mask.any(1).all():
        raise ValueError("Every bag needs a boolean mask and at least one real image")
    weights = mask.to(features.dtype)
    count = weights.sum(1, keepdim=True)
    mean = (features * weights.unsqueeze(-1)).sum(1) / count
    variance = ((features - mean.unsqueeze(1)).square() * weights.unsqueeze(-1)).sum(1) / count
    return torch.cat((mean, variance.clamp_min(1e-6).sqrt()), dim=1)


class DINOGroupModel(nn.Module):
    """Only final output width varies. No task, dataset or pooling argument."""
    def __init__(self, num_outputs):
        super().__init__()
        self.semantic_projection = nn.Sequential(
            nn.LayerNorm(SEMANTIC_DIM), nn.Linear(SEMANTIC_DIM, 128),
            nn.GELU(), nn.Dropout(0.25),
        )
        self.map_encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            nn.Linear(1024, 128), nn.GELU(), nn.Dropout(0.25),
        )
        self.spatial_residual_scale = nn.Parameter(torch.tensor(0.0))
        self.image_fusion = nn.LayerNorm(128)
        self.output = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 128), nn.GELU(),
            nn.Dropout(0.25), nn.Linear(128, num_outputs),
        )
        nn.init.normal_(self.output[-1].weight, std=0.001)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, features, mask):
        if features.ndim != 3 or features.shape[-1] != FEATURE_DIM:
            raise ValueError(f"Expected [bags, images, {FEATURE_DIM}] features")
        if mask.dtype != torch.bool or mask.shape != features.shape[:2] or not mask.any(1).all():
            raise ValueError("Every bag needs a boolean mask and at least one real image")
        # Encode real images only. Padding must not allocate spatial CNN work
        # or introduce task-dependent image caps for large experiment bags.
        real = features[mask]
        semantic = self.semantic_projection(real[:, :SEMANTIC_DIM])
        batch, count = features.shape[:2]
        maps = real[:, SEMANTIC_DIM:].reshape(len(real), 1, MAP_SIDE, MAP_SIDE)
        spatial = self.map_encoder(maps * MAP_SIDE ** 2)
        projected = self.image_fusion(semantic + self.spatial_residual_scale.tanh() * spatial)
        images = projected.new_zeros(batch, count, 128)
        images[mask] = projected
        return self.output(masked_mean_std(images, mask))
