"""One five-view ViT MIL architecture for classification, proportions and scalar regression.

Adapted from the merged MIL ViT pipeline by Nusret (co-author), originally in
data/analysis/mergedModels/.
Source: MIL/mil_model_svi.py. Only change: Recipe.regression_selection defaults
to 'mae' (was 'rmse') to match the QIA/SegFormer model selection.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import timm
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

MODEL_NAME = 'vit_small_patch16_384.augreg_in21k_ft_in1k'
IMAGE_SIZE = 512
FEATURE_DIM = 384
VIEWS_PER_IMAGE = 5


@dataclass(frozen=True)
class Recipe:
    epochs: int = 150
    patience: int = 25
    backbone_lr: float = 5e-6
    head_lr: float = 1e-4
    weight_decay: float = .05
    minimum_lr_factor: float = .05
    gradient_clip: float = 1.
    freeze_epochs: int = 2
    unfreeze_warmup_epochs: float = 1.
    accumulation_steps: int = 8
    view_batch_size: int = 4
    seed: int = 0
    regression_loss: str = 'mse'
    regression_selection: str = 'mae'


DESIGN = {
    'version': 1, 'backbone': MODEL_NAME, 'patch_size': 16, 'feature': 'pooled_CLS',
    'feature_dimension': FEATURE_DIM, 'image_size': IMAGE_SIZE,
    'normalization': 'ImageNet_mean_std', 'aspect': 'bicubic_contain_mean_color_padding',
    'views': 'global_plus_complete_nonoverlapping_2x2_grid', 'views_per_image': VIEWS_PER_IMAGE,
    'images_per_bag': 'all', 'attention_hidden': 192,
    'image_fusion': 'global + tanh(local_scale) * fused(global, tile_attention)',
    'experiment_pooling': 'mean + tanh(attention_scale) * (attention_pool - mean)',
    'head': 'LayerNorm -> Linear256 -> GELU -> Dropout0.2 -> LinearK',
    'dropout': .2, 'backbone_dropout': 0., 'residual_initialization': 'both_scales_zero',
    'output_initialization': 'weights_normal_std_0.001_bias_zero',
    'augmentation': {'horizontal_flip': .5, 'vertical_flip': .5, 'rot90': [0, 1, 2, 3],
                     'color_jitter': [.1, .1, .04, .01], 'before_view_creation': True,
                     'training_only': True, 'zoom': False},
    'fine_tuning': '2_head_only_epochs_then_last_2_blocks_and_final_norm',
    'precision': 'CUDA_BF16_backbone_if_supported; FP32_fusion_pooling_output_loss',
    'gradient_checkpointing': 'nonreentrant_backbone_view_microbatches',
    'optimizer': 'AdamW_no_decay_for_biases_norms_and_tokens', 'scheduler': 'cosine',
    'sampler': 'uniform_experiments', 'batch_size': 1, 'effective_batch_size': 8,
    'ema': False, 'classification_loss': 'weighted_CE_power0.5_smoothing0.05',
    'proportion_loss': 'recipe_configured_MSE_or_MAE_softmax_fractions',
    'regression_loss': 'recipe_configured_MSE_or_MAE_raw_scalar',
}


def design_hash():
    return hashlib.sha256(json.dumps(DESIGN, sort_keys=True).encode()).hexdigest()


def resolve_backbone_weights(override=None):
    """Resolve existing official ImageNet weights locally; never download."""
    if override is not None:
        path = Path(override).expanduser().absolute()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    from huggingface_hub import try_to_load_from_cache
    config = timm.get_pretrained_cfg(MODEL_NAME)
    for filename in ('model.safetensors', 'pytorch_model.bin'):
        cached = try_to_load_from_cache(config.hf_hub_id, filename)
        if isinstance(cached, str) and Path(cached).is_file():
            return Path(cached).absolute()
    raise FileNotFoundError(f'No locally cached {MODEL_NAME} weights. Supply --backbone-checkpoint with official ImageNet weights.')


def load_backbone(weights):
    return timm.create_model(MODEL_NAME, pretrained=True, num_classes=0, img_size=IMAGE_SIZE,
                             drop_rate=0., pretrained_cfg_overlay={
                                 'file': str(weights), 'hf_hub_id': None, 'url': '', 'custom_load': False})


class GatedAttention(nn.Module):
    def __init__(self, dimension=FEATURE_DIM):
        super().__init__()
        self.tanh = nn.Linear(dimension, 192)
        self.sigmoid = nn.Linear(dimension, 192)
        self.score = nn.Linear(192, 1)

    def forward(self, features):
        return self.score(torch.tanh(self.tanh(features)) * torch.sigmoid(self.sigmoid(features))).squeeze(-1)


class MILModel(nn.Module):
    def __init__(self, outputs, backbone, view_batch_size=4):
        super().__init__()
        if backbone.num_features != FEATURE_DIM or len(backbone.blocks) < 2:
            raise ValueError('The shared model requires a 384-dimensional ViT with at least two blocks')
        if view_batch_size < 1:
            raise ValueError('View microbatch must be positive')
        self.backbone = backbone
        if hasattr(backbone, 'set_grad_checkpointing'):
            backbone.set_grad_checkpointing(False)
        self.view_batch_size = view_batch_size
        self.tile_attention = GatedAttention()
        self.fusion = nn.Sequential(nn.LayerNorm(2 * FEATURE_DIM), nn.Linear(2 * FEATURE_DIM, FEATURE_DIM),
                                    nn.GELU(), nn.Dropout(.2), nn.LayerNorm(FEATURE_DIM))
        self.local_scale = nn.Parameter(torch.zeros(()))
        self.image_attention = GatedAttention()
        self.attention_scale = nn.Parameter(torch.zeros(()))
        self.head = nn.Sequential(nn.LayerNorm(FEATURE_DIM), nn.Linear(FEATURE_DIM, 256),
                                 nn.GELU(), nn.Dropout(.2), nn.Linear(256, outputs))
        nn.init.normal_(self.head[-1].weight, std=.001)
        nn.init.zeros_(self.head[-1].bias)
        self.backbone_frozen = True
        self.configure_finetuning(True)

    def configure_finetuning(self, frozen):
        self.backbone_frozen = bool(frozen)
        self.backbone.requires_grad_(False)
        if not frozen:
            for block in self.backbone.blocks[-2:]:
                block.requires_grad_(True)
            self.backbone.norm.requires_grad_(True)
            if hasattr(self.backbone, 'fc_norm'):
                self.backbone.fc_norm.requires_grad_(True)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        if mode and not self.backbone_frozen:
            for block in self.backbone.blocks[-2:]:
                block.train()
            self.backbone.norm.train()
            if hasattr(self.backbone, 'fc_norm'):
                self.backbone.fc_norm.train()
        return self

    def _encode_chunk(self, views):
        enabled = views.device.type == 'cuda' and torch.cuda.is_bf16_supported()
        with torch.autocast(device_type=views.device.type, dtype=torch.bfloat16, enabled=enabled):
            return self.backbone(views).float()

    def encode(self, views):
        features = []
        for chunk in views.split(self.view_batch_size):
            if self.training and torch.is_grad_enabled() and not self.backbone_frozen:
                features.append(checkpoint(self._encode_chunk, chunk, use_reentrant=False))
            else:
                features.append(self._encode_chunk(chunk))
        return torch.cat(features)

    def forward(self, views, bag_index, bags, return_attention=False):
        if views.ndim != 5 or views.shape[1] != VIEWS_PER_IMAGE:
            raise ValueError('Every image must supply one global and four tile views')
        if len(bag_index) != len(views) or bags < 1:
            raise ValueError('Invalid image-to-experiment mapping')
        if bag_index.dtype != torch.long or (bag_index < 0).any() or (bag_index >= bags).any():
            raise ValueError('Invalid bag indices')
        features = self.encode(views.flatten(0, 1)).reshape(len(views), VIEWS_PER_IMAGE, FEATURE_DIM)
        # Only the backbone uses autocast; all shared aggregation is FP32.
        with torch.autocast(device_type=views.device.type, enabled=False):
            features = features.float()
            global_features, tiles = features[:, 0], features[:, 1:]
            tile_weights = self.tile_attention(tiles).softmax(1)
            local_features = (tiles * tile_weights.unsqueeze(-1)).sum(1)
            image_features = global_features + self.local_scale.tanh() * self.fusion(
                torch.cat((global_features, local_features), dim=-1))
            pooled, image_weights = [], []
            for bag in range(bags):
                selected = image_features[bag_index == bag]
                if not len(selected):
                    raise ValueError('Empty experiment bag')
                weights = self.image_attention(selected).softmax(0)
                mean = selected.mean(0)
                attention = (selected * weights.unsqueeze(-1)).sum(0)
                pooled.append(mean + self.attention_scale.tanh() * (attention - mean))
                image_weights.append(weights)
            logits = self.head(torch.stack(pooled))
        return (logits, tile_weights, image_weights) if return_attention else logits
