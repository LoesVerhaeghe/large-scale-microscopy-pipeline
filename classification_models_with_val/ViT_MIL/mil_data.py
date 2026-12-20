"""All-image experiment bags with five coherent, aspect-preserving RGB views.

Adapted from the merged MIL ViT pipeline by Nusret (co-author), originally in
data/analysis/mergedModels/.
Source: MIL/mil_data_svi.py; only the imports changed.
"""
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF
from mil_model import IMAGE_SIZE

MEAN = (.485, .456, .406)
STD = (.229, .224, .225)


def tile_boxes(width, height):
    if min(width, height) < 2:
        raise ValueError('Images must have at least two pixels along each axis')
    xs = [i * width // 2 for i in range(3)]
    ys = [i * height // 2 for i in range(3)]
    return [(xs[x], ys[y], xs[x + 1], ys[y + 1]) for y in range(2) for x in range(2)]


def padded_view(image, size=IMAGE_SIZE):
    contained = ImageOps.contain(image, (size, size), Image.Resampling.BICUBIC)
    canvas = Image.new('RGB', (size, size), tuple(int(x * 255) for x in MEAN))
    canvas.paste(contained, ((size - contained.width) // 2, (size - contained.height) // 2))
    return canvas


def augment_image(image, rng):
    if rng.random() < .5:
        image = ImageOps.mirror(image)
    if rng.random() < .5:
        image = ImageOps.flip(image)
    turns = int(rng.integers(4))
    if turns:
        image = image.transpose([Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
                                 Image.Transpose.ROTATE_270][turns - 1])
    # Match the filament ColorJitter factors, shared coherently by all five views.
    factors = [rng.uniform(.9, 1.1), rng.uniform(.9, 1.1), rng.uniform(.96, 1.04), rng.uniform(-.01, .01)]
    operations = [TF.adjust_brightness, TF.adjust_contrast, TF.adjust_saturation, TF.adjust_hue]
    for index in rng.permutation(4):
        image = operations[index](image, factors[index])
    return image


class ExperimentBags(Dataset):
    def __init__(self, frame, spec, training=False, seed=0, image_size=IMAGE_SIZE):
        self.groups = list(frame.groupby('experiment_id', sort=True))
        self.spec, self.training, self.seed = spec, training, seed
        self.image_size, self.epoch = image_size, 0
        self.tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.groups)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):
        eid, rows = self.groups[index]
        paths, views = [], []
        for image_index, (_, row) in enumerate(rows.iterrows()):
            path = str(row.resolved_image_path)
            try:
                with Image.open(path) as opened:
                    image = opened.convert('RGB')
            except (OSError, ValueError) as error:
                raise ValueError(f'Cannot read microscopy image: {path}') from error
            if self.training:
                rng = np.random.default_rng(self.seed + 1000003 * self.epoch + 1009 * index + image_index)
                image = augment_image(image, rng)
            crops = [image] + [image.crop(box) for box in tile_boxes(*image.size)]
            views.append(torch.stack([self.tensor(padded_view(crop, self.image_size)) for crop in crops]))
            paths.append(path)
        return torch.stack(views), torch.as_tensor(self.spec.target(rows.iloc[0])), str(eid), paths


def collate_bags(batch):
    views, targets, ids, paths = zip(*batch)
    counts = [len(v) for v in views]
    bag_index = torch.cat([torch.full((count,), index, dtype=torch.long) for index, count in enumerate(counts)])
    return torch.cat(views), bag_index, torch.stack(targets), ids, paths
