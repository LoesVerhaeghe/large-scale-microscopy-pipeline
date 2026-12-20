"""Read frozen DINO embeddings from the existing feature cache, matched by image path.

The embeddings were extracted by the merged DINO pipeline (Nusret, co-author;
data/analysis/mergedModels/DINO/train_dino.py, frozen_features) and live in
data/analysis/mergedModels/DINO/feature_cache/. They are read in place, never
copied or re-extracted here.

A cache file is `dino_<head>_<key>.pt` = {"signature": ..., "features": [rows, 4866] float32}
with a `.json` copy of the signature. signature["rows"] lists [path, size, mtime_ns]
per feature row. The original cache key also depends on the order of the
workbook rows, so a re-split workbook would not find it again; this module
instead looks every image up by its path and checks:
  * the cache was made for the requested head and feature dimension;
  * every image of the workbook is present;
  * the file size is unchanged (a changed size is an error);
  * the modification time is unchanged (a changed mtime is reported, and only
    accepted with allow_changed_mtime=True).
"""
import json
from pathlib import Path

import torch

from dino_model import FEATURE_DIM, parse_head

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "analysis" / "mergedModels" / "DINO" / "feature_cache"


def find_complete_caches(frame, head, cache_dir=DEFAULT_CACHE_DIR):
    """Cache files (paths) for `head` that contain every image of `frame`."""
    head = parse_head(head)
    wanted = {str(Path(p).resolve()) for p in frame.resolved_image_path}
    found = []
    for meta in sorted(Path(cache_dir).glob(f"dino_{head}_*.json")):
        rows = {row[0] for row in json.loads(meta.read_text())["rows"]}
        if wanted <= rows:
            found.append(meta.with_suffix(".pt"))
    return found


def load_cached_features(frame, head, cache_file, allow_changed_mtime=False):
    """
    Features for every row of `frame` (in frame row order), plus provenance.
    `frame` must have a 0..N-1 index (as returned by load_workbook), because the
    experiment bags index the feature tensor with the frame index.
    """
    head = parse_head(head)
    cache_file = Path(cache_file)
    if not cache_file.is_file():
        raise FileNotFoundError(cache_file)
    if list(frame.index) != list(range(len(frame))):
        raise ValueError("Frame must have a RangeIndex 0..N-1")
    saved = torch.load(cache_file, map_location="cpu", weights_only=True, mmap=True)
    signature, features = saved["signature"], saved["features"]
    if signature.get("head") != head:
        raise ValueError(f"{cache_file.name} holds head {signature.get('head')!r}, not {head!r}")
    if signature.get("feature_dimension") != FEATURE_DIM or features.shape != (len(signature["rows"]), FEATURE_DIM):
        raise ValueError(f"{cache_file.name}: unexpected feature shape {tuple(features.shape)}")
    if features.dtype != torch.float32:
        raise ValueError(f"{cache_file.name}: features must be float32")

    index = {row[0]: (i, row[1], row[2]) for i, row in enumerate(signature["rows"])}
    rows, missing, size_changed, mtime_changed = [], [], [], []
    for path in frame.resolved_image_path:
        path = str(Path(path).resolve())
        if path not in index:
            missing.append(path)
            continue
        i, size, mtime = index[path]
        stat = Path(path).stat()
        if stat.st_size != size:
            size_changed.append(path)
        elif stat.st_mtime_ns != mtime:
            mtime_changed.append(path)
        rows.append(i)
    if missing:
        raise ValueError(f"{len(missing)} images are not in {cache_file.name}, e.g. {missing[:3]}")
    if size_changed:
        raise ValueError(f"{len(size_changed)} images changed size since caching, e.g. {size_changed[:3]}")
    if mtime_changed and not allow_changed_mtime:
        raise ValueError(f"{len(mtime_changed)} images have a newer modification time than in "
                         f"{cache_file.name} (same size), e.g. {mtime_changed[:3]}; "
                         f"pass --allow-changed-mtime to accept the cached embeddings")

    selected = features[torch.as_tensor(rows)].clone()
    if not torch.isfinite(selected).all():
        raise ValueError(f"{cache_file.name}: nonfinite features")
    provenance = {
        "cache_file": str(cache_file.resolve()), "head": head,
        "checkpoint": signature.get("checkpoint"), "checkpoint_sha256": signature.get("checkpoint_sha256"),
        "preprocessing": signature.get("preprocessing"),
        "extraction_versions": {k: signature.get(k) for k in ("torch_version", "torchvision_version", "pillow_version")},
        "cache_rows": len(signature["rows"]), "rows_used": len(rows),
        "images_with_changed_mtime_accepted": sorted(mtime_changed),
    }
    if mtime_changed:
        print(f"Warning: accepted cached embeddings for {len(mtime_changed)} images whose modification time "
              f"changed after caching (same size)", flush=True)
    return selected, provenance
