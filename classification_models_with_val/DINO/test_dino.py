"""Focused CPU tests for the DINO bag models on cached embeddings (fake caches, tiny images).

Run:  taskset -c 0-3 python classification_models_with_val/DINO/test_dino.py
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dino_features import find_complete_caches, load_cached_features
from dino_model import FEATURE_DIM, DINOGroupModel
import train_dino as trainer


def make_images(root, n):
    paths = []
    for i in range(n):
        path = Path(root) / f"img{i:03}.png"
        Image.new("RGB", (8, 6), (10 + i, 40, 90)).save(path)
        paths.append(str(path.resolve()))
    return paths


def make_cache(root, paths, head, seed=0, name=None):
    """Fake feature cache in the exact format of the merged DINO pipeline."""
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(len(paths), FEATURE_DIM, generator=generator)
    rows = [[p, Path(p).stat().st_size, Path(p).stat().st_mtime_ns] for p in paths]
    signature = {"head": head, "feature_dimension": FEATURE_DIM, "rows": rows, "checkpoint": "fixture",
                 "checkpoint_sha256": "0" * 64, "preprocessing": "fixture"}
    file = Path(root) / (name or f"dino_{head}_{seed:064d}.pt")
    torch.save({"signature": signature, "features": features}, file)
    file.with_suffix(".json").write_text(json.dumps(signature))
    return file, features


class FeatureCacheTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.paths = make_images(self.root, 6)
        self.cache, self.features = make_cache(self.root, self.paths, 1)

    def tearDown(self):
        self.tmp.cleanup()

    def frame(self, paths):
        return pd.DataFrame({"resolved_image_path": paths})

    def test_lookup_by_path_in_any_order(self):
        order = [4, 0, 5, 2]
        features, info = load_cached_features(self.frame([self.paths[i] for i in order]), 1, self.cache)
        self.assertTrue(torch.equal(features, self.features[order]))
        self.assertEqual(info["rows_used"], 4)

    def test_missing_image_wrong_head_and_changed_size_fail(self):
        (self.root / "other").mkdir()
        extra = make_images(self.root / "other", 1)                # an image that is not in the cache
        with self.assertRaisesRegex(ValueError, "not in"):
            load_cached_features(self.frame(self.paths + extra), 1, self.cache)
        with self.assertRaisesRegex(ValueError, "head"):
            load_cached_features(self.frame(self.paths), "mean", self.cache)
        Image.new("RGB", (16, 16)).save(self.paths[2])   # different content and size
        with self.assertRaisesRegex(ValueError, "changed size"):
            load_cached_features(self.frame(self.paths), 1, self.cache)

    def test_changed_mtime_needs_explicit_acceptance(self):
        stat = Path(self.paths[1]).stat()
        os.utime(self.paths[1], ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
        with self.assertRaisesRegex(ValueError, "modification time"):
            load_cached_features(self.frame(self.paths), 1, self.cache)
        features, info = load_cached_features(self.frame(self.paths), 1, self.cache, allow_changed_mtime=True)
        self.assertTrue(torch.equal(features, self.features))
        self.assertEqual(info["images_with_changed_mtime_accepted"], [self.paths[1]])

    def test_find_complete_caches(self):
        make_cache(self.root, self.paths[:3], 1, seed=1)          # incomplete, same head
        make_cache(self.root, self.paths, "mean", seed=2)         # complete, other head
        self.assertEqual(find_complete_caches(self.frame(self.paths), 1, self.root), [self.cache])
        self.assertEqual(len(find_complete_caches(self.frame(self.paths[:3]), 1, self.root)), 2)

    def test_frame_index_must_match_feature_rows(self):
        frame = self.frame(self.paths)
        frame.index = frame.index + 1
        with self.assertRaisesRegex(ValueError, "RangeIndex"):
            load_cached_features(frame, 1, self.cache)


class BagModelTests(unittest.TestCase):
    def test_padding_and_image_order_do_not_change_predictions(self):
        torch.manual_seed(0)
        model = DINOGroupModel(3).eval()
        with torch.no_grad():
            model.spatial_residual_scale.fill_(.5)
            bag = torch.randn(1, 4, FEATURE_DIM)
            mask = torch.ones(1, 4, dtype=torch.bool)
            padded = torch.cat((bag, torch.randn(1, 3, FEATURE_DIM)), 1)
            padded_mask = torch.cat((mask, torch.zeros(1, 3, dtype=torch.bool)), 1)
            out = model(bag, mask)
            torch.testing.assert_close(out, model(padded, padded_mask))
            torch.testing.assert_close(out, model(bag[:, [2, 0, 3, 1]], mask))

    def test_scalar_regression_output(self):
        self.assertEqual(DINOGroupModel(1)(torch.randn(2, 3, FEATURE_DIM), torch.ones(2, 3, dtype=torch.bool)).shape, (2, 1))

    def test_pinned_tasks(self):
        for task, spec in trainer.TASKS.items():
            self.assertTrue((trainer.SPLIT_DIR / spec["workbook"]).is_file(), task)
            self.assertTrue(spec["cache"].startswith(f"dino_{spec['head']}_"), task)
            self.assertTrue((trainer.DEFAULT_CACHE_DIR / spec["cache"]).is_file(), task)


class EndToEndTests(unittest.TestCase):
    """Whole entry point on a tiny train/validation/test workbook and a fake cache."""

    def run_case(self, kind):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n_exp, per_exp = 18, 2
            paths = make_images(root, n_exp * per_exp)
            rows = []
            for i, path in enumerate(paths):
                e = i // per_exp
                row = {"experiment_id": f"e{e:02}", "resolved_image_path": path}
                if kind == "classification":
                    row["label"] = ["a", "b", "c"][e % 3]
                elif kind == "proportions":
                    row.update(target_a=.2 + .01 * (e % 5), target_b=.3, target_c=.5 - .01 * (e % 5))
                else:
                    row["SVI"] = 80. + 5 * e
                rows.append(row)
            rows = pd.DataFrame(rows)
            workbook = root / "data.xlsx"
            sheets = {"train": rows[rows.experiment_id < "e12"], "validation": rows[rows.experiment_id.between("e12", "e14")],
                      "test": rows[rows.experiment_id > "e14"]}
            with pd.ExcelWriter(workbook) as writer:
                for name, sheet in sheets.items():
                    sheet.to_excel(writer, sheet_name=name, index=False)
            # cache built in a *different* row order than the workbook
            cache, _ = make_cache(root, list(reversed(paths)), 3)
            output = root / "run"
            calls = []
            original = trainer.run_epoch
            def tracked(model, loader, *args, **kwargs):
                first = loader.dataset.groups[0][0]
                calls.append(first)
                return original(model, loader, *args, **kwargs)
            trainer.run_epoch = tracked
            original_recipe = trainer.Recipe
            try:
                trainer.Recipe = lambda: original_recipe(epochs=3, patience=2)
                trainer.main(["--dataset", str(workbook), "--head", "3", "--cache-file", str(cache),
                              "--out", str(output), "--device", "cpu"])
            finally:
                trainer.run_epoch = original
                trainer.Recipe = original_recipe

            first_test = sheets["test"].experiment_id.min()
            self.assertEqual(calls.count(first_test), 1)           # test evaluated exactly once
            self.assertEqual(calls[-1], first_test)                # ... and only at the very end
            table = pd.read_csv(output / "summary_metrics.csv")
            self.assertEqual(table.split.tolist(), ["train", "validation", "test"])
            self.assertEqual(table.n.tolist(), [12, 3, 3])
            self.assertEqual(table.variant.unique().tolist(), ["dino_head3"])
            metric = {"classification": "macro_f1", "proportions": "mae_pp", "regression": "mae"}[kind]
            summary = json.loads((output / "run_summary.json").read_text())
            self.assertEqual(summary["selection_metric"], metric)
            self.assertIn(f"val_{metric}", pd.read_csv(output / "history.csv"))
            self.assertEqual(len(pd.read_csv(output / "predictions.csv")), n_exp)
            plot = "confusion_matrix" if kind == "classification" else "parity"
            for split in ("train", "validation", "test"):
                self.assertTrue((output / f"{plot}_{split}.png").exists())
            config = json.loads((output / "config.json").read_text())
            self.assertEqual(config["cache"]["cache_file"], str(cache.resolve()))
            self.assertTrue((output / "best.pt").exists())

    def test_classification(self):
        self.run_case("classification")

    def test_proportions(self):
        self.run_case("proportions")

    def test_svi_regression(self):
        self.run_case("regression")

    def test_requires_validation_sheet(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = make_images(root, 8)
            rows = pd.DataFrame({"experiment_id": [f"e{i}" for i in range(8)], "label": ["a", "b"] * 4,
                                 "resolved_image_path": paths})
            workbook = root / "data.xlsx"
            with pd.ExcelWriter(workbook) as writer:
                rows[:4].to_excel(writer, sheet_name="train", index=False)
                rows[4:].to_excel(writer, sheet_name="test", index=False)
            cache, _ = make_cache(root, paths, 1)
            with self.assertRaisesRegex(ValueError, "validation"):
                trainer.main(["--dataset", str(workbook), "--head", "1", "--cache-file", str(cache),
                              "--out", str(root / "run"), "--device", "cpu"])
            self.assertFalse((root / "run").exists())


if __name__ == "__main__":
    unittest.main()
