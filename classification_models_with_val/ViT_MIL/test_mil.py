"""Focused MIL tests: CPU fixtures, no pretrained model downloads.

Adapted from the merged MIL ViT tests by Nusret (co-author), originally in
data/analysis/mergedModels/MIL/test_mil.py. Cross-validation tests were dropped
(CV is not part of this copy); tests were updated for the MAE default, the
required validation sheet, and the train/validation/test reporting.

Run:  taskset -c 0-3 python classification_models_with_val/ViT_MIL/test_mil.py
"""
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mil_workbook import TargetSpec, infer_targets, load_workbook
from mil_data import ExperimentBags, collate_bags, padded_view, tile_boxes
from mil_model import FEATURE_DIM, MILModel, Recipe
import train_mil as trainer


class TinyViT(nn.Module):
    num_features = FEATURE_DIM
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(3, FEATURE_DIM)
        self.blocks = nn.ModuleList([nn.Linear(FEATURE_DIM, FEATURE_DIM) for _ in range(3)])
        self.norm = nn.LayerNorm(FEATURE_DIM)
        self.seen = 0
    def forward(self, images):
        self.seen += len(images)
        features = self.embed(images.mean((-1, -2)))
        for block in self.blocks:
            features = torch.tanh(block(features))
        return self.norm(features)


class ToyDataset(torch.utils.data.Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def set_epoch(self, epoch): pass
    def __getitem__(self, index):
        features, target = self.rows[index]
        return features, torch.tensor(target), str(index), ['image']


class ToyModel(nn.Module):
    def __init__(self, outputs):
        super().__init__(); self.linear = nn.Linear(3, outputs)
    def configure_finetuning(self, frozen): pass
    def forward(self, views, bag_index, bags): return self.linear(views)


def toy_collate(batch):
    x, y, ids, paths = zip(*batch)
    return torch.stack(x), torch.arange(len(x)), torch.stack(y), ids, paths


class MILTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)

    def test_complete_grid_padding_and_all_images(self):
        coverage = np.zeros((7, 11), dtype=int)
        for x0, y0, x1, y1 in tile_boxes(11, 7): coverage[y0:y1, x0:x1] += 1
        self.assertTrue((coverage == 1).all())
        padded = np.array(padded_view(Image.new('RGB', (11, 7), 'red'), 16))
        self.assertEqual(padded.shape, (16, 16, 3))
        self.assertTrue((padded[0, 0] == np.array([123, 116, 103])).all())
        with tempfile.TemporaryDirectory() as tmp:
            rows = []
            for i in range(11):
                path = Path(tmp) / f'{i}.png';Image.new('RGB', (11, 7), (100 + i, 90, 60)).save(path)
                rows.append({'experiment_id': 'bag', 'label': 'a', 'resolved_image_path': str(path)})
            spec = TargetSpec('classification', ('a', 'b'), ('label',))
            ds = ExperimentBags(pd.DataFrame(rows), spec, image_size=16)
            views, _, _, paths = ds[0]
            self.assertEqual(views.shape, (11, 5, 3, 16, 16));self.assertEqual(len(paths), 11)
            self.assertTrue(torch.equal(views, ds[0][0]))
            aug = ExperimentBags(pd.DataFrame(rows), spec, training=True, image_size=16)
            aug.set_epoch(1);first = aug[0][0]
            self.assertTrue(torch.equal(first, aug[0][0]))
            aug.set_epoch(2);self.assertFalse(torch.equal(first, aug[0][0]))

    def test_zero_residual_mean_microbatches_and_permutation(self):
        model = MILModel(3, TinyViT(), view_batch_size=4).eval()
        views = torch.randn(6, 5, 3, 8, 8);indices = torch.tensor([0, 0, 1, 1, 1, 1])
        with torch.no_grad():
            features = model.encode(views.flatten(0, 1)).reshape(6, 5, -1)[:, 0]
            expected = model.head(torch.stack([features[indices == i].mean(0) for i in range(2)]))
            model.backbone.seen = 0;actual = model(views, indices, 2)
            self.assertEqual(model.backbone.seen, 30)
            torch.testing.assert_close(actual, expected)
            model.local_scale.fill_(.4);model.attention_scale.fill_(.3)
            actual = model(views, indices, 2)
            order = torch.tensor([5, 1, 3, 0, 4, 2])
            torch.testing.assert_close(actual, model(views[order], indices[order], 2))
            tile_order = [0, 3, 1, 4, 2]
            torch.testing.assert_close(actual, model(views[:, tile_order], indices, 2))
            model.view_batch_size = 1
            torch.testing.assert_close(actual, model(views, indices, 2), atol=1e-6, rtol=1e-5)
        with self.assertRaisesRegex(ValueError, 'Empty'):
            model(views, indices, 3)

    def test_unfreeze_only_last_two_blocks_and_finite_gradients(self):
        model = MILModel(4, TinyViT())
        self.assertFalse(any(p.requires_grad for p in model.backbone.parameters()))
        self.assertFalse(model.backbone.training)
        model.configure_finetuning(False)
        self.assertFalse(any(p.requires_grad for p in model.backbone.blocks[0].parameters()))
        self.assertTrue(all(p.requires_grad for p in model.backbone.blocks[-1].parameters()))
        self.assertFalse(model.backbone.embed.training)
        views = torch.randn(3, 5, 3, 8, 8)
        logits = model(views, torch.tensor([0, 0, 0]), 1)
        logits.square().sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertGreater(float(model.local_scale.grad.abs()), 0.)
        self.assertGreater(float(model.attention_scale.grad.abs()), 0.)
        self.assertIsNotNone(model.backbone.blocks[-1].weight.grad)
        self.assertIsNone(model.backbone.blocks[0].weight.grad)
        model.eval();self.assertFalse(model.backbone.blocks[-1].training)
        model.train();self.assertTrue(model.backbone.blocks[-1].training)

    def test_accumulation_matches_full_weighted_and_regression_batches(self):
        for kind, loss in (('classification', 'ce'), ('proportions', 'mse'), ('proportions', 'mae')):
            spec = TargetSpec(kind, ('a', 'b'), ('label',) if kind == 'classification' else ('target_a', 'target_b'))
            rows = [(torch.randn(3), i % 2 if kind == 'classification' else [.2 + .03 * i, .8 - .03 * i]) for i in range(11)]
            data = ToyDataset(rows)
            micro = torch.utils.data.DataLoader(data, batch_size=1, collate_fn=toy_collate)
            full = torch.utils.data.DataLoader(data, batch_size=8, collate_fn=toy_collate)
            first, second = ToyModel(2), ToyModel(2);second.load_state_dict(first.state_dict())
            criterion = (nn.CrossEntropyLoss(weight=torch.tensor([.4, 2.6]), label_smoothing=.05, reduction='none')
                         if kind == 'classification' else trainer.make_loss(spec, None, torch.device('cpu'), loss)[0])
            options = dict(epochs=2, head_lr=.001, freeze_epochs=0, gradient_clip=1000.)
            r_micro = Recipe(**options);r_full = replace(r_micro, accumulation_steps=1)
            optimizers = [torch.optim.SGD([{'params': m.parameters(), 'role': 'head', 'lr': .001}], lr=.001) for m in [first, second]]
            trainer.run_epoch(first, micro, spec, criterion, torch.device('cpu'), optimizers[0], r_micro)
            trainer.run_epoch(second, full, spec, criterion, torch.device('cpu'), optimizers[1], r_full)
            for p, q in zip(first.parameters(), second.parameters()):torch.testing.assert_close(p, q, atol=1e-7, rtol=1e-6)

    def test_mae_loss_and_explicit_selection_options(self):
        spec = TargetSpec('proportions', ('a', 'b'), ('target_a', 'target_b'))
        logits = torch.tensor([[1.1, -.2]], requires_grad=True)
        targets = torch.tensor([[.2, .8]])
        criterion, metadata = trainer.make_loss(spec, None, torch.device('cpu'), 'mae')
        numerator, denominator = trainer.loss_terms(spec, criterion, logits, targets)
        torch.testing.assert_close(numerator / denominator, (logits.softmax(-1) - targets).abs().mean())
        numerator.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(metadata['name'], 'MAE')
        self.assertEqual(metadata['units'], 'fractions')
        self.assertEqual(trainer.selection_metric(spec), 'mae_pp')   # MAE is the default selection
        self.assertEqual(trainer.selection_metric(spec, Recipe(regression_selection='rmse')), 'rmse_pp')
        svi = TargetSpec('regression', ('SVI',), ('SVI',))
        self.assertEqual(trainer.selection_metric(svi), 'mae')
        self.assertEqual(trainer.selection_metric(svi, Recipe(regression_selection='rmse')), 'rmse')
        categorical = TargetSpec('classification', ('a', 'b'), ('label',))
        self.assertEqual(trainer.selection_metric(categorical), 'macro_f1')
        self.assertEqual(trainer.selection_metric(categorical, Recipe(regression_selection='rmse')), 'macro_f1')
        with self.assertRaisesRegex(ValueError, 'proportion workbook'):
            trainer.selection_metric(categorical, Recipe(regression_loss='mae'))
        with self.assertRaisesRegex(ValueError, 'proportion workbook'):
            trainer.make_loss(categorical, None, torch.device('cpu'), 'mae')

    def test_mae_selection_controls_patience_and_restores_best_weights(self):
        spec = TargetSpec('proportions', ('a', 'b'), ('target_a', 'target_b'))
        for selection, expected_epoch, expected_epochs, expected_value in (('rmse', 1, 2, .05), ('mae', 2, 3, .10)):
            model = MILModel(2, TinyViT())
            initial = model.head[-1].bias.detach().clone()
            loaders = {role: object() for role in ('train', 'selection', 'test')}
            trained = 0; outer_calls = []
            def epoch(m, loader, *_args, **_kwargs):
                nonlocal trained
                if loader is loaders['train']:
                    trained += 1
                    with torch.no_grad(): m.head[-1].bias.add_(1)
                    return {'loss': 1.}, pd.DataFrame()
                if loader is loaders['test']:
                    outer_calls.append('test')
                    torch.testing.assert_close(m.head[-1].bias, initial + expected_epoch)
                return {'mae_pp': [.20, .10, .15][trained - 1],
                        'rmse_pp': [.05, .30, .20][trained - 1], 'loss': 1.}, pd.DataFrame()
            recipe = Recipe(epochs=5, patience=1, regression_loss='mae', regression_selection=selection)
            with tempfile.TemporaryDirectory() as tmp, patch.object(trainer, 'run_epoch', side_effect=epoch):
                folder = Path(tmp)
                summary = trainer.fit(model, loaders, spec, None, torch.device('cpu'), folder, {}, recipe)
                checkpoint = torch.load(folder / 'best.pt', weights_only=True)
                self.assertEqual(checkpoint['epoch'], expected_epoch)
                self.assertEqual(checkpoint['selection_metric'], selection + '_pp')
                self.assertEqual(summary['selection_metric'], selection + '_pp')
                self.assertAlmostEqual(summary['selection_value'], expected_value)
                self.assertEqual(summary['epochs_run'], expected_epochs)
                self.assertEqual(outer_calls, ['test'])
                torch.testing.assert_close(model.head[-1].bias, initial + expected_epoch)

    def test_train_only_class_counts_and_optimizer_decay(self):
        spec = TargetSpec('classification', ('a', 'b'), ('label',))
        train = pd.DataFrame([{'experiment_id': 'a1', 'label': 'a'}] * 8 + [{'experiment_id': 'b1', 'label': 'b'}, {'experiment_id': 'b2', 'label': 'b'}])
        _, meta = trainer.make_loss(spec, train, torch.device('cpu'))
        self.assertEqual(meta['training_experiment_counts'], {'a': 1, 'b': 2})
        self.assertAlmostEqual(meta['class_weights']['a'] / meta['class_weights']['b'], np.sqrt(2))
        model = MILModel(2, TinyViT());groups = trainer.optimizer_groups(model, Recipe())
        for name, param in model.named_parameters():
            containing = [g for g in groups if any(p is param for p in g['params'])]
            if name.startswith(('backbone.embed.', 'backbone.blocks.0.')):self.assertEqual(containing, [])
            elif param.ndim <= 1:self.assertEqual(containing[0]['weight_decay'], 0.)
        self.assertEqual(model.head[-1].bias.abs().sum().item(), 0.)

    def test_restore_once_no_cv_checkpoint_and_fixed_checkpoint(self):
        for disk in (False, True):
            model = MILModel(2, TinyViT());loaders = {k: object() for k in ('train', 'selection', 'test')}
            spec = TargetSpec('classification', ('a', 'b'), ('label',));calls = [];selections = 0
            initial = model.head[-1].bias.detach().clone()
            def epoch(m, loader, *_args, **_kwargs):
                nonlocal selections
                if loader is loaders['train']:
                    with torch.no_grad():m.head[-1].bias.add_(1)
                    return {'loss': 1.}, pd.DataFrame()
                if loader is loaders['selection']:
                    selections += 1;score = .9 if selections == 1 else .5
                else:
                    calls.append('outer');torch.testing.assert_close(m.head[-1].bias, initial + 1);score = .8
                return {'macro_f1': score, 'loss': 1.}, pd.DataFrame(
                    {'experiment_id': ['a'], 'num_images': [1], 'label': ['a'], 'predicted': ['a'], 'p_a': [1.], 'p_b': [0.]})
            with tempfile.TemporaryDirectory() as tmp, patch.object(trainer, 'run_epoch', side_effect=epoch):
                folder = Path(tmp)
                if disk:
                    s = trainer.fit(model, loaders, spec, None, torch.device('cpu'), folder, {}, Recipe(epochs=3, patience=2))
                    self.assertEqual(torch.load(folder/'best.pt',weights_only=True)['epoch'], 1)
                else:
                    with patch('torch.save',side_effect=AssertionError('CV must not write weights')):
                        s = trainer.fit(model, loaders, spec, None, torch.device('cpu'), folder, {}, Recipe(epochs=3, patience=2), save_checkpoint=False, summary_name='training_summary.json')
                    self.assertFalse((folder/'run_summary.json').exists())
                self.assertEqual(s['selected_epoch'],1);self.assertEqual(calls,['outer'])

    def test_fixed_entry_point_all_tasks_and_one_outer_pass(self):
        for outputs, loss in ((3, 'mse'), (5, 'mse'), (2, 'mse'), (4, 'mse'), (4, 'mae'), (1, 'mse')):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); rows = []
                for i in range(4 * outputs + (2 if outputs == 1 else 0)):
                    path = root / f'{i}.png'; Image.new('RGB', (12, 8), (20 + i, 70, 80)).save(path)
                    row = {'experiment_id': f'e{i:02}', 'resolved_image_path': str(path)}
                    if outputs == 4:
                        row.update(target_a=.1 + .01 * (i % 4), target_b=.2, target_c=.3,
                                   target_d=.4 - .01 * (i % 4))
                    elif outputs == 1:
                        row['SVI'] = 80. + 7 * i
                    else:
                        row['label'] = f'class{i % outputs}'
                    rows.append(row)
                workbook = root / 'data.xlsx'; output = root / 'run'; weight = root / 'initial.safetensors'
                weight.write_bytes(b'official-weights-fixture')
                with pd.ExcelWriter(workbook) as writer:
                    pd.DataFrame(rows[:2*outputs]).to_excel(writer, sheet_name='train', index=False)
                    pd.DataFrame(rows[2*outputs:3*outputs]).to_excel(writer, sheet_name='validation', index=False)
                    pd.DataFrame(rows[3*outputs:]).to_excel(writer, sheet_name='test', index=False)
                self.assertGreaterEqual(len(rows) - 3 * outputs, 1)
                argv = ['train', '--dataset', str(workbook), '--out', str(output), '--device', 'cpu',
                        '--backbone-checkpoint', str(weight), '--epochs', '2', '--patience', '2', '--num-workers', '0']
                if loss == 'mae': argv += ['--regression-loss', 'mae', '--regression-selection', 'mae']
                original_epoch = trainer.run_epoch; outer_calls = []
                def tracked(model, loader, *args, **kwargs):
                    if loader.dataset.groups[0][0] == rows[3*outputs]['experiment_id']:
                        outer_calls.append('test')
                    return original_epoch(model, loader, *args, **kwargs)
                def small_bags(frame, spec, **kwargs): return ExperimentBags(frame, spec, image_size=16, **kwargs)
                with patch.object(sys, 'argv', argv), patch.object(trainer, 'load_backbone', side_effect=lambda _: TinyViT()), \
                     patch.object(trainer, 'ExperimentBags', side_effect=small_bags), patch.object(trainer, 'run_epoch', side_effect=tracked):
                    trainer.main()
                self.assertEqual(outer_calls, ['test'])
                self.assertTrue((output / 'best.pt').exists())
                config = json.loads((output / 'config.json').read_text())
                self.assertEqual(config['design']['views_per_image'], 5)
                kind = {4: 'proportions', 1: 'regression'}.get(outputs, 'classification')
                self.assertEqual(config['task']['kind'], kind)
                summary = json.loads((output / 'run_summary.json').read_text())
                expected_metric = {'proportions': 'mae_pp', 'regression': 'mae'}.get(kind, 'macro_f1')
                self.assertEqual(summary['selection_metric'], expected_metric)
                self.assertEqual(config['selection_metric'], expected_metric)
                if outputs == 4:
                    self.assertEqual(config['loss']['name'], loss.upper())
                    metrics = json.loads((output / 'validation_metrics.json').read_text())
                    expected_loss = metrics['mae_pp'] / 100 if loss == 'mae' else (metrics['rmse_pp'] / 100) ** 2
                    self.assertAlmostEqual(metrics['loss'], expected_loss, places=6)
                self.assertTrue(summary['has_untouched_test'])
                n_test = len(rows) - 3 * outputs
                pred = pd.read_csv(output / 'test_predictions.csv')
                self.assertEqual(len(pred), n_test)
                if kind != 'regression':
                    prob_columns = [c for c in pred if c.startswith('prediction_') or c.startswith('p_')]
                    self.assertTrue(np.allclose(pred[prob_columns].sum(axis=1), 1, atol=1e-6))
                # selected model evaluated on train / validation / test, QIA-style summary
                table = pd.read_csv(output / 'summary_metrics.csv')
                self.assertEqual(table.split.tolist(), ['train', 'validation', 'test'])
                self.assertEqual(table.n.tolist(), [2 * outputs, outputs, n_test])
                key = 'f1_macro' if kind == 'classification' else 'Total_MAE'
                self.assertTrue(np.isfinite(table[key]).all())
                for split in ('train', 'validation', 'test'):
                    plot = 'confusion_matrix' if kind == 'classification' else 'parity'
                    self.assertTrue((output / f'{plot}_{split}.png').exists())
                self.assertEqual(len(pd.read_csv(output / 'predictions.csv')), len(rows))  # every experiment once
                history = pd.read_csv(output / 'history.csv')
                self.assertIn(f'val_{expected_metric}', history)

    def test_schema_and_bad_targets(self):
        numeric_label = pd.DataFrame({'label': [1, 2, 1]})
        self.assertEqual(infer_targets(numeric_label).kind, 'classification')
        with self.assertRaises(ValueError):infer_targets(pd.DataFrame({'target_size': [42.]}))
        with self.assertRaises(ValueError):infer_targets(pd.DataFrame({'label': ['a'], 'target_a': [.2], 'target_b': [.8]}))

    def test_requires_validation_sheet(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); rows = []
            for i in range(8):
                path = root / f'{i}.png'; Image.new('RGB', (12, 8), (20 + i, 70, 80)).save(path)
                rows.append({'experiment_id': f'e{i}', 'label': f'c{i % 2}', 'resolved_image_path': str(path)})
            workbook = root / 'data.xlsx'
            with pd.ExcelWriter(workbook) as writer:
                pd.DataFrame(rows[:4]).to_excel(writer, sheet_name='train', index=False)
                pd.DataFrame(rows[4:]).to_excel(writer, sheet_name='test', index=False)
            argv = ['train', '--dataset', str(workbook), '--out', str(root / 'run'), '--device', 'cpu']
            with patch.object(sys, 'argv', argv):
                with self.assertRaisesRegex(ValueError, 'validation'):
                    trainer.main()
            self.assertFalse((root / 'run').exists())

    def test_task_shortcut_resolves_workbook_and_output(self):
        for task, workbook in trainer.TASKS.items():
            self.assertTrue((trainer.SPLIT_DIR / workbook).is_file(), workbook)


if __name__ == '__main__':unittest.main()
