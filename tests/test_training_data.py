"""Regression checks for ECG data separation, masks, and the training loop."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import ConcatDataset

from src.config import LEADS_ORDER
from src.dataset import ECGDataset, record_id, without_augmentation
from src.postprocess import ECGPostProcessor
from src.signal_utils import (
    create_input_npy, make_completion_input, reconstruct_12lead,
    resample_targets_with_mask, select_lead_ii,
)
from src.trainer import make_group_splits, masked_mse, run_training

# The Stage 0-2 code is not bundled; it is placed in libs/ separately (see README).
LIBS_READY = (Path(__file__).resolve().parent.parent / "libs" / "stage0_common.py").is_file()


class TinyCompletionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Conv1d(24, 12, 1)
        nn.init.zeros_(self.layer.weight)
        nn.init.zeros_(self.layer.bias)

    def forward(self, x):
        return self.layer(x)


class DatasetRegressionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ecg-regression-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw = self.root / "raw"
        self.aug = self.root / "aug"
        self.csv = self.root / "labels"
        for path in (self.raw, self.aug, self.csv):
            path.mkdir()
        self.length = 64

    def add_record(self, rid, image_suffix="-0001", augmented=True, labels=None):
        if labels is None:
            labels = np.full((self.length, 12), 2.0, dtype=np.float32)
            labels[:16, 3] = np.nan
        pd.DataFrame(labels, columns=LEADS_ORDER).to_csv(self.csv / f"{rid}.csv", index=False)
        data = create_input_npy(np.nan_to_num(labels), self.length)
        data[4:8] = 0.5
        np.save(self.raw / f"{rid}{image_suffix}.npy", data)
        if augmented:
            np.save(self.aug / f"{rid}{image_suffix}_aug_v1.npy", data)
        return data

    def combined_dataset(self, augment=True):
        datasets = [
            ECGDataset(path, self.csv, target_len=self.length, augment=augment)
            for path in (self.raw, self.aug)
        ]
        result = ConcatDataset(datasets)
        result.npy_files = [p for ds in datasets for p in ds.npy_files]
        return result

    def test_augmented_and_original_records_share_every_fold(self):
        for i in range(5):
            self.add_record(str(100 + i))
            self.add_record(f"ptbxl_{i:05d}", image_suffix="")
        dataset = self.combined_dataset()
        splits, groups = make_group_splits(dataset, 5)
        seen = []
        for train_idx, val_idx in splits:
            self.assertFalse(set(groups[train_idx]) & set(groups[val_idx]))
            seen.extend(val_idx)
        self.assertEqual(sorted(seen), list(range(len(dataset))))
        self.assertEqual(len(set(groups)), 10)
        self.assertEqual(record_id("ptbxl_00001_aug_v12.npy"), "ptbxl_00001")
        self.assertEqual(record_id("123-0012_aug_v2.npy"), "123")

    def test_mixed_folder_separates_sources_without_duplicate_entries(self):
        self.add_record("100")
        self.add_record("ptbxl_00001", image_suffix="")
        competition = ECGDataset(self.aug, self.csv, source="competition")
        external = ECGDataset(self.aug, self.csv, source="ptbxl")
        self.assertEqual([record_id(p) for p in competition.npy_files], ["100"])
        self.assertEqual([record_id(p) for p in external.npy_files], ["ptbxl_00001"])
        self.assertEqual(len(set(competition.npy_files + external.npy_files)), 2)

    def test_missing_labels_raise_instead_of_creating_zero_loss_samples(self):
        np.save(self.raw / "100-0001.npy", np.zeros((13, self.length)))
        with self.assertRaisesRegex(FileNotFoundError, "label CSV"):
            ECGDataset(self.raw, self.csv)

    def test_missing_target_positions_are_masked_but_real_zero_is_valid(self):
        labels = np.zeros((self.length, 12), dtype=np.float32)
        labels[:, 3:] = np.nan
        self.add_record("100", labels=labels)
        _, target, mask = ECGDataset(self.raw, self.csv, target_len=self.length)[0]
        self.assertEqual(mask.sum().item(), self.length * 3)
        self.assertTrue(torch.equal(target, torch.zeros_like(target)))
        self.assertTrue(torch.equal(mask[:3], torch.ones_like(mask[:3])))

    def test_all_missing_targets_raise(self):
        self.add_record("100", labels=np.full((self.length, 12), np.nan))
        with self.assertRaisesRegex(ValueError, "No finite target"):
            ECGDataset(self.raw, self.csv)[0]

    def test_wrong_lead_schema_raises(self):
        self.add_record("100")
        labels = pd.read_csv(self.csv / "100.csv")
        labels.rename(columns={"I": "unknown"}).to_csv(self.csv / "100.csv", index=False)
        with self.assertRaisesRegex(ValueError, "lead columns"):
            ECGDataset(self.raw, self.csv)[0]

    def test_input_and_label_length_mismatch_raises(self):
        self.add_record("100")
        labels = pd.read_csv(self.csv / "100.csv")
        labels.iloc[:-1].to_csv(self.csv / "100.csv", index=False)
        with self.assertRaisesRegex(ValueError, "lengths differ"):
            ECGDataset(self.raw, self.csv)[0]

    def test_validation_is_repeatable_without_mutating_training_dataset(self):
        self.add_record("100")
        training = self.combined_dataset()
        validation = without_augmentation(training)
        self.assertEqual(validation.npy_files, training.npy_files)
        self.assertTrue(all(ds.augment for ds in training.datasets))
        self.assertTrue(all(not ds.augment for ds in validation.datasets))
        with patch("src.dataset.random.random", side_effect=AssertionError("random augmentation")):
            for index in range(len(validation)):
                for first, second in zip(validation[index], validation[index]):
                    self.assertTrue(torch.equal(first, second))

    def test_online_mask_removes_both_signal_and_confidence(self):
        self.add_record("100")
        dataset = ECGDataset(self.raw, self.csv, target_len=self.length, augment=True)
        with patch("src.dataset.random.random", return_value=0.6), \
             patch("src.dataset.random.sample", return_value=[0, 4]), \
             patch("src.dataset.random.randint", return_value=1):
            x, _, _ = dataset[0]
        self.assertTrue(torch.equal(x[0, 1:9], torch.zeros(8)))
        self.assertTrue(torch.equal(x[12, 1:9], torch.zeros(8)))

    @unittest.skipUnless(LIBS_READY, "libs/ (Stage 0-2 code, placed separately) is missing")
    def test_dataset_matches_inference_input_after_resampling(self):
        from src.pipeline import PhysioPipeline

        data = self.add_record("100")
        data[1, :16], data[5, :16] = 3.0, 0.9
        data[3, :16], data[7, :16] = 7.0, 0.2
        np.save(self.raw / "100-0001.npy", data)
        dataset = ECGDataset(self.raw, self.csv, target_len=32)
        training_input = dataset[0][0]

        class CaptureInput(nn.Module):
            def forward(self, x):
                self.captured = x.detach().clone()
                return x[:, :12]

        model = CaptureInput()
        pipeline = PhysioPipeline(device="cpu")
        pipeline.resnet_target_len = 32
        pipeline.models_a = [model]
        pipeline.models_b = []
        prediction = pipeline.run_resnet_ensemble(data, self.length)
        self.assertTrue(torch.equal(training_input, model.captured[0]))
        self.assertEqual(prediction.shape, (12, self.length))
        self.assertTrue(np.isfinite(prediction).all())

    def test_training_writes_checkpoints_and_actual_group_assignments(self):
        for i in range(4):
            self.add_record(str(100 + i))
        dataset = self.combined_dataset(augment=False)
        destination = self.root / "training"
        config = dict(n_folds=2, epochs=1, batch_size=64, lr=0.01,
                      weight_decay=0.0, patience=1, num_workers=0)
        with contextlib.redirect_stdout(io.StringIO()):
            run_training(TinyCompletionModel, dataset, destination, config, "cpu")
        mapping = pd.read_csv(destination / "fold_map.csv", dtype={"record_id": str})
        self.assertEqual(len(mapping), 4)
        self.assertFalse(mapping.record_id.duplicated().any())
        self.assertEqual(set(mapping.val_fold), {0, 1})
        splits, groups = make_group_splits(dataset, 2)
        assignment = dict(zip(mapping.record_id, mapping.val_fold))
        for fold, (_, validation) in enumerate(splits):
            self.assertTrue(all(assignment[groups[i]] == fold for i in validation))
            state = torch.load(destination / f"best_fold{fold}.pth", weights_only=True)
            self.assertTrue(all(torch.isfinite(value).all() for value in state.values()))
            self.assertGreater(state["layer.weight"].abs().sum().item(), 0.0)

    def test_retraining_cannot_overwrite_existing_checkpoints(self):
        self.add_record("100")
        destination = self.root / "old_run"
        destination.mkdir()
        checkpoint = destination / "best_fold0.pth"
        checkpoint.write_bytes(b"existing-checkpoint")
        with self.assertRaisesRegex(FileExistsError, "new EXP_ID"):
            run_training(TinyCompletionModel, self.combined_dataset(),
                         destination, {}, "cpu")
        self.assertEqual(checkpoint.read_bytes(), b"existing-checkpoint")
        self.assertFalse((destination / "fold_map.csv").exists())


class SignalAndLossRegressionTests(unittest.TestCase):
    def test_upsampling_does_not_interpolate_across_missing_targets(self):
        target, mask = resample_targets_with_mask([[2, np.nan, 8, 10]], 8)
        np.testing.assert_array_equal(target, [[2, 0, 0, 0, 8, 9, 10, 10]])
        np.testing.assert_array_equal(mask, [[1, 0, 0, 0, 1, 1, 1, 1]])

    def test_downsampling_preserves_missing_target_mask(self):
        target, mask = resample_targets_with_mask([[1, 2, np.nan, 4, 5, 6, 7, 8]], 4)
        np.testing.assert_array_equal(target, [[1, 0, 5, 7]])
        np.testing.assert_array_equal(mask, [[1, 0, 1, 1]])

    def test_infinite_targets_are_excluded(self):
        target, mask = resample_targets_with_mask([[0, np.inf, -np.inf, np.nan, 2]], 5)
        np.testing.assert_array_equal(target, [[0, 0, 0, 0, 2]])
        np.testing.assert_array_equal(mask, [[1, 0, 0, 0, 1]])

    def test_masked_targets_do_not_change_loss_or_gradients(self):
        prediction = torch.tensor([1.0, 999.0, 3.0], requires_grad=True)
        target = torch.tensor([0.0, float("nan"), 1.0])
        mask = torch.tensor([1.0, 0.0, 1.0])
        loss = masked_mse(prediction, target, mask)
        self.assertEqual(loss.item(), 2.5)
        loss.backward()
        torch.testing.assert_close(prediction.grad, torch.tensor([1.0, 0.0, 2.0]))

    def test_weighted_loss_is_normalized_by_observed_count(self):
        loss = masked_mse(
            torch.tensor([1.0, 100.0, 3.0]), torch.zeros(3),
            torch.tensor([1.0, 0.0, 1.0]), torch.tensor([2.0, 5.0, 2.0]),
        )
        self.assertEqual(loss.item(), 10.0)

    def test_all_masked_loss_raises(self):
        with self.assertRaisesRegex(ValueError, "No valid targets"):
            masked_mse(torch.ones(3), torch.zeros(3), torch.zeros(3))

    def test_lead_ii_uses_highest_confidence_without_mutating_input(self):
        data = create_input_npy(np.ones((16, 12)), 16)
        data[1, :4], data[5, :4] = 3.0, 0.9
        data[3], data[7] = 7.0, 0.2
        data[7, 1] = 0.95
        data[7, 2] = 0.9  # On ties, retain the earlier short-lead row.
        original = data.copy()
        selected = select_lead_ii(data)
        np.testing.assert_array_equal(data, original)
        np.testing.assert_array_equal(selected[3, :4], [3, 7, 3, 3])
        signal, confidence = reconstruct_12lead(data, 16)
        np.testing.assert_allclose(signal[1, :4], [3, 7, 3, 3], atol=1e-5)
        np.testing.assert_allclose(confidence[1, :4], [0.9, 0.95, 0.9, 0.9])
        post_signal, post_conf = ECGPostProcessor().reconstruct_12lead(data, 16)
        np.testing.assert_array_equal(post_signal, signal)
        np.testing.assert_array_equal(post_conf, confidence)
        np.testing.assert_array_equal(make_completion_input(data, 16)[:12], signal)


if __name__ == "__main__":
    unittest.main()
