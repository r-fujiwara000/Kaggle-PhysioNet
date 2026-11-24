"""
波形補完用のデータ読み込み。記録IDを拡張前後で統一し、
正解CSVの欠損区間をマスクとして保持する。入力変換は推論と共通。
"""
from copy import copy
from pathlib import Path
import random
import re

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, Dataset

from src.config import LEADS_ORDER
from src.signal_utils import make_completion_input, resample_targets_with_mask


def record_id(path):
    """画像の種類と拡張の接尾辞を除き、元の波形記録のIDを返す。"""
    return re.sub(r"_aug_v\d+$", "", Path(path).stem).split("-", 1)[0]


def without_augmentation(dataset):
    """同じファイル順序を保ち、オンライン拡張だけを無効にした評価用Datasetを返す。"""
    if isinstance(dataset, ConcatDataset):
        result = ConcatDataset([without_augmentation(d) for d in dataset.datasets])
        result.npy_files = [p for d in result.datasets for p in d.npy_files]
        return result
    if not isinstance(dataset, ECGDataset):
        raise TypeError(f"Unsupported dataset: {type(dataset).__name__}")
    result = copy(dataset)
    result.augment = False
    return result


class ECGDataset(Dataset):
    """波形・信頼度24ch、正解12ch、有効な正解位置のマスクを返す。"""

    def __init__(self, npy_dir, csv_dir, target_len=5000, augment=False, source=None):
        """
        sourceで混在フォルダをcompetition/PTB-XLに分ける。
        対応する正解CSVがない場合は、ゼロ損失のサンプルを作らずエラーにする。
        """
        if source not in (None, "competition", "ptbxl"):
            raise ValueError(f"Unknown source: {source}")
        if target_len <= 0:
            raise ValueError("target_len must be positive")
        npy_dir = Path(npy_dir)
        if not npy_dir.is_dir():
            raise FileNotFoundError(npy_dir)
        self.target_len = target_len
        self.augment = augment
        self.csv_dir = Path(csv_dir)
        files = sorted(npy_dir.glob("*.npy"))
        self.npy_files = [
            p for p in files
            if source is None or record_id(p).startswith("ptbxl_") == (source == "ptbxl")
        ]
        label_paths = {self.csv_dir / f"{record_id(p)}.csv" for p in self.npy_files}
        missing = sorted(p for p in label_paths if not p.is_file())
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} label CSV files are missing: "
                + ", ".join(str(p) for p in missing[:5])
            )

    def __len__(self):
        return len(self.npy_files)

    def process_data(self, data):
        """第II誘導の信頼度選択と12誘導への再構築を、推論と同じ処理で行う。"""
        return make_completion_input(data, self.target_len)

    def __getitem__(self, idx):
        """読み込み失敗は例外にし、正解の欠損はマスクで損失から除く。"""
        npy_path = self.npy_files[idx]
        data = np.load(npy_path, allow_pickle=False)
        in_arr = self.process_data(data)
        csv_path = self.csv_dir / f"{record_id(npy_path)}.csv"
        target_df = pd.read_csv(csv_path)
        if len(target_df.columns) != len(LEADS_ORDER) or set(target_df.columns) != set(LEADS_ORDER):
            raise ValueError(f"Unexpected lead columns in {csv_path}: {list(target_df.columns)}")
        target_vals = target_df[LEADS_ORDER].to_numpy(dtype=np.float32).T
        if target_vals.shape[1] != data.shape[1]:
            raise ValueError(f"Input/label lengths differ for {npy_path.name}")
        tgt_arr, mask_arr = resample_targets_with_mask(target_vals, self.target_len)
        if not mask_arr.any():
            raise ValueError(f"No finite target values in {csv_path}")

        if self.augment and random.random() < 0.9:
            if random.random() < 0.5:
                in_arr += np.random.normal(0, 0.01, in_arr.shape).astype(np.float32)
            seq_len = in_arr.shape[1]
            if random.random() < 0.4:
                affected = random.sample(range(12), random.randint(1, 6))
                mask_len = max(1, int(seq_len * 0.6))
                start = random.randint(0, seq_len - mask_len)
                for ch in affected:
                    in_arr[ch, start:start + mask_len] = 0.0
                    in_arr[ch + 12, start:start + mask_len] = 0.0
            else:
                seg_len = max(1, seq_len // 4)
                for ch in random.sample(range(12), random.randint(2, 6)):
                    start = (ch // 3) * seg_len + random.randint(0, seg_len // 2)
                    end = min(seq_len, start + max(1, seg_len // 2))
                    in_arr[ch, start:end] = 0.0
                    in_arr[ch + 12, start:end] = 0.0
            in_arr[12:] = np.clip(in_arr[12:], 0.0, 1.0)

        return tuple(torch.from_numpy(a).float() for a in (in_arr, tgt_arr, mask_arr))
