"""
波形記録ごとのGroupKFoldで補完モデルを学習する。
検証のオンライン拡張は無効にし、有効な正解位置だけで損失を計算する。
学習時のfold_map.csvを重みと同じフォルダに保存し、OOF評価で再利用する。
"""
import csv
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Subset

from src.dataset import record_id, without_augmentation


def make_group_splits(dataset, n_folds):
    """画像種別・拡張前後を同じ記録としてまとめ、分割と記録IDの一覧を返す。"""
    groups = np.array([record_id(p) for p in dataset.npy_files])
    if len(groups) != len(dataset):
        raise ValueError("Dataset and npy_files lengths differ")
    splits = list(GroupKFold(n_splits=n_folds).split(np.arange(len(dataset)), groups=groups))
    return splits, groups


def masked_mse(prediction, target, mask, weight=None):
    """欠損した正解位置を除外し、有効点数で正規化する。"""
    valid = mask > 0
    if not valid.any():
        raise ValueError("No valid targets in this batch")
    error = prediction[valid].float() - target[valid].float()
    loss = error.square()
    if weight is not None:
        loss = loss * torch.broadcast_to(weight, target.shape)[valid].float()
    return loss.mean()


def run_training(model_class, dataset, save_dir, config, device):
    """検証損失が最小の重みを保存する。再学習には既存重みのない出力先を使う。"""
    save_dir = Path(save_dir)
    if any(save_dir.glob("best_fold*.pth")):
        raise FileExistsError(f"Checkpoints already exist in {save_dir}; choose a new EXP_ID.")
    splits, groups = make_group_splits(dataset, config["n_folds"])
    validation_dataset = without_augmentation(dataset)
    save_dir.mkdir(exist_ok=True, parents=True)
    fold_map = {str(groups[i]): fold for fold, (_, indices) in enumerate(splits) for i in indices}
    with (save_dir / "fold_map.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["record_id", "val_fold"])
        writer.writerows(sorted(fold_map.items()))

    device = torch.device(device)
    batch_size = config["batch_size"]
    mixing_power = config.get("mixing_power", 3.0)
    missing_weight = config.get("loss_weight_missing", 5.0)
    workers = config.get("num_workers", 2)
    use_amp = device.type == "cuda"
    print(f"Start Training: {save_dir.name}")

    for fold, (train_idx, val_idx) in enumerate(splits):
        print(f"\n=== Fold {fold + 1}/{len(splits)} ===")
        train_loader = DataLoader(
            Subset(dataset, train_idx), batch_size=batch_size, shuffle=True,
            num_workers=workers, drop_last=False,
        )
        val_loader = DataLoader(
            Subset(validation_dataset, val_idx), batch_size=batch_size,
            shuffle=False, num_workers=workers,
        )
        model = model_class().to(device)
        optimizer = optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
        scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
        best_loss = float("inf")
        patience_count = 0

        for epoch in range(config["epochs"]):
            model.train()
            for x, y, mask in train_loader:
                x, y, mask = x.to(device), y.to(device), mask.to(device)
                optimizer.zero_grad()
                with torch.amp.autocast(device.type, enabled=use_amp):
                    out = model(x)
                    mix = x[:, 12:, :].clamp(0, 1) ** mixing_power
                    prediction = x[:, :12, :] * mix + out * (1 - mix)
                    weight = (1 - mix) * missing_weight + 1
                    loss = masked_mse(prediction, y, mask, weight)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            model.eval()
            loss_sum = 0.0
            valid_count = 0.0
            with torch.no_grad():
                for x, y, mask in val_loader:
                    x, y, mask = x.to(device), y.to(device), mask.to(device)
                    with torch.amp.autocast(device.type, enabled=use_amp):
                        out = model(x)
                        mix = x[:, 12:, :].clamp(0, 1) ** mixing_power
                        prediction = x[:, :12, :] * mix + out * (1 - mix)
                        loss = masked_mse(prediction, y, mask)
                    count = mask.sum().item()
                    loss_sum += loss.item() * count
                    valid_count += count
            if valid_count == 0:
                raise ValueError(f"No valid validation targets in fold {fold}")
            val_loss = loss_sum / valid_count
            if not np.isfinite(val_loss):
                raise ValueError(f"Non-finite validation loss in fold {fold}")
            scheduler.step()
            print(f" Ep {epoch + 1}: Val {val_loss:.6f}")
            if val_loss < best_loss:
                best_loss = val_loss
                patience_count = 0
                torch.save(model.state_dict(), save_dir / f"best_fold{fold}.pth")
            else:
                patience_count += 1
                if patience_count >= config["patience"]:
                    break
