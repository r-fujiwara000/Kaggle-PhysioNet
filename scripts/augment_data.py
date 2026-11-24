"""
========================================================================
 Data Augmentation Script
========================================================================
[概要]
学習用データ（生成データおよびPTB-XLデータ）に対してデータ拡張を実行するスクリプト。
ランダムな区間へのノイズ付与による欠損シミュレーションを行い、データセットのバリエーションを増やす。
========================================================================
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import random
import numpy as np
from tqdm import tqdm

# ==========================================
# 外部モジュールのインポート
# ==========================================
import src.config as cfg
from src.signal_utils import augment_waveforms

# ==========================================
# 実験用設定（頻繁に変更・検証するパラメータ）
# ==========================================
VERSION = "ver1" 
N_MASKS_RANGE = (1, 3) 
MASK_PCT_RANGE = (0.05, 0.12)
NOISE_STD = 0.01 
NUM_VERSIONS = 2
BASE_SEED = 200

# ======================================================================
# メイン実行ブロック
# ======================================================================
def main():
    # --- 1. 出力ディレクトリの作成とファイル収集 ---
    save_dir = Path(cfg.AUG_BASE_SAVE_DIR) / VERSION
    save_dir.mkdir(parents=True, exist_ok=True)
    
    all_source_files = []
    print("Scanning input directories...")
    
    for d_path_str in cfg.AUG_INPUT_DIRS:
        d = Path(d_path_str)
        if d.exists():
            files = list(d.glob("*.npy"))
            print(f" -> Found {len(files)} files in: {d}")
            all_source_files.extend(files)
        else:
            print(f" Warning: Directory not found: {d}")

    print("\n--- Augmentation Process ---")
    print(f"Total Source Files: {len(all_source_files)}")
    print(f"Output Directory  : {save_dir}")
    print("-" * 30)

    # --- 2. バージョンごとのデータ拡張ループ ---
    for v in range(NUM_VERSIONS):
        # ----------------------------------------------------
        # 【処理1】シード値とファイル接尾辞の設定
        # ----------------------------------------------------
        current_seed = BASE_SEED + v
        random.seed(current_seed)
        np.random.seed(current_seed)
        
        current_suffix = f"_aug_v{v+1}"
        print(f"\n>>> Generating Version {v+1} (Suffix: {current_suffix}, Seed: {current_seed})")

        # ----------------------------------------------------
        # 【処理2】各ファイルへの拡張適用と保存
        # ----------------------------------------------------
        for fpath in tqdm(all_source_files, desc=f"Set {v+1}"):
            try:
                data = np.load(fpath)
                
                aug_data = augment_waveforms(
                    data, 
                    n_masks_range=N_MASKS_RANGE, 
                    mask_pct_range=MASK_PCT_RANGE, 
                    noise_std=NOISE_STD,
                    min_seg_len=50
                )
                
                save_name = f"{fpath.stem}{current_suffix}.npy"
                save_path = save_dir / save_name
                
                np.save(save_path, aug_data)
                
            except Exception as e:
                print(f"Error processing {fpath.name}: {e}")

    print("\nAll augmentations completed!")

if __name__ == "__main__":
    main()