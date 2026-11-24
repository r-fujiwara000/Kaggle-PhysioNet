"""
========================================================================
 Training Script - Model B (BasicUNet)
========================================================================
[概要]
1次元U-Net（Group B）の学習スクリプト。Stage 2の出力波形と予測確率を入力とし、
信頼度の低い区間の波形を補完する。生成データおよびPTB-XL外部データを組み合わせて
拡張前後の記録IDを統一してGroupKFoldで分割する。検証のオンライン拡張は無効。
正解の欠損区間は損失から除き、分割表 fold_map.csv を重みと同じフォルダに保存する。
残差ブロックやAttentionを持たないシンプルな畳み込み構成と入力波形への残差加算で補完する。
========================================================================
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from torch.utils.data import ConcatDataset

# ライブラリパスの設定
sys.path.append('libs')

from src.models.resnet import BasicUNet # Model B (Basic)
from src.trainer import run_training
from src.dataset import ECGDataset

# ==========================================
# 設定エリア（データソースの個別管理）
# ==========================================
EXP_ID = "exp001"
SAVE_DIR = Path(f"weights/train_model/model_b/{EXP_ID}")

# -------------------------------------------------
# 1. 生成データ（Stage2出力）
# -------------------------------------------------
USE_GEN_RAW = True       # 生成された元データを使うか
USE_GEN_AUG = True       # 生成データの拡張版を使うか

# -------------------------------------------------
# 2. PTB-XLデータ（外部データ）
# -------------------------------------------------
USE_PTBXL_RAW = True     # PTB-XLの元データを使うか
USE_PTBXL_AUG = True     # PTB-XLの拡張データを使うか

# -------------------------------------------------
# 拡張データのバージョン指定
# -------------------------------------------------
AUG_VERSIONS = ["ver1"]  # 使用する拡張バージョン

# 学習ハイパーパラメータ (Basicモデル用)
CONFIG = {
    'batch_size': 32,      # Group A より小さめ
    'lr': 0.0005,          # 学習率も少し抑えめ
    'epochs': 150,         # Epoch多め
    'patience': 20,
    'n_folds': 5,
    'weight_decay': 1e-2,
    'mixing_power': 3.0,
    'loss_weight_missing': 5.0
}

# ==========================================
# データセット構築ロジック（4フラグ対応版）
# ==========================================
def get_dataset():
    datasets = []
    
    # 正解ラベルのフォルダパス
    csv_path_raw = Path("data/train_csvs")   # Generatedデータ用
    csv_path_ptb = Path("data/ptbxl_csvs")   # PTB-XLデータ用

    print(f"--- Dataset Preparation (Model B) ---")

    # -------------------------------------------------------
    # 1. 元データ (Raw) の読み込み
    # -------------------------------------------------------
    # Generated Raw
    if USE_GEN_RAW:
        p = Path("data/generated_train_data")
        if p.exists(): 
            print(f"[GEN_RAW] Adding data from: {p}")
            datasets.append(ECGDataset(npy_dir=p, csv_dir=csv_path_raw, augment=True))
        else:
            print(f"Warning: {p} not found (USE_GEN_RAW=True)")

    # PTB-XL Raw
    if USE_PTBXL_RAW:
        p = Path("data/ptbxl_train_data")
        if p.exists():
            print(f"[PTB_RAW] Adding data from: {p}")
            datasets.append(ECGDataset(npy_dir=p, csv_dir=csv_path_ptb, augment=True))
        else:
            print(f"Warning: {p} not found (USE_PTBXL_RAW=True)")

    # -------------------------------------------------------
    # 2. 拡張データ (Augmented) の読み込み
    # -------------------------------------------------------
    for ver in AUG_VERSIONS:
        p = Path("data/augmented_train_data") / ver
        
        if p.exists():
            print(f"Scanning AUGMENTED folder: {p}")
            
            if USE_GEN_AUG:
                ds = ECGDataset(npy_dir=p, csv_dir=csv_path_raw, augment=True, source="competition")
                if len(ds) > 0:
                    print(f"   -> [GEN_AUG] Added Generated-based files ({ver})")
                    datasets.append(ds)

            if USE_PTBXL_AUG:
                ds = ECGDataset(npy_dir=p, csv_dir=csv_path_ptb, augment=True, source="ptbxl")
                if len(ds) > 0:
                    print(f"   -> [PTB_AUG] Added PTB-XL-based files ({ver})")
                    datasets.append(ds)
        else:
            if USE_GEN_AUG or USE_PTBXL_AUG:
                print(f"Warning: Augmented version folder not found: {p}")

    # -------------------------------------------------------
    # 3. 結合
    # -------------------------------------------------------
    if not datasets:
        raise FileNotFoundError("No datasets selected! Check your flags (USE_*) and paths.")

    if len(datasets) > 1:
        combined = ConcatDataset(datasets)
        combined.npy_files = []
        for ds in datasets:
            combined.npy_files.extend(ds.npy_files)
        
        print(f"Combined {len(datasets)} datasets. Total samples: {len(combined)}")
        return combined
    
    print(f"Loaded single dataset. Total samples: {len(datasets[0])}")
    return datasets[0]

# ==========================================
# 実行
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Model B (Basic) on {device}")
    
    try:
        dataset = get_dataset()
        SAVE_DIR.mkdir(parents=True, exist_ok=True)
        
        run_training(
            model_class=BasicUNet,
            dataset=dataset,
            save_dir=str(SAVE_DIR),
            config=CONFIG,
            device=device
        )
        
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()
        raise