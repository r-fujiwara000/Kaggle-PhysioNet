"""
========================================================================
 PTB-XL Data Preparation Script
========================================================================
[概要]
外部データセットであるPTB-XLのWFDB形式データ（.hea, .dat）を読み込み、
学習パイプラインで利用可能なNumpy配列（13ch）および正解ラベル（CSV）に変換するスクリプト。
========================================================================
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import glob
import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm

# ==========================================
# 外部モジュールのインポート
# ==========================================
import src.config as cfg
from src.signal_utils import create_input_npy

# ======================================================================
# メイン実行ブロック
# ======================================================================
def main():
    # --- 1. パスの設定とディレクトリ作成 ---
    ptb_root = Path(cfg.PTB_XL_ROOT_DIR)
    out_npy_dir = Path(cfg.PTBXL_OUTPUT_NPY_DIR)
    out_csv_dir = Path(cfg.PTBXL_OUTPUT_CSV_DIR)
    
    if not ptb_root.exists():
        print(f"Error: PTB-XL folder not found at: {ptb_root.absolute()}")
        return

    records_root = ptb_root / "records500"
    if not records_root.exists():
        print(f"Error: 'records500' folder not found inside {ptb_root}")
        return

    out_npy_dir.mkdir(parents=True, exist_ok=True)
    out_csv_dir.mkdir(parents=True, exist_ok=True)
    
    search_path = records_root / "*"
    record_folders = sorted(glob.glob(str(search_path)))
    
    print(f"Found {len(record_folders)} record groups in {search_path}")
    
    processed_count = 0
    error_count = 0
    
    # --- 2. データ変換処理ループ ---
    for folder in tqdm(record_folders, desc="Processing folders"):
        folder_path = Path(folder)
        if not folder_path.is_dir(): 
            continue

        hea_files = list(folder_path.glob("*_hr.hea"))
        
        for hea_file in hea_files:
            try:
                # ----------------------------------------------------
                # 【処理1】WFDB形式の信号読み込みとデータ長検証
                # ----------------------------------------------------
                record_path = str(hea_file.with_suffix(''))
                record_id = hea_file.stem.replace('_hr', '')
                save_id = f"ptbxl_{record_id}"
                
                signals, fields = wfdb.rdsamp(record_path)
                
                if signals.shape[0] != cfg.RESNET_TARGET_LEN:
                    continue

                # ----------------------------------------------------
                # 【処理2】モデル入力用フォーマット（NPY）の生成と保存
                # ----------------------------------------------------
                npy_data = create_input_npy(signals, cfg.RESNET_TARGET_LEN)
                np.save(out_npy_dir / f"{save_id}.npy", npy_data)
                
                # ----------------------------------------------------
                # 【処理3】正解ラベル（CSV）の生成と保存
                # ----------------------------------------------------
                df = pd.DataFrame(signals, columns=cfg.LEADS_ORDER)
                df.to_csv(out_csv_dir / f"{save_id}.csv", index=False)
                
                processed_count += 1
                
            except Exception as e:
                error_count += 1
                print(f"[ERROR] Failed to process {record_id}: {e}")

    print("-" * 30)
    print("Processing Complete!")
    print(f"  Success: {processed_count}")
    print(f"  Errors : {error_count}")
    print(f"  NPY Output: {out_npy_dir}")
    print(f"  CSV Output: {out_csv_dir}")

if __name__ == "__main__":
    main()