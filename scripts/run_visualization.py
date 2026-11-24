"""
========================================================================
 Visualization Script
========================================================================
[概要]
テスト画像に対してStage 0〜2および1次元U-Netのアンサンブルを実行し、
第II誘導の信頼度選択を含む補完前出力と、補完後の出力を画像として保存する。
設定された全モデルを使うため、学習に使った記録のOOF評価には利用しない。
推論結果の定性評価・デバッグ用途を想定している。
========================================================================
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os
import cv2
import pandas as pd
import numpy as np
import torch
from tqdm.auto import tqdm

# ==========================================
# 外部モジュールのインポート
# ==========================================
sys.path.append('libs')

# configから WORK_DIR, STAGE0_WEIGHT などを読み込む
import src.config as cfg
from src.pipeline import PhysioPipeline
from src.classifier import build_classifier
from src.postprocess import ECGPostProcessor
from src.visualization import save_visualization

if __name__ == "__main__":
    OUTPUT_DIR = Path("output_visualization")
    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"Results will be saved to: {OUTPUT_DIR}")

    # パスの確認
    csv_path = os.path.join(cfg.WORK_DIR, "test.csv")
    if not os.path.exists(csv_path):
        print(f"Error: test.csv not found at {csv_path}")
        sys.exit(1)

    df_test = pd.read_csv(csv_path)
    df_test["id"] = df_test["id"].astype(str)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    pipeline = PhysioPipeline(device=device)
    pipeline.load_models(
        stage0_w=cfg.STAGE0_WEIGHT,
        stage1_w=cfg.STAGE1_WEIGHT,
        stage2_w=cfg.STAGE2_WEIGHT,
        model_a_paths=cfg.MODEL_A_PATHS,
        model_b_paths=cfg.MODEL_B_PATHS
    )

    cls_model = build_classifier(device=device)
    postprocessor = ECGPostProcessor() 
    print(f"Starting prediction and visualization...")
    
    for sample_id, g in tqdm(df_test.groupby("id", sort=True)):
        img_path = os.path.join(cfg.WORK_DIR, "test", f"{sample_id}.png")
        if not os.path.exists(img_path): continue
            
        img_raw = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img_raw is None: continue

        sig_len = int(g.loc[g.lead=="II","number_of_rows"].iloc[0])

        # 前処理
        s1_best = pipeline.get_best_stage1_output(img_raw, cls_model)
            
        # 推論
        stage2_out = pipeline.run_stage2(s1_best, length=sig_len)
        resnet_out = pipeline.run_resnet_ensemble(stage2_out, original_len=sig_len)
        s2_sig, s2_conf = postprocessor.reconstruct_12lead(stage2_out, sig_len)
        
        # アンサンブル合成
        final_out = postprocessor.align_and_blend_signals(s2_sig, s2_conf, resnet_out)

        # 保存（座標計算は save_visualization 側で行う）
        save_visualization(sample_id, s1_best, s2_sig, OUTPUT_DIR, suffix="_stage2")
        save_visualization(sample_id, s1_best, final_out, OUTPUT_DIR, suffix="_final")
        
        np.save(str(OUTPUT_DIR / f"{sample_id}.npy"), final_out)

    print(f"All done! Check {OUTPUT_DIR}")