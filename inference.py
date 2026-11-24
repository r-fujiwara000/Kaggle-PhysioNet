"""
========================================================================
 ECG Inference Pipeline (with Signal Completion)
========================================================================
[概要]
公開ベースライン（Stage0〜2）に、信頼度を用いる波形補完と合成を加えた推論処理。

[主な追加処理]
1. ヒートマップの最大確率を、時刻ごとの信頼度指標として後段に渡す。
   第II誘導の重複区間は、信頼度が高い方を選ぶ。
2. 波形12chと信頼度12chを入力する2系統の1次元U-Netで補完する。
   画像側のモデルの再学習は、このスクリプトには含まない。
3. 条件を満たす高信頼度区間で基線を合わせ、信頼度の2乗で合成する。
   高信頼度の区間ほど元出力を優先するが、元波形の不変を保証するものではない。

入力変換は学習処理と共通。
========================================================================
"""

import os
import sys
import cv2
import pandas as pd
import numpy as np
import torch
from tqdm.auto import tqdm

# ==========================================
# 外部モジュールのインポート
# ==========================================
sys.path.append('libs')
try:
    # --- 設定ファイル ---
    import src.config as cfg
    
    # --- 分類器とパイプライン本体 ---
    from src.classifier import build_classifier
    from src.pipeline import PhysioPipeline  

    # --- 波形の整形・再構成モジュール ---
    from src.postprocess import ECGPostProcessor
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Make sure 'src' and 'libs' directories are correctly set up.")
    sys.exit(1)


# ======================================================================
# メイン実行ブロック
# ======================================================================
if __name__ == "__main__":
    # --- 1. 初期化とデータ読み込み ---
    if not os.path.exists(os.path.join(cfg.WORK_DIR, "test.csv")):
        print(f"Error: test.csv not found in {cfg.WORK_DIR}")
        sys.exit(1)

    df_test = pd.read_csv(os.path.join(cfg.WORK_DIR, "test.csv"))
    df_test["id"] = df_test["id"].astype(str)
    
    sample_sub_path = os.path.join(cfg.WORK_DIR, "sample_submission.parquet")
    sample_submission = pd.read_parquet(sample_sub_path)[["id"]] if os.path.exists(sample_sub_path) else pd.DataFrame({"id": []})

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # パイプラインと全モデルの読み込み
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
    
    # 推論結果の格納用リスト
    res = []
    
    print(f"Building submission with Ensemble ({len(cfg.MODEL_A_PATHS)} Attn + {len(cfg.MODEL_B_PATHS)} Basic), Alignment & Blending...")
    
    # --- 2. 画像ごとの推論ループ ---
    for sample_id, g in tqdm(df_test.groupby("id", sort=True)):
        img_path = os.path.join(cfg.WORK_DIR, "test", f"{sample_id}.png")
        if not os.path.exists(img_path):
            continue

        img_raw = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img_raw is None:
            continue

        fs = int(g.fs.iloc[0])
        sig_len = int(g.loc[g.lead == "II", "number_of_rows"].iloc[0])

        # ----------------------------------------------------
        # 【処理1】画像の前処理と波形領域の特定 (ベースラインを活用)
        # ----------------------------------------------------
        s1_best = pipeline.get_best_stage1_output(img_raw, cls_model)
            
        # ----------------------------------------------------
        # 【処理2】予測確率の抽出と独自モデルによる波形補完
        # ----------------------------------------------------
        # ① 波形と予測確率の抽出
        stage2_out = pipeline.run_stage2(s1_best, length=sig_len)
        
        # ② 抽出したデータを元に、1次元U-Netで欠損箇所を推論
        resnet_out = pipeline.run_resnet_ensemble(stage2_out, original_len=sig_len)

        # ③ 分割されたデータを12誘導の連続した波形に再構築
        s2_sig, s2_conf = postprocessor.reconstruct_12lead(stage2_out, sig_len)
        
        # ④ 波形の高さ補正とアンサンブル合成
        final_out = postprocessor.align_and_blend_signals(s2_sig, s2_conf, resnet_out)
        
        # ⑤ 提出用フォーマットに変換
        res.append(postprocessor.make_submission_from_resnet_pred(sample_id, fs, sig_len, final_out))

    # --- 3. 提出用データの出力 ---
    postprocessor.finalize_and_save_submission(res, sample_submission, "submission.csv")