"""
========================================================================
 Training Data Generation Script
========================================================================
[概要]
ベースラインの推論モデル（Stage 0〜2）を用いて、元の心電図画像から波形データを抽出し、
後続の学習パイプラインで利用可能な形式（Numpy配列）に変換・保存するスクリプト。
重複する第II誘導は推論と同じ信頼度選択を行う。既存キャッシュも読込時に同じ処理を適用する。
========================================================================
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from scipy.signal import savgol_filter
from tqdm.auto import tqdm

# ==========================================
# 外部モジュールのインポート
# ==========================================
# Stage0〜2 のコード（hengck23 氏の公開物）は同梱していない。libs/ に別途配置する。
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "libs"))

import src.config as cfg
from src.image_preprocessing import change_color
from src.signal_utils import generate_lead_ids, select_lead_ii
from src.models.segmentation import Net3

try:
    from stage0_model import Net as Stage0Net
    from stage0_common import load_net as load_net_s0, image_to_batch, output_to_predict as s0_predict, normalise_by_homography
    from stage1_model import Net as Stage1Net
    from stage1_common import load_net as load_net_s1, output_to_predict as s1_predict, rectify_image
    from stage2_common import pixel_to_series
except ImportError as e:
    print(f"Error importing external modules: {e}")
    sys.exit(1)

# ==========================================
# 実験用設定
# ==========================================
TARGET_SUFFIX = "-0004" 
NUM_SAMPLES = None 

# ======================================================================
# メイン実行ブロック
# ======================================================================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    out_dir = Path(cfg.GEN_TRAIN_DATA_DIR)
    out_dir.mkdir(exist_ok=True, parents=True)

    # --- 1. 初期化とメタデータの読み込み ---
    data_root = Path(cfg.TRAIN_DATA_ROOT_DIR)
    csv_path = Path(cfg.TRAIN_CSV_PATH)
    
    print(f"Scanning images in {data_root} ...")
    if not data_root.exists():
        print(f"Error: Data directory not found: {data_root}")
        sys.exit(1)

    all_images = list(data_root.glob("**/*.png"))
    
    if not csv_path.exists():
        print(f"Error: Metadata file not found: {csv_path}")
        sys.exit(1)

    print(f"Loading metadata from {csv_path}...")
    train_meta = pd.read_csv(csv_path)
    meta_map = dict(zip(train_meta['id'].astype(str), train_meta['sig_len']))

    data_list = []
    print("Indexing data...")
    for img_path in tqdm(all_images):
        sample_id = img_path.stem
        if TARGET_SUFFIX and not sample_id.endswith(TARGET_SUFFIX):
            continue
        
        record_id = sample_id.split('-')[0]
        if record_id not in meta_map:
            continue
        
        data_list.append({
            'id': sample_id,
            'filepath': str(img_path),
            'number_of_rows': meta_map[record_id]
        })

    valid_df = pd.DataFrame(data_list)
    if NUM_SAMPLES:
        valid_df = valid_df.head(NUM_SAMPLES)
        print(f"Debug Mode: Processing first {NUM_SAMPLES} samples.")
    
    print(f"Total images to process: {len(valid_df)}")

    # --- 2. モデルの読み込み ---
    print("Loading models...")
    
    s0_net = Stage0Net(pretrained=False)
    s0_net = load_net_s0(s0_net, cfg.STAGE0_WEIGHT).to(device).eval()

    s1_net = Stage1Net(pretrained=False)
    s1_net = load_net_s1(s1_net, cfg.STAGE1_WEIGHT).to(device).eval()

    s2_net = Net3(pretrained=False).to(device)
    st = torch.load(cfg.STAGE2_WEIGHT, map_location="cpu")
    if "state_dict" in st: 
        st = st["state_dict"]
    s2_net.load_state_dict(st, strict=False)
    s2_net.eval()

    resize_transform = T.Resize((1696, 4352), interpolation=T.InterpolationMode.BILINEAR)
    
    # --- 3. 画像解析とデータ生成ループ ---
    print("Starting processing pipeline (Stage 0 -> 1 -> 2)...")
    
    success_count = 0
    error_count = 0
    
    for idx, row in tqdm(valid_df.iterrows(), total=len(valid_df)):
        sample_id = row['id']
        input_path = row['filepath']
        target_len = int(row['number_of_rows'])
        output_npy_path = out_dir / f'{sample_id}.npy'

        try:
            # ----------------------------------------------------
            # 【処理1】画像の読み込みとStage 0 (回転・位置合わせ)
            # ----------------------------------------------------
            img_raw = cv2.imread(input_path, cv2.IMREAD_COLOR)
            if img_raw is None: 
                continue
            
            img_rgb = cv2.cvtColor(img_raw, cv2.COLOR_BGR2RGB)
            img_s0_in = change_color(img_rgb)
            batch_s0 = image_to_batch(img_s0_in)
            batch_s0 = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch_s0.items()}

            use_amp = device.startswith("cuda")
            with torch.no_grad(), torch.amp.autocast(device.split(":")[0], dtype=torch.float16, enabled=use_amp):
                out_s0 = s0_net(batch_s0)

            rotated, keypoint = s0_predict(img_rgb, batch_s0, out_s0)
            if rotated is None:
                raise ValueError("Stage 0 failed")
            normalised, _, _ = normalise_by_homography(rotated, keypoint)

            # ----------------------------------------------------
            # 【処理2】Stage 1 (領域切り出し)
            # ----------------------------------------------------
            batch_s1 = {'image': torch.from_numpy(np.ascontiguousarray(normalised.transpose(2, 0, 1))).unsqueeze(0).to(device).float()}

            with torch.no_grad(), torch.amp.autocast(device.split(":")[0], dtype=torch.float16, enabled=use_amp):
                out_s1 = s1_net(batch_s1)

            grid_xy, _ = s1_predict(normalised, batch_s1, out_s1)
            rectified = rectify_image(normalised, grid_xy)

            # ----------------------------------------------------
            # 【処理3】Stage 2 (波形セグメンテーション)
            # ----------------------------------------------------
            # 推論（PhysioPipeline.run_stage2）と同じく、幅 X1 // 2 を切り出して resize_transform で2倍にする
            img_s2_in = rectified[cfg.Y0:cfg.Y1, cfg.X0:cfg.X1 // 2] / 255.0

            batch_s2 = resize_transform(torch.from_numpy(np.ascontiguousarray(img_s2_in.transpose(2, 0, 1))).unsqueeze(0)).float().to(device)

            with torch.no_grad(), torch.amp.autocast(device.split(":")[0], dtype=torch.float16, enabled=use_amp):
                out_s2 = s2_net(batch_s2)

            pixel = torch.sigmoid(out_s2).float().data.cpu().numpy()[0]

            # ----------------------------------------------------
            # 【処理4】学習用データ(波形、予測確率、時間軸、誘導ID)の構築と保存
            # ----------------------------------------------------
            heatmap_crop = pixel[..., cfg.T0:cfg.T1]
            max_probs = np.max(heatmap_crop, axis=1)
            conf_list = []
            for ch in range(4):
                r = cv2.resize(max_probs[ch].reshape(1, -1), (target_len, 1), interpolation=cv2.INTER_LINEAR).flatten()
                conf_list.append(r)
            conf_array = np.array(conf_list)

            series_px = pixel_to_series(pixel[..., cfg.T0:cfg.T1], cfg.ZERO_MV, target_len)
            series = (np.array(cfg.ZERO_MV).reshape(4, 1) - series_px) / cfg.MV_TO_PIXEL
            
            for i in range(4):
                series[i] = savgol_filter(series[i], window_length=7, polyorder=2)

            global_time = np.linspace(0, 1, target_len).reshape(1, -1)
            lead_ids = generate_lead_ids(target_len)
            
            final_data = select_lead_ii(np.vstack([series, conf_array, global_time, lead_ids]))
            np.save(str(output_npy_path), final_data)
            success_count += 1

        except Exception as e:
            error_count += 1
            print(f"[ERROR] Failed to process {sample_id}: {e}")

    print(f"  Success: {success_count}, Errors: {error_count}, Total: {len(valid_df)}")

if __name__ == "__main__":
    main()