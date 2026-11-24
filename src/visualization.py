import cv2
import numpy as np
import matplotlib.pyplot as plt
from src.config import T0, T1, ZERO_MV, MV_TO_PIXEL
my_dpi = 100

def save_visualization(sample_id, rectified_image, pred_12_lead, output_dir, suffix="_vis"):
    """
    補正済みの心電図画像に、推論した12誘導波形を重ね合わせて保存する。
    推論時の解像度と実際の画像サイズの比率から座標と電圧スケールを補正し、波形位置を正確に合わせる。
    12誘導を4つの時間区間に分割して配置し、最下段にII誘導をリズム波形として全体に描画する。
    """
    PIPELINE_X1 = 2176
    PIPELINE_Y1 = 1696
    MODEL_W = 4352

    h_orig, w_orig = rectified_image.shape[:2]
    vis_img = rectified_image[
        0 : min(PIPELINE_Y1, h_orig),
        0 : min(PIPELINE_X1, w_orig)
    ]
    fig_h, fig_w = vis_img.shape[:2]

    scale_y = fig_h / PIPELINE_Y1

    num_points = pred_12_lead.shape[1]
    chunk_size = num_points // 4

    t0_scaled = T0 / MODEL_W * fig_w
    t1_scaled = T1 / MODEL_W * fig_w
    x_per_chunk = (t1_scaled - t0_scaled) / 4.0

    fig = plt.figure(figsize=(fig_w / my_dpi, fig_h / my_dpi), dpi=my_dpi)
    ax = plt.axes([0, 0, 1, 1])
    ax.imshow(vis_img, aspect="auto", extent=[0, fig_w, fig_h, 0])

    colors = ["red", "blue", "green", "orange"] * 3
    threshold = 1e-4

    zero_mv_scaled = [y * scale_y for y in ZERO_MV]
    mv_to_px_scaled = MV_TO_PIXEL * scale_y

    for lead_idx in range(12):
        if lead_idx in [0, 3, 6, 9]:    row_idx = 0
        elif lead_idx in [1, 4, 7, 10]: row_idx = 1
        elif lead_idx in [2, 5, 8, 11]: row_idx = 2
        else: continue

        if lead_idx in [0, 1, 2]:     segment = 0
        elif lead_idx in [3, 4, 5]:   segment = 1
        elif lead_idx in [6, 7, 8]:   segment = 2
        elif lead_idx in [9, 10, 11]: segment = 3

        start_idx = segment * chunk_size
        end_idx   = start_idx + chunk_size
        y_data = pred_12_lead[lead_idx, start_idx:end_idx].copy()
        y_data[np.abs(y_data) < threshold] = np.nan

        x_start  = t0_scaled + segment * x_per_chunk
        x_end    = x_start + x_per_chunk
        x_coords = np.linspace(x_start, x_end, len(y_data))

        y_coords = zero_mv_scaled[row_idx] - (y_data * mv_to_px_scaled)

        ax.plot(x_coords, y_coords, color=colors[lead_idx], linewidth=1.5, alpha=0.8)

    rhythm_lead_idx = 1
    y_rhythm = pred_12_lead[rhythm_lead_idx].copy()
    y_rhythm[np.abs(y_rhythm) < threshold] = np.nan
    x_coords_rhythm = np.linspace(t0_scaled, t1_scaled, num_points)
    y_coords_rhythm = zero_mv_scaled[3] - (y_rhythm * mv_to_px_scaled)
    ax.plot(x_coords_rhythm, y_coords_rhythm, color="purple", linewidth=1.5, alpha=0.8)

    ax.set_xlim(0, fig_w)
    ax.set_ylim(fig_h, 0)
    ax.axis("off")

    save_path = output_dir / f"{sample_id}{suffix}.png"
    plt.savefig(str(save_path), dpi=my_dpi)
    plt.close()