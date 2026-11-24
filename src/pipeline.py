# Based on "PhysioNet - ECG - streamlined inference" by tonylica (Apache License 2.0); modified.
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from scipy.signal import savgol_filter

from src.config import (
    WEIGHT_A, WEIGHT_B, RESNET_TARGET_LEN,
    X0, X1, Y0, Y1, ZERO_MV, MV_TO_PIXEL, T0, T1,
    STAGE1_SELECTOR_MARGIN
)
from src.image_preprocessing import change_color, preprocess_by_source, stage1_quality
from src.classifier import predict_source_suffix
from src.signal_utils import generate_lead_ids, select_lead_ii, make_completion_input
from src.models.segmentation import Net3
from src.models.resnet import AttentionResNetUNet, BasicUNet

# Stage0〜2 のコード（hengck23 氏の公開物）は同梱していない。libs/ に別途配置する。
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "libs"))

import stage0_common as s0c
import stage1_common as s1c
import stage2_common as s2c
from stage0_model import Net as Stage0Net
from stage1_model import Net as Stage1Net

class PhysioPipeline:
    """
    Stage 0〜2の画像解析と、2系統の1次元U-Netによる波形補完を行うクラス。
    """
    def __init__(self, device="cuda:0"):
        """
        パイプラインで使用するデバイス、モデルの格納変数、および画像クロップや信号変換に必要な定数パラメータを定義する。
        """
        self.device = device
        self.stage0_net = self.stage1_net = self.stage2_net = None
        self.models_a = []
        self.models_b = []
        self.x0, self.x1 = X0, X1 // 2
        self.y0, self.y1 = Y0, Y1
        self.zero_mv = ZERO_MV
        self.mv_to_pixel = MV_TO_PIXEL
        self.t0, self.t1 = T0, T1
        self.resize = T.Resize((Y1, X1), interpolation=T.InterpolationMode.BILINEAR)
        self.resnet_target_len = RESNET_TARGET_LEN

    def load_models(self, stage0_w, stage1_w, stage2_w, model_a_paths, model_b_paths):
        """
        Stage0-2およびアンサンブル推論用(Group A, B)の全モデル重みを読み込む。
        """
        for p in [stage0_w, stage1_w, stage2_w] + model_a_paths + model_b_paths:
            if not os.path.exists(p): raise FileNotFoundError(f"Path not found: {p}")

        self.stage0_net = s0c.load_net(Stage0Net(pretrained=False), stage0_w).to(self.device).eval()
        self.stage1_net = s1c.load_net(Stage1Net(pretrained=False), stage1_w).to(self.device).eval()
        
        self.stage2_net = Net3(pretrained=False).to(self.device).eval()
        st = torch.load(stage2_w, map_location="cpu")
        if isinstance(st, dict) and "state_dict" in st: st = st["state_dict"]
        self.stage2_net.load_state_dict(st, strict=True)
        
        print(f"Loading {len(model_a_paths)} Group A (Attention) models...")
        self.models_a = []
        for w in model_a_paths:
            m = AttentionResNetUNet().to(self.device).eval()
            state_dict = torch.load(w, map_location=self.device)
            new_state_dict = {}
            for k, v in state_dict.items():
                new_key = k.replace("_orig_mod.", "")
                new_state_dict[new_key] = v
            m.load_state_dict(new_state_dict)
            self.models_a.append(m)
            
        print(f"Loading {len(model_b_paths)} Group B (Basic) models...")
        self.models_b = []
        for w in model_b_paths:
            m = BasicUNet().to(self.device).eval()
            m.load_state_dict(torch.load(w, map_location=self.device))
            self.models_b.append(m)
            
        total_models = 3 + len(self.models_a) + len(self.models_b)
        print(f"All {total_models} models loaded successfully "
            f"(Stage0-2: 3, Group A: {len(self.models_a)}, Group B: {len(self.models_b)})")

    def run_stage0(self, img_bgr):
        """
        入力画像から心電図のコーナーを検出し、正面から見た画像のように補正する。
        """
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_for_model = change_color(img_rgb)
        batch = s0c.image_to_batch(img_for_model)
        with torch.no_grad(), torch.amp.autocast(self.device.split(":")[0], dtype=torch.float32):
            output = self.stage0_net(batch)
        rotated, keypoint = s0c.output_to_predict(img_rgb, batch, output)
        normalised, _, _ = s0c.normalise_by_homography(rotated, keypoint)
        return normalised

    def run_stage1(self, stage0_img_rgb):
        """
        補正された画像から信号線を読み取り、不要な余白を切り落とす。
        """
        image = stage0_img_rgb
        batch = {'image': torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(0)}
        with torch.no_grad(), torch.amp.autocast(self.device.split(":")[0], dtype=torch.float32):
            output = self.stage1_net(batch)
        gridpoint_xy, _ = s1c.output_to_predict(image, batch, output)
        rectified = s1c.rectify_image(image, gridpoint_xy)
        return rectified
    
    def get_best_stage1_output(self, img_raw, cls_model):
        """
        元の画像と前処理を施した画像の両方でStage1まで推論を行い、
        品質スコア（stage1_quality）の高い方を採用する。
        """
        pred_src = predict_source_suffix(cls_model, img_raw, device=self.device)
        img_pp = preprocess_by_source(img_raw.copy(), pred_src)
    
        s1_raw = self.run_stage1(self.run_stage0(img_raw))
        q_raw  = stage1_quality(s1_raw)

        s1_pp  = self.run_stage1(self.run_stage0(img_pp))
        q_pp   = stage1_quality(s1_pp)

        s1_best = s1_pp if q_pp > q_raw * STAGE1_SELECTOR_MARGIN else s1_raw
    
        return s1_best

    def run_stage2(self, stage1_img_rgb, length):
        """
        切り出された画像から波形ヒートマップを生成し、実際の電圧値(mV)と予測確率を持つ数値データ配列に変換する。
        """
        img = stage1_img_rgb[self.y0:self.y1, self.x0:self.x1] / 255.0
        batch = self.resize(torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).unsqueeze(0)).float().to(self.device)
        with torch.no_grad(), torch.amp.autocast(self.device.split(":")[0], dtype=torch.float32):
            output = self.stage2_net(batch)
        pixel = torch.sigmoid(output).float().cpu().numpy()[0]
        
        heatmap_crop = pixel[..., self.t0:self.t1]
        max_probs = np.max(heatmap_crop, axis=1) 
        conf_list = []
        for ch in range(4):
            r = cv2.resize(max_probs[ch].reshape(1, -1), (length, 1), interpolation=cv2.INTER_LINEAR).flatten()
            conf_list.append(r)
        conf_array = np.array(conf_list)

        series_in_pixel = s2c.pixel_to_series(pixel[..., self.t0:self.t1], self.zero_mv, length)
        series = (np.array(self.zero_mv).reshape(4, 1) - series_in_pixel) / self.mv_to_pixel
        for i in range(4):
            series[i] = savgol_filter(series[i], window_length=7, polyorder=2)
            
        global_time = np.linspace(0, 1, length).reshape(1, -1)
        lead_ids = generate_lead_ids(length)

        return select_lead_ii(np.vstack([series, conf_array, global_time, lead_ids]))

    def run_resnet_ensemble(self, stage2_out, original_len):
        """
        Stage2出力波形を元に、Group AとGroup Bの全モデルで推論を行い、指定の重み付けでアンサンブル結果を算出する。
        """
        if stage2_out.shape[1] != original_len:
            raise ValueError("stage2_out length does not match original_len")
        input_np = make_completion_input(stage2_out, self.resnet_target_len)
        input_tensor = torch.from_numpy(input_np).float().unsqueeze(0).to(self.device)
        
        outputs_a = []
        outputs_b = []
        
        with torch.no_grad():
            for m in self.models_a: outputs_a.append(m(input_tensor))
            for m in self.models_b: outputs_b.append(m(input_tensor))
            
        avg_a = torch.mean(torch.stack(outputs_a), dim=0) if outputs_a else None
        avg_b = torch.mean(torch.stack(outputs_b), dim=0) if outputs_b else None
        
        if avg_a is not None and avg_b is not None:
            weight_sum = WEIGHT_A + WEIGHT_B
            final_out = (avg_a * WEIGHT_A + avg_b * WEIGHT_B) / weight_sum
        elif avg_a is not None:
            final_out = avg_a
        elif avg_b is not None:
            final_out = avg_b
        else:
            return np.zeros((12, original_len), dtype=np.float32)
        
        output_resized = F.interpolate(final_out, size=original_len, mode='linear', align_corners=False)
        return output_resized[0].cpu().numpy()