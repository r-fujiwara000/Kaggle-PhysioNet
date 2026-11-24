import pandas as pd
import numpy as np
from scipy.signal import resample

from src.config import LEADS_ORDER
from src.signal_utils import reconstruct_12lead

class ECGPostProcessor:
    """
    12誘導波形への再構築、高さズレ補正、モデル間の波形合成、および提出用データへの変換処理を定義するクラス。
    """
    def __init__(self, align_threshold=0.9, align_ratio_threshold=0.9):
        """
        波形の補正に必要な閾値、および各誘導の格納位置を定義する。
        """
        self.align_threshold = align_threshold
        self.align_ratio_threshold = align_ratio_threshold
        self.lead_slot = {
            "I": 0, "II": 0, "III": 0, 
            "aVR": 1, "aVL": 1, "aVF": 1, 
            "V1": 2, "V2": 2, "V3": 2, 
            "V4": 3, "V5": 3, "V6": 3
        }

    def align_and_blend_signals(self, s2_sig, s2_conf, resnet_out):
        """
        基準波形と補完波形の縦ズレを補正し、予測確率に基づく波形合成を行う。
        """
        resnet_aligned = resnet_out.copy()

        for i in range(12):
            valid_mask = s2_conf[i] > 0.001
            valid_count = np.sum(valid_mask)
            if valid_count == 0: continue

            high_conf_mask = s2_conf[i] > self.align_threshold
            high_conf_count = np.sum(high_conf_mask)

            if (high_conf_count / valid_count) >= self.align_ratio_threshold:
                diff = s2_sig[i][high_conf_mask] - resnet_aligned[i][high_conf_mask]
                offset = np.median(diff)
                resnet_aligned[i] += offset
                
        # 信頼度の2乗を重みとし、高信頼度の区間ほど元出力を優先して合成する
        raw_mask = np.clip(s2_conf, 0.0, 1.0)
        mask = raw_mask ** 2
        final_out = (s2_sig * mask) + (resnet_aligned * (1.0 - mask))
        
        return final_out

    def reconstruct_12lead(self, stage2_out, length):
        """
        出力データから12誘導波形の配列と信頼度の配列を再構築する。
        """
        return reconstruct_12lead(stage2_out, length)

    def make_submission_from_resnet_pred(self, base_id: str, fs: int, sig_len: int, resnet_out: np.ndarray):
        """
        12誘導波形データを提出用の形式に変換し、データ長を調整する。
        """
        rows = []
        n_short = int(fs * 2.5)
        chunk_len = sig_len // 4
        for i, lead in enumerate(LEADS_ORDER):
            val = resnet_out[i]
            if len(val) != sig_len: val = resample(val, sig_len)
            if lead == "II": val_segment = val
            else:
                slot = self.lead_slot[lead]
                start_idx = slot * chunk_len
                end_idx = start_idx + chunk_len
                val_segment = val[start_idx:end_idx]
                if len(val_segment) != n_short: val_segment = resample(val_segment, n_short)
            rows.append(pd.DataFrame({"id": [f"{base_id}_{x}_{lead}" for x in range(len(val_segment))], "value": val_segment.astype(np.float32)}))
        return pd.concat(rows, ignore_index=True)

    def finalize_and_save_submission(self, res_list, sample_submission, output_path="submission.csv"):
        """
        推論結果のリストを結合し、サンプル提出ファイルの形式に合わせてソートおよび保存する。
        """
        if not res_list:
            print("No results generated.")
            return None

        df_submission = pd.concat(res_list, ignore_index=True)

        if not sample_submission.empty:
            df_submission = df_submission.set_index("id").reindex(sample_submission["id"]).reset_index()
        
        df_submission.to_csv(output_path, index=False)
        print(f"OK {output_path}", df_submission.shape)
        
        return df_submission