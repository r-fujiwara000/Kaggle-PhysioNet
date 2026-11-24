import numpy as np
import random
from scipy.signal import resample

def select_lead_ii(stage2_out):
    """重複する第II誘導を時刻ごとの最大信頼度で選択する。入力は変更しない。"""
    data = np.nan_to_num(np.asarray(stage2_out), nan=0.0, posinf=0.0, neginf=0.0).copy()
    if data.ndim != 2 or data.shape[0] != 13 or data.shape[1] == 0:
        raise ValueError("stage2_out must have shape (13, length), length > 0")
    data[4:8] = np.clip(data[4:8], 0.0, 1.0)
    length = data.shape[1]
    best_signal = np.zeros(length, dtype=np.float32)
    best_conf = np.zeros(length, dtype=np.float32)
    for row in range(4):
        mask = data[9 + row] == 1
        better = mask & (data[4 + row] > best_conf)
        best_signal[better] = data[row, better]
        best_conf[better] = data[4 + row, better]
    for row in range(4):
        mask = data[9 + row] == 1
        data[row, mask] = best_signal[mask]
        data[4 + row, mask] = best_conf[mask]
    return data


def reconstruct_12lead(stage2_out, length):
    """第II誘導を選択し、信頼度の2乗で12誘導へ再構築する共通処理。"""
    data = select_lead_ii(stage2_out)
    if data.shape[1] != length:
        raise ValueError("stage2_out length does not match length")
    sig_sum = np.zeros((12, length), dtype=np.float32)
    conf_sum = np.zeros((12, length), dtype=np.float32) + 1e-6
    conf_max = np.zeros((12, length), dtype=np.float32)
    for row in range(4):
        for uid in np.unique(data[9 + row]):
            if 0 <= uid <= 11:
                lead = int(uid)
                mask = data[9 + row] == uid
                confidence = data[4 + row, mask]
                weight = confidence ** 2
                sig_sum[lead, mask] += data[row, mask] * weight
                conf_sum[lead, mask] += weight
                conf_max[lead, mask] = np.maximum(conf_max[lead, mask], confidence)
    return sig_sum / conf_sum, conf_max


def make_completion_input(stage2_out, target_len):
    """学習・推論に共通の、波形12chと信頼度12chの入力を作る。"""
    if target_len <= 0:
        raise ValueError("target_len must be positive")
    signal, confidence = reconstruct_12lead(stage2_out, stage2_out.shape[1])
    if signal.shape[1] != target_len:
        signal = resample(signal, target_len, axis=1)
        confidence = resample(confidence, target_len, axis=1)
    return np.concatenate([signal, confidence], axis=0).astype(np.float32)


def resample_targets_with_mask(values, target_len):
    """
    正解の有限値だけを使って線形補間する。欠損区間をまたいで補間しない。
    マスクが0の出力値は格納上0とするが、損失には含めない。
    """
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] == 0 or target_len <= 0:
        raise ValueError("Expected nonempty (channels, length) and positive target_len")
    source_len = values.shape[1]
    valid = np.isfinite(values)
    filled = np.where(valid, values, 0.0)
    if source_len == target_len:
        return filled, valid.astype(np.float32)
    positions = np.minimum(np.arange(target_len) * source_len / target_len, source_len - 1)
    lower = np.floor(positions).astype(np.int64)
    upper = np.minimum(lower + 1, source_len - 1)
    fraction = (positions - lower).astype(np.float32)
    mask = valid[:, lower] & (valid[:, upper] | (fraction == 0))
    target = filled[:, lower] * (1 - fraction) + filled[:, upper] * fraction
    return np.where(mask, target, 0.0).astype(np.float32), mask.astype(np.float32)


def generate_lead_ids(length):
    """
    心電図の12誘導の配置ルールに基づき、指定された時間長の誘導識別番号配列を生成する。
    # 行0: I -> aVR -> V1 -> V4
    # 行1: II -> aVL -> V2 -> V5
    # 行2: III -> aVF -> V3 -> V6
    # 行3: リズムストリップ（Lead II, index=1）を全時間に渡って配置
    """
    ids = np.zeros((4, length), dtype=np.float32)
    chunk = length // 4
    
    ids[0, 0:chunk] = 0; ids[0, chunk:2*chunk] = 3; ids[0, 2*chunk:3*chunk] = 6; ids[0, 3*chunk:] = 9
    ids[1, 0:chunk] = 1; ids[1, chunk:2*chunk] = 4; ids[1, 2*chunk:3*chunk] = 7; ids[1, 3*chunk:] = 10
    ids[2, 0:chunk] = 2; ids[2, chunk:2*chunk] = 5; ids[2, 2*chunk:3*chunk] = 8; ids[2, 3*chunk:] = 11
    ids[3, :] = 1 
    
    return ids

def create_input_npy(signal_12ch, length):
    """
    12チャンネルの信号配列から、モデル入力形式に合わせた13行のデータ配列（波形、予測確率、時間軸、誘導ID）を構築する。
    """
    output = np.zeros((13, length), dtype=np.float32)
    lead_ids = generate_lead_ids(length)
    output[9:13, :] = lead_ids
    
    for row_idx in range(4):
        current_ids = lead_ids[row_idx]
        unique_ids = np.unique(current_ids)
        for uid in unique_ids:
            uid = int(uid)
            mask = (current_ids == uid)
            output[row_idx, mask] = signal_12ch[mask, uid]
            
    confidence_noise = np.random.uniform(low=0.98, high=1.0, size=(4, length))
    output[4:8, :] = confidence_noise
    output[8, :] = np.linspace(0, 1, length)
    
    return output

def augment_waveforms(data, n_masks_range=(1, 2), mask_pct_range=(0.02, 0.08), noise_std=0.01, min_seg_len=50):
    """
    波形データに対してランダムな区間を正規分布ノイズで置換し、欠損状態をシミュレーションするデータ拡張処理。
    """
    augmented = data.copy()
    rows, cols = data.shape
    
    if rows > 9:
        row9 = data[9]
        change_indices = np.where(np.diff(row9) != 0)[0] + 1
        segment_boundaries = np.concatenate(([0], change_indices, [cols]))
    else:
        segment_boundaries = np.array([0, cols])
    
    for i in range(len(segment_boundaries) - 1):
        start = segment_boundaries[i]
        end = segment_boundaries[i+1]
        seg_len = end - start
        
        if seg_len < min_seg_len:
            continue
            
        for feat_idx in range(4):
            conf_idx = feat_idx + 4
            n_masks = random.randint(n_masks_range[0], n_masks_range[1])
            
            for _ in range(n_masks):
                pct = random.uniform(mask_pct_range[0], mask_pct_range[1])
                mask_len = int(seg_len * pct)
                mask_len = max(1, mask_len)
                
                if seg_len > mask_len:
                    rel_start = random.randint(0, seg_len - mask_len)
                    mask_start = start + rel_start
                    mask_end = mask_start + mask_len
                    
                    noise_feat = np.random.normal(0, noise_std, mask_len)
                    noise_conf = np.random.normal(0, noise_std, mask_len)
                    
                    augmented[feat_idx, mask_start:mask_end] = noise_feat
                    augmented[conf_idx, mask_start:mask_end] = noise_conf
                    
    return augmented