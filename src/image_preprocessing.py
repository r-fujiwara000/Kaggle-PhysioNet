# Based on "PhysioNet - ECG - streamlined inference" by tonylica (Apache License 2.0); modified.
import cv2
import numpy as np

def change_color(image_rgb):
    """
    色調を変換してノイズを除去し、適応的なコントラスト強調を行って信号線の視認性を向上させる。
    """
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    v_denoised = cv2.fastNlMeansDenoising(v, h=5.46)
    std = np.std(v_denoised)
    clip_limit = max(1.0, min(3.5, 2.0 + std / 25))
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    v_enhanced = clahe.apply(v_denoised)
    hsv_enhanced = cv2.merge([h, s, v_enhanced])
    return cv2.cvtColor(hsv_enhanced, cv2.COLOR_HSV2RGB)

def clahe_luminance_bgr(img_bgr, clip=2.0, tile=8):
    """
    画像の輝度成分に対して局所的なコントラスト強調を適用し、明暗を明瞭にする。
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tile), int(tile)))
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)

def grayworld_white_balance(img_bgr):
    """
    画像全体の平均色がグレーになるよう各色成分を補正し、ホワイトバランスを調整する。
    """
    img = img_bgr.astype(np.float32)
    b, g, r = cv2.split(img)
    mb, mg, mr = b.mean(), g.mean(), r.mean()
    m = (mb + mg + mr) / 3.0
    b *= (m / (mb + 1e-6)); g *= (m / (mg + 1e-6)); r *= (m / (mr + 1e-6))
    return np.clip(cv2.merge([b, g, r]), 0, 255).astype(np.uint8)

def denoise_median(img_bgr, k=3):
    """
    周辺の画素値の中央値を用いて、画像上のごま塩ノイズを除去する。
    """
    k = int(k); k = k if k % 2 == 1 else k + 1
    return cv2.medianBlur(img_bgr, k)

def denoise_bilateral(img_bgr, d=7, sigmaColor=50, sigmaSpace=50):
    """
    エッジの輪郭を保持したまま、平坦な領域のノイズを平滑化する。
    """
    return cv2.bilateralFilter(img_bgr, d=int(d), sigmaColor=float(sigmaColor), sigmaSpace=float(sigmaSpace))

def illumination_strength(img_bgr, sigma=35):
    """
    画像の明るさのばらつきを計算し、照明ムラの強さを数値化する。
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    blur = cv2.GaussianBlur(gray, (0, 0), sigma)
    return float(np.std(blur))

def bg_correct_lab_l(img_bgr, k=81):
    """
    背景の輝度分布を推定して除去し、画像全体の明るさを均一化する。
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    k = int(k); k = k if k % 2 == 1 else k + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(l, cv2.MORPH_OPEN, kernel)
    l_corr = cv2.subtract(l, bg)
    l_corr = cv2.normalize(l_corr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([l_corr, a, b]), cv2.COLOR_LAB2BGR)

def preprocess_by_source(img_bgr, source):
    """
    画像の撮影パターンに応じて、最適な前処理フィルタを選択して適用する。
    """
    s = str(source)
    if s == "0001": return img_bgr
    if s == "0003": return clahe_luminance_bgr(grayworld_white_balance(img_bgr), clip=1.2, tile=8)
    if s == "0004": return img_bgr
    if s == "0006":
        x = denoise_bilateral(img_bgr, d=5, sigmaColor=25, sigmaSpace=25)
        return clahe_luminance_bgr(x, clip=1.2, tile=8)
    if s == "0005":
        x = img_bgr
        if illumination_strength(x, sigma=35) > 0.14: x = bg_correct_lab_l(x, k=81)
        if cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).std() < 30: x = clahe_luminance_bgr(x, clip=1.1, tile=8)
        return x
    if s == "0009":
        x = img_bgr
        if illumination_strength(x, sigma=35) > 0.14: x = bg_correct_lab_l(x, k=101)
        return denoise_median(x, k=3)
    if s == "0010":
        x = img_bgr
        if illumination_strength(x, sigma=35) > 0.14: x = bg_correct_lab_l(x, k=81)
        if cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).std() < 30: x = clahe_luminance_bgr(x, clip=1.15, tile=8)
        return x
    if s == "0011": return clahe_luminance_bgr(grayworld_white_balance(img_bgr), clip=1.2, tile=8)
    if s == "0012": return img_bgr
    return img_bgr

def stage1_quality(s1_rgb):
    """
    画像のエッジ密度と方向性に基づき、波形切り出しの品質をスコアとして算出する。
    """
    g = cv2.cvtColor(s1_rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    e = cv2.Canny(g, 50, 150)
    density = e.mean() / 255.0
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    ax = float(np.mean(np.abs(gx))); ay = float(np.mean(np.abs(gy)))
    anis = max(ax, ay) / (min(ax, ay) + 1e-6)
    return float(density * 0.7 + np.tanh(anis - 1.0) * 0.3)