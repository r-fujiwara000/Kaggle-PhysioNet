# Based on "PhysioNet - ECG - streamlined inference" by tonylica (Apache License 2.0); modified.
import torch
import torch.nn.functional as F
import timm
import cv2
import numpy as np
from src.config import CLS_MODEL_NAME, CLS_NUM_CLASSES, CLS_CKPT_PATH

def build_classifier(device="cuda"):
    """
    画像の種別を判定するための分類モデルを構築し、学習済みの重みを読み込む。
    """
    m = timm.create_model(CLS_MODEL_NAME, pretrained=False, num_classes=CLS_NUM_CLASSES)
    st = torch.load(CLS_CKPT_PATH, map_location="cpu")
    if isinstance(st, dict) and "state_dict" in st: st = st["state_dict"]
    st2 = {k.replace("module.",""): v for k, v in st.items()}
    m.load_state_dict(st2, strict=False)
    return m.to(device).eval()

def cls_preprocess_bgr(img_bgr):
    """
    分類モデルに入力するため、画像の寸法を変更し、数値を正規化する。
    """
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)/255.0
    mean = np.array([0.485,0.456,0.406], np.float32); std = np.array([0.229,0.224,0.225], np.float32)
    img = (img - mean) / std
    return torch.from_numpy(img).permute(2,0,1).unsqueeze(0)

@torch.no_grad()
def predict_source_suffix(model, img_bgr, device="cuda"):
    """
    分類モデルを用いて、入力された画像の種別に応じた識別番号を予測する。
    """
    x = cls_preprocess_bgr(img_bgr).to(device)
    p = F.softmax(model(x), dim=1)[0]
    cls = int(torch.argmax(p).item())
    return f"{cls+1:04d}"