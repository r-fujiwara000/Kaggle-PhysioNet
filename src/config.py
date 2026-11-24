"""
プロジェクト全体で共通使用するディレクトリパス、学習済みモデルの重み、推論パラメータ、および信号処理用定数の定義。
"""
import os

# ==========================================
# ディレクトリパスの定義
# ==========================================
# 作業用データのルートディレクトリ
WORK_DIR = "data"
# 学習済みモデルの重み格納ディレクトリ
WEIGHTS_DIR = "weights"
# 外部ライブラリのパス
LIBS_DIR = "libs"

# ==========================================
# モデル設定および学習済み重みのパス
# ==========================================
# 画像種別分類モデルのネットワーク名と出力クラス数
CLS_MODEL_NAME = "efficientnet_b2"
CLS_NUM_CLASSES = 12
# 画像種別分類モデルの学習済み重みのパス
CLS_CKPT_PATH = os.path.join(WEIGHTS_DIR, "classifier.pth")

# ベースライン推論用モデル（Stage0〜2）の学習済み重みのパス
STAGE0_WEIGHT = os.path.join(WEIGHTS_DIR, "stage0.pth")
STAGE1_WEIGHT = os.path.join(WEIGHTS_DIR, "stage1.pth")
STAGE2_WEIGHT = os.path.join(WEIGHTS_DIR, "stage2.pth")

# 波形補完モデル（Group A）の交差検証ごとの重みのパス
MODEL_A_PATHS = [
    "weights/model_a/best_fold0.pth",
    "weights/model_a/best_fold1.pth",
    "weights/model_a/best_fold2.pth",
    "weights/model_a/best_fold3.pth",
    "weights/model_a/best_fold4.pth",
]

# 波形補完モデル（Group B）の交差検証ごとの重みのパス
MODEL_B_PATHS = [
    "weights/model_b/best_fold0.pth",
    "weights/model_b/best_fold1.pth",
    "weights/model_b/best_fold2.pth",
    "weights/model_b/best_fold3.pth",
    "weights/model_b/best_fold4.pth",
]

# ==========================================
# アンサンブル推論および後処理のパラメータ
# ==========================================
# アンサンブル合成時の各モデルグループの重み付け係数
WEIGHT_A = 0.5  
WEIGHT_B = 0.5  

# 波形補完モデルに入力する波形の固定長
RESNET_TARGET_LEN = 5000  
# 前処理済み画像を採用するための品質改善率の閾値
STAGE1_SELECTOR_MARGIN = 1.02  

# 縦ズレ補正の基準とする予測確率の閾値
ALIGN_THRESHOLD = 0.9
# 縦ズレ補正を適用するための高信頼度領域の割合の閾値
ALIGN_RATIO_THRESHOLD = 0.9

# ==========================================
# 信号処理および座標変換用の定数
# ==========================================
# 各段（4行分）における0mV（基準線）のY座標ピクセル位置
ZERO_MV = [703.5, 987.5, 1271.5, 1531.5]
# 1mVあたりのピクセル数（変換係数）
MV_TO_PIXEL = 78.8

# 波形領域の時間軸（X座標）の開始および終了ピクセル
T0 = 235
T1 = 4161

# 画像の切り出し範囲の開始および終了座標
X0 = 0
X1 = 4352
Y0 = 0
Y1 = 1696

# 提出形式に合わせた12誘導波形の並び順
LEADS_ORDER = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

# ==========================================
# データ拡張（Augmentation）用のディレクトリパス
# ==========================================
AUG_INPUT_DIRS = [
    "data/generated_train_data",
    "data/ptbxl_train_data"
]
AUG_BASE_SAVE_DIR = "data/augmented_train_data"

# ==========================================
# データ生成用のディレクトリパス
# ==========================================
TRAIN_DATA_ROOT_DIR = "data/train"
TRAIN_CSV_PATH = "data/train.csv"
GEN_TRAIN_DATA_DIR = "data/generated_train_data"

# ==========================================
# 外部データセット（PTB-XL）処理用のディレクトリパス
# ==========================================
PTB_XL_ROOT_DIR = "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
PTBXL_OUTPUT_NPY_DIR = "data/ptbxl_train_data"
PTBXL_OUTPUT_CSV_DIR = "data/ptbxl_csvs"