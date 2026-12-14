# PhysioNet - Digitization of ECG Images

**銅メダル / 89位 (1424チーム中・上位6.3%) — ソロ参加**

紙に印刷された心電図画像から、12種類の波形（12誘導）の数値データ（mV）を復元するタスク。
Kaggle コンペ [PhysioNet - Digitization of ECG Images](https://www.kaggle.com/competitions/physionet-ecg-image-digitization)。

[公開ベースライン](https://www.kaggle.com/code/tonylica/physionet-ecg-streamlined-inference)のセグメンテーションモデルが出す**予測確率を、読み取りの「信頼度」として使い、
信頼度の低い区間を補完するモデル（1D U-Net）を作った**。
汚れなどで画像から波形が読み取れなかった区間を、心拍ごとのくり返しと、誘導どうしの関係を手がかりに復元する。

| 手法 | Public | Private |
|---|---|---|
| ベースラインのみ | 18.218 | 18.083 |
| **＋ 本リポジトリの改善** | **18.333** | **18.335** |

評価指標はSNR（dB、大きいほど正確）。
改善幅は、Private（最終順位の評価対象）で +0.252 dB、Public で +0.115 dB。
ベースラインのみの Private は、銅メダルの下限（18.176）に届かない。

---

## 取り組んだ課題

紙の記録には、汚れや照明ムラのせいで、人の目でも波形を読み取れない区間がある。
そこで、**同じ画像の読めている部分（ほかの誘導や、同じ誘導の前後の波形）を手がかりに、読み取れない区間を補完する**ことに取り組んだ。

図は、[競技の学習用画像](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/data)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）に、推定した波形を色の線で重ねたもの（いずれも一部を切り出し）。
効果が分かりやすい2例を選んだ。

まず、左上の第I誘導（赤）が汚れで読めなくなっている症例。肢誘導の拡大で比較する。

<table>
<tr><th width="50%">補完前（肢誘導）</th><th width="50%">補完後（肢誘導）</th></tr>
<tr>
<td><img src="assets/images/1734729516-0012_stage2_limb.png"></td>
<td><img src="assets/images/1734729516-0012_final_limb.png"></td>
</tr>
</table>

<details>
<summary>全体図を表示</summary>
<table>
<tr><th width="50%">補完前</th><th width="50%">補完後</th></tr>
<tr>
<td><img src="assets/images/1734729516-0012_stage2.png"></td>
<td><img src="assets/images/1734729516-0012_final.png"></td>
</tr>
</table>
</details>

第I・第II・第III誘導の間には「第II誘導 ＝ 第I誘導 ＋ 第III誘導」という関係があり、3つのうち2つが読み取れれば残りの1つは計算で求めることができる。
補完モデルにはこの式を組み込まず、12誘導をまとめて入力に取ることで、誘導どうしの関係を学習できるようにした。
図では、補完前に平らだった第I誘導の2拍目が、第II・第III誘導の拍と同じ位置に現れている。

正解波形と比べると、真下に並ぶ第II・第III誘導が読めている前半は復元できている。
中央付近では参照元の第III誘導も劣化しており、復元精度が落ちている。
**参照可能な情報が画像内に残っているかどうかが、復元の限界を決める。**

次は、右下の V5・V6 が濃い汚れに覆われた症例。胸部誘導の拡大で比較する。

<table>
<tr><th width="50%">補完前（V4〜V6）</th><th width="50%">補完後（V4〜V6）</th></tr>
<tr>
<td><img src="assets/images/1555455483-0012_stage2_chest.png"></td>
<td><img src="assets/images/1555455483-0012_final_chest.png"></td>
</tr>
</table>

<details>
<summary>全体図を表示</summary>
<table>
<tr><th width="50%">補完前</th><th width="50%">補完後</th></tr>
<tr>
<td><img src="assets/images/1555455483-0012_stage2.png"></td>
<td><img src="assets/images/1555455483-0012_final.png"></td>
</tr>
</table>
</details>

胸部誘導には、上の例の肢誘導のような関係式がない。
それでも、心拍ごとのくり返しや、ほかの誘導の拍のタイミングを手がかりに、ある程度は復元できる。
図では、V6 の欠けていた拍が V4・V5 の拍と同じ位置に現れ、V5 の平らだった部分にも波形が戻っていることが確認できる。

---

## 加えた変更

ベースラインは[公開ノートブック](https://www.kaggle.com/code/tonylica/physionet-ecg-streamlined-inference)（Apache 2.0）。
画像の歪み補正から波形のセグメンテーションまでを担う。

**1. 信頼度の抽出** — ベースラインは、ヒートマップの確率を、波形の位置を決める（`argmax`）のと欠損の判定に使うだけで、値そのものは後段に渡していなかった。各時刻の最大確率を信頼度として保持するよう変更した。以降の処理はすべてこの信頼度を軸にしている。

**2. 第II誘導の重複活用** — 標準的な12誘導レイアウトでは第II誘導だけが2箇所に印刷される。両者の信頼度を時刻ごとに比較し、高い方を採用する。

**3. 信頼度による重み付き再構築** — 12誘導の配列へ組み直す際、信頼度の2乗を重みとした加重平均を用いる。

**4. 波形補完モデル** — 波形12chと信頼度12chを結合した24chの1次元系列を入力とし、12誘導を出力する1D U-Net を学習。Self-Attention を持つ系統と、単純な畳み込みのみの系統の2種類を用意し、5-fold で計10モデルをアンサンブルする。出力は入力への残差とし、読めている区間の保持を狙った。学習には競技データに加え、外部データセット [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) を使用。

**5. 基線オフセット補正とブレンド** — 補完出力は基準線が上下にずれることがあるため、高信頼度区間での差分の中央値で高さを揃えてから合成する。合成は信頼度の2乗を重みとし、読めている箇所はベースライン出力を優先する。

```
final = stage2 × conf² + completed × (1 − conf²)
```

---

## セットアップ

<details>
<summary>実行手順を表示</summary>

```bash
git clone https://github.com/r-fujiwara000/Kaggle-PhysioNet.git
cd Kaggle-PhysioNet
pip install -r requirements.txt
```

PyTorch 2.6（CUDA 12.4）で動作確認。
データ（`data/`）、ベースラインの重み（`weights/`）、Stage0〜2 のコード（`libs/`）は別途配置が必要。
`libs/` には、配布元の Stage0〜2 の `*_common.py`・`*_model.py` 計6ファイルと `640106434-0001.gridpoint_xy.npy` を置く（`stage2_common.py` は kami1976 氏の修正版）。
学習には、競技データの正解 `data/train/{id}/{id}.csv` を `data/train_csvs/` にまとめて置く必要がある。
学習した重みは `weights/train_model/` 以下に保存されるので、推論の前に `weights/model_a/` と `weights/model_b/` に置く必要がある。

```bash
# 学習データの生成 → 外部データ変換 → データ拡張
python scripts/generate_train_data.py
python scripts/prepare_ptbxl_data.py
python scripts/augment_data.py

# 補完モデルの学習
python scripts/train_model_a.py
python scripts/train_model_b.py

# 推論・提出ファイルの生成
python inference.py

# 推論結果の可視化
python scripts/run_visualization.py
```

</details>

---

## 構成

```
├── inference.py       # 推論・提出ファイルの生成
├── src/               # 信頼度抽出・補完モデル・後処理・学習
├── scripts/           # データ生成・学習・可視化
├── tests/             # 学習データ処理のテスト
└── libs/              # Stage0〜2 のコード（hengck23 氏。同梱せず別途配置）
```

---

## 制約

評価指標のSNRは波形全体の平均的な一致度を測るもので、
臨床的に重要な区間の再現性を直接評価するものではない。

---

## クレジット・ライセンス

ベースラインの推論パイプラインは以下に基づく。`src/` の画像の前処理・画像種別の分類・Stage0〜2 の処理は、このノートブックのコードを元にしている。

- Author: [tonylica](https://www.kaggle.com/tonylica)
- Notebook: [PhysioNet - ECG - streamlined inference](https://www.kaggle.com/code/tonylica/physionet-ecg-streamlined-inference)
- License: Apache License 2.0

Stage0〜2 のコードは hengck23 氏が公開したもの（データセット [hengck23-demo-submit-physionet](https://www.kaggle.com/datasets/hengck23/hengck23-demo-submit-physionet)）。再配布の条件を確認できていないため同梱しておらず、`libs/` に置いて使う。
`stage2_common.py` のみ、kami1976 氏による修正版（データセット [hengck23-submit-physionet](https://www.kaggle.com/datasets/kami1976/hengck23-submit-physionet)、CC BY-SA 4.0）を使う。

外部データセットとして [PTB-XL (v1.0.3)](https://physionet.org/content/ptb-xl/1.0.3/) を使用。

本リポジトリのコードは [Apache License 2.0](LICENSE) の下で公開する。
