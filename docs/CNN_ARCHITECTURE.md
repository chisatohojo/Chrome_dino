# 公式Chromeの画面を入力するDouble DQN

`ChromiumDinoPixels-v0` は、既存の公式Chrome環境と同じキー入力・物理・固定60 Hz・報酬・18,000ステップ上限を使う。方策入力は `uint8[4, 50, 200]` のみ。点数を含む画面全体を入力する。速度・座標・障害物・乱数などの内部情報は報酬計算、数値対照との照合、診断に使う。

```python
import gymnasium as gym
from chrome_dino import PIXEL_ENV_ID, register_env

register_env()
with gym.make(PIXEL_ENV_ID) as env:
    pixels, _ = env.reset(seed=7)
    pixels, reward, terminated, truncated, info = env.step(0)
```

## 画素取得と時系列

ChromeではネイティブCanvasを従来PNGと同じ背景色で合成する。夜は従来のネイティブ合成と同じ反転を使う。元の600×150画面の各3×3画素について、RGBの整数係数77・150・29で重み付けした9画素分を合計し、2,304で割って最近接整数に丸める。同点は切り上げる。昼夜の濃淡を保ち、デバッグ表示は合成しない。

Chrome内で1 tickの進行、画素取得、縮小を行い、状態と画素を1回のCDP応答で返す。縮小画像は連続する同値画素を16ビット長と8ビット輝度値で直列化する。圧縮前より短くならないときは単一フレームの生バイトを返す。PythonはPNGのデコードを経由せず画素を復元する。PNGとの同一性は同じ整数前処理で検査する。 [CDP Runtime](https://chromedevtools.github.io/devtools-protocol/tot/Runtime/#method-evaluate) · [Canvas画素取得](https://developer.mozilla.org/en-US/docs/Web/API/CanvasRenderingContext2D/getImageData)

画像履歴は古い順に12・8・4・0 tick前。reset直後に初期画像で履歴全体を埋める。各環境で独立に1 tickずつ追加し、行動決定と遷移を毎tick行う。衝突・上限到達の最終画像も取得する。

## 方策とReplay

| 層 | 出力形状 | パラメータ |
| --- | --- | ---: |
| Conv 1、5×5、stride 2 | 16×23×98 | 1,616 |
| Conv 2、3×3、stride 2 | 32×11×48 | 4,640 |
| Conv 3、3×3、stride 2 | 32×5×23 | 9,248 |
| 全結合 | 64 | 235,584 |
| 行動Q値 | 3 | 195 |

ゼロpaddingでConvと中間全結合にReLUを使う。バッチをfloat32に変換して255で割る。学習可能パラメータ251,283は独立の実験シードからPyTorch既定のファンイン依存初期化を行う。固定Chromeの2環境と、GPUに共有したオンラインNN・ターゲットNNで学習する。実行構成の選択理由と実測は報告書に掲載する。 [PyTorch Conv2d](https://docs.pytorch.org/docs/2.8/generated/torch.nn.Conv2d.html)

Replayの200,000個の遷移スロットごとに次画像1枚をDドライブのメモリマップへ置く。各遷移の時系列参照には論理フレームIDを使い、初期画像は独立のエピソードIDに対応する。上書き前に参照中の画像を退避し、参照が尽きた時点で解放する。終端の次画像とreset画像は別ID。衝突では価値を終端し、時間上限では終端画像を用いてブートストラップする。専用メモリマップの基礎画像は2,000,000,000バイト、履歴参照と遷移メタデータはこれに追加される。容量・最大RSS・チェックポイント容量を実測する。

環境、探索、行動保持、抽選の初期乱数はHDDQN-D/E/Fと対応する。10,000遷移のWarm-upで観測、行動、報酬、終了フラグ、探索保持ログを既存アーカイブと照合する。さらに既存操作を独立した数値環境で再生し、各tickの状態列SHA-256を照合する。この数値情報は比較用に記録する。

## 学習・評価・復元

Double DQN、一様Replay、1-step、γ=0.99、AdamとHuber loss、バッチ64、4遷移ごとに1更新、ターゲット同期2,000更新。学習率0.0003、勾配クリップ10、εを1.0から0.05へ500,000遷移で減衰し、探索時に1～12 tick保持する。開発・検証は毎tick greedy。

0、10k、25k、50k、100k、その後100k間隔で1Mまで保存する。全14点を開発8で評価し、0・100k・500k・1Mと開発8最上位を開発32で評価する。中央値、平均、早い遷移数の順で選択する。全系統の選択・最終SHAを凍結してから検証64へ進む。最終128シードは隔離する。

完全チェックポイントは初期状態、100,000遷移ごとと実験の終了時に保存する。ネットワーク・Optimizer・Replay画像・画像ID参照・各乱数・探索保持・進行中の入力列と状態SHA-256を記録する。同一構成で復元して、進行中のChrome状態と画像スタックを照合する。CPUとCUDA間のビット一致は保証の対象外とし、人工試験で出力誤差と行動一致を検証する。CUDAは決定論的cuDNNとTF32無効の設定を記録する。 [PyTorch CUDA設定](https://docs.pytorch.org/docs/2.8/notes/cuda.html)

代表リプレイにはネイティブ状態・PNG・入力スタックの参照、FC活性、Q値、実行行動、探索保持、全層の活性SHA-256を保存する。PNGから入力を再構築して全層を再計算する。選んだフレームの全特徴マップはNPZで保存する。ゲーム画面と特徴マップ画像はローカルに置く。

## 再現コマンド

`outputs/phase5` をDドライブ上の新規領域に接続する。排他ロックとハッシュ検査済みチェックポイントにより、同じ成果物ディレクトリから再開できる。

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
python scripts/phase5_train.py --vault "<保管庫パス>" all
python scripts/phase5_finish.py
```
