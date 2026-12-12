# Chrome_dino · Mesa Runner

ブラウザを起動せずに走る、探索・強化学習向けの恐竜ランナーです。Chromium の通常デスクトップ版を仕様調査の参照にし、実験には独自の物理・障害物配置・描画を持つ Mesa Runner を使います。Phase 0 はゲーム環境、操作確認、計測、リプレイ基盤までを扱います。

## Windows でセットアップ

Python 3.12 を使います。以下は PowerShell で、仮想環境をアクティベートせずに実行できます。

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[render,dev]"
.venv/Scripts/python.exe -m pytest -q
```

ブラウザや SDL ウィンドウを使わない学習環境だけなら `pip install -e .` で実行できます。VS Code では `.venv/Scripts/python.exe` を Python インタープリターに選択してください。

## キーボードで遊ぶ

```powershell
.venv/Scripts/mesa-runner.exe play --seed 27 --config configs/phase0.toml
.venv/Scripts/mesa-runner.exe play --seed 27 --record outputs/manual.jsonl --snapshots
```

Enter で開始・再試行、Space または ↑ でジャンプ、↓ でしゃがみ・急降下、F1 でデバッグ切替、F12 でスクリーンショット、Esc で終了します。ジャンプを早く放すと低くなります。明示したシードは再試行でも使われます。同じ操作セッションで複数回記録した場合は、2回目からファイル名に `-0002` などを足します。

![手動プレイでサボテンを飛び越える場面](docs/images/manual-play.png)

## Gymnasium

```python
import gymnasium as gym

from chrome_dino import ENV_ID, register_env
from chrome_dino.config import ExperimentConfig
from chrome_dino.controls import Action

register_env()
config = ExperimentConfig.from_toml("configs/phase0.toml")
with gym.make(ENV_ID, config=config) as env:
    obs, info = env.reset(seed=27)
    obs, reward, terminated, truncated, info = env.step(Action.JUMP)
    print(info["score"], reward, terminated, truncated)
```

1 ステップは 1/60 秒です。既定の観測は `float32[23]`、行動は `NOOP=0`、`JUMP=1`、`DUCK=2` です。スコアは `info["score"]`、学習報酬は `step()` の第2戻り値に入ります。衝突は `terminated`、実験上限は `truncated` になります。描画を使う場合は生成時に `render_mode="rgb_array"` または `"human"` を選べます。

## リプレイと計測

```powershell
.venv/Scripts/mesa-runner.exe replay outputs/manual.jsonl
.venv/Scripts/mesa-runner.exe replay outputs/manual.jsonl --frames outputs/manual-frames --debug
.venv/Scripts/python.exe scripts/benchmark.py --episodes 160 --repeat 3 --output outputs/benchmark.json
node scripts/probe_chromium.mjs outputs/chromium-reference --fetch
```

`--frames` はフレーム 0 から 1 ステップにつき 1 枚の PNG を出力します。動画制作 Phase では 60 fps の画像列として扱えます。`--snapshots` を外すと入力列・集計・検証用ハッシュを保存します。学習ループからは `ReplayWriter` に記録したいエピソードだけを渡せます。Chromium 比較には Node.js 24 を使います。

- [開発ロードマップ](docs/ROADMAP.md)
- [ゲーム・観測仕様と Chromium 比較](docs/GAME_SPEC.md)
- [構成とリプレイ形式](docs/ARCHITECTURE.md)
- [Phase 0 検証・性能報告](docs/PHASE_0_REPORT.md)
