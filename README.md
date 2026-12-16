# Chrome_dino · Mesa Runner

## Phase 8.2 改訂版本編

24体の集団走行から始まる8分43秒の改訂版です。DQN-Cの14保存点、GA・NEATの世代、CNNの画像入力と活性、PER-Dの評価上限到達を、公式Chromeの走行と並べています。ローカルの `outputs/phase8-2/index.html` から本編、720p版、300秒の番外編、字幕と代表フレームを開けます。 [実測報告](docs/PHASE_8_2_REPORT.md) · [制作手順](docs/VIDEO_PRODUCTION.md)

## Phase 8.1 ゴースト集団走行の試作

同じ公開コースで走った公式Chromeの独立記録を、同じtickで半透明合成します。24体の集団サバイバル、DQN-Cの保存点比較、GA・NEATの世代交代、新しい冒頭90秒の4本を `outputs/phase8-1/index.html` から比較できます。 [試作の実測報告](docs/PHASE_8_1_REPORT.md) · [制作手順](docs/VIDEO_PRODUCTION.md)

## Phase 8 完成映像

実際のChrome走行とNNの活性を並べた10分の本編と、PER-Dの300秒等速走行を制作しました。視聴用の `outputs/phase8/index.html` には本編・番外編・章ジャンプ・字幕を収録しています。 [完成報告](docs/PHASE_8_REPORT.md) · [全Phaseの成果](docs/PROJECT_COMPLETION.md) · [再現手順](docs/VIDEO_PRODUCTION.md)

## Phase 7 のCINEMA

保存済みの公式Chromeリプレイから、MLP・GA・NEAT・CNNと実測統計を固定60 fpsで合成します。ローカルで `outputs/phase7/index.html` を開くと試作5本を再生できます。 [制作手順](docs/VIDEO_PRODUCTION.md) · [実装](docs/CINEMA_ARCHITECTURE.md) · [実測報告](docs/PHASE_7_REPORT.md)

## Phase 6 の最終性能比較

全30学習系統と5ベースラインの開発選択・予算終了モデルを凍結し、公式Chromeの共通128コースで評価しました。主比較は100万遷移枠です。GA・NEATの200万枠、対応ブートストラップ、学習コスト、映像候補を参照できます。 [実測報告](docs/PHASE_6_REPORT.md) · [研究要約](docs/RESEARCH_SUMMARY.md) · [映像素材索引](docs/results/phase6/video-assets.json)

評価台帳は `outputs/phase6/episodes.sqlite3` に保存します。中断した場合は同じ保存先で `python scripts/phase6_run.py evaluate` を使い、台帳で未確定の試行を再開します。最終セットは使用済みホールドアウトです。 [凍結・実行条件](docs/FINAL_EVALUATION_PROTOCOL.md)

## Phase 5 の画像認識型Double DQN

公式Chromeのゲーム画面を200×50グレースケールに縮小し、過去12・8・4 tickと現在の4枚をCNNへ入力します。数値観測HDDQN-D/E/Fと同じ学習条件で、画像方策CNN-D/E/Fを比較します。 [実験仕様・実行手順](docs/CNN_ARCHITECTURE.md) · [実測報告](docs/PHASE_5_REPORT.md)

## Phase 4.1 のNEAT

27入力・3出力の直接接続から始め、NEAT-Python 2.0.0で構造と重みを進化させます。NEAT-A/B/Cの各200万遷移を、固定構造GAの対応する学習コースと同じ開発・検証シードで比較します。 [実験仕様・実行手順](docs/NEAT_ARCHITECTURE.md) · [実測報告](docs/PHASE_4_1_REPORT.md)

## Phase 4.0 の固定構造GA

公式Chrome上で27→64→64→3の方策を、独立したランダム初期化とガウス突然変異で進化させます。GA-A/B/Cは各200万遷移。 [GAの仕様・実行手順](docs/GENETIC_ALGORITHM.md) · [実測報告](docs/PHASE_4_0_REPORT.md)

新規DQN系列実験の既定は、一様経験再生・行動保持型Double DQN・γ=0.99の設定です。 [既定設定](configs/phase3_1.toml)

## Phase 3.3 の優先度付き経験再生

Phase 3.1のHDDQN-D/E/Fを凍結対照にして、`replay_mode` を `prioritized` へ変更します。主実験はγ=0.99、CPU 2環境、独立した新規学習3系統です。 [PERの仕様](docs/PRIORITIZED_REPLAY.md) · [実測報告](docs/PHASE_3_3_REPORT.md)

保存先 `outputs/phase3-3/` を用意します。中断後は同じ設定と保存先で `train` を実行すると、完了済み予算を確認し、未完了の完全チェックポイントから再開します。

```powershell
$vault = Join-Path $env:LOCALAPPDATA 'ChromeDinoResearch/phase1-v1-final.json'
.venv/Scripts/python.exe scripts/phase3_3_train.py prepare --vault $vault
.venv/Scripts/python.exe scripts/phase3_3_train.py benchmark
.venv/Scripts/python.exe scripts/phase3_3_train.py smoke
.venv/Scripts/python.exe scripts/phase3_3_train.py train
.venv/Scripts/python.exe scripts/phase3_3_eval.py
.venv/Scripts/python.exe scripts/plot_phase3_3.py
```

## Phase 3.2 の割引率比較

Phase 3.1のHDDQN-D/E/Fを固定対照にして、割引率だけを0.995に変更します。比較は公式ChromeのCPU 2環境で、同じD/E/Fの初期条件から新規学習します。 [比較仕様](docs/DISCOUNT_FACTOR_EXPERIMENT.md) · [実測報告](docs/PHASE_3_2_REPORT.md)

保存先 `outputs/phase3-2/` を用意してから実行します。再開時は同じ設定・保存先で `train` を使います。完了済み予算は設定を照合してスキップします。

```powershell
$vault = Join-Path $env:LOCALAPPDATA 'ChromeDinoResearch/phase1-v1-final.json'
.venv/Scripts/python.exe scripts/phase3_2_train.py prepare --vault $vault
.venv/Scripts/python.exe scripts/phase3_2_train.py smoke
.venv/Scripts/python.exe scripts/phase3_2_train.py train
.venv/Scripts/python.exe scripts/phase3_2_eval.py
.venv/Scripts/python.exe scripts/plot_phase3_2.py
```

## Phase 3.1 の行動保持型探索

毎tick探索のDQN・Double DQNと、探索行動だけを1〜12 tick保持するDouble DQNを、新しい対応シードD/E/Fで比較します。評価では全方式が毎tick greedyで行動します。 [探索仕様と再開](docs/ACTION_HOLD_EXPLORATION.md) · [実測報告](docs/PHASE_3_1_REPORT.md)

```powershell
$vault = Join-Path $env:LOCALAPPDATA 'ChromeDinoResearch/phase1-v1-final.json'
.venv/Scripts/python.exe scripts/phase3_1_train.py prepare --vault $vault
.venv/Scripts/python.exe scripts/phase3_1_train.py smoke
.venv/Scripts/python.exe scripts/phase3_1_train.py train
.venv/Scripts/python.exe scripts/phase3_1_eval.py
.venv/Scripts/python.exe scripts/plot_phase3_1.py
.venv/Scripts/python.exe scripts/phase3_1_report.py
```

`prepare` を実行するのはシードの保管担当です。中断後は同じ設定と保存先で `train` を実行すると、完了済みの実験を確認し、未完了の直近の完全チェックポイントから再開します。

## Phase 3 の Double DQN

通常DQNとDouble DQNを `[dqn].algorithm` で切り替えます。Phase 3はCPU 2環境で、Phase 2のA/B/Cと同じ初期重み・学習乱数から独立に収集を開始します。比較用の `outputs/phase2/` を読み取り専用で参照し、新しい成果物は `outputs/phase3/` に保存します。

```powershell
$vault = Join-Path $env:LOCALAPPDATA 'ChromeDinoResearch/phase1-v1-final.json'
.venv/Scripts/python.exe scripts/phase3_train.py prepare --vault $vault
.venv/Scripts/python.exe scripts/phase3_train.py smoke
foreach ($run in 'DDQN-A','DDQN-B','DDQN-C') {
  .venv/Scripts/python.exe scripts/phase3_train.py train $run
  if ($LASTEXITCODE -ne 0) { throw "Training failed for $run" }
}
.venv/Scripts/python.exe scripts/phase3_train.py benchmark
.venv/Scripts/python.exe scripts/phase3_eval.py
.venv/Scripts/python.exe scripts/plot_phase3.py
```

中断した系統は同じ保存先と設定で `train DDQN-A --resume outputs/phase3/DDQN-A/full/0100000.pt` のように直近の完全版から再開します。 `prepare` は評価シード保管担当が実行します。 [Double DQN仕様](docs/DDQN_ARCHITECTURE.md) · [Phase 3実測報告](docs/PHASE_3_REPORT.md)

## Phase 2 の DQN

Python 3.12 の実験環境で PyTorch を導入します。検証済みの組み合わせは PyTorch 2.8.0+cu128 と Chrome 158.0.8127.108（固定リビジョン）です。モデル推論・学習を CPU で行う場合も同じ構成を使用できます。 [PyTorch の配布元](https://pytorch.org/get-started/previous-versions/)

```powershell
.venv/Scripts/python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python.exe -m pip install -e ".[chromium,render,dev,analysis,dqn]"
$vault = Join-Path $env:LOCALAPPDATA 'ChromeDinoResearch/phase1-v1-final.json'
.venv/Scripts/python.exe scripts/phase2_train.py prepare --vault $vault
.venv/Scripts/python.exe scripts/phase2_train.py benchmark
.venv/Scripts/python.exe scripts/phase2_train.py train smoke 16000
.venv/Scripts/python.exe scripts/phase2_train.py train smoke 20000 --resume outputs/phase2/smoke/full/0016000.pt
.venv/Scripts/python.exe scripts/phase2_eval.py smoke-replay
.venv/Scripts/python.exe scripts/phase2_train.py train pilot 100000
foreach ($run in 'DQN-A','DQN-B','DQN-C') {
  .venv/Scripts/python.exe scripts/phase2_train.py train $run 1000000
  if ($LASTEXITCODE -ne 0) { break }
}
.venv/Scripts/python.exe scripts/phase2_eval.py watch
.venv/Scripts/python.exe scripts/phase2_eval.py paired outputs/phase1-eval/validation/episodes.jsonl
.venv/Scripts/python.exe scripts/phase2_eval.py growth
.venv/Scripts/python.exe scripts/plot_phase2.py outputs/phase2 outputs/phase2/figures outputs/phase2/results
```

上記は新規出力先での手順です。既存成果がある場合は学習コマンドを `--root` で分けるか、同じ出力先・同じ設定を維持して `--resume` に直近の完全チェックポイントを指定します。学習用シードの準備と学習は別コマンドです。学習・評価コマンドは最終評価保管先を参照しません。 [DQN 仕様](docs/DQN_ARCHITECTURE.md) · [実測結果](docs/PHASE_2_REPORT.md)

## Phase 1 のベースライン評価

評価は `ChromiumDino-v0` を使い、Chrome 158.0.8127.108 とリビジョン `5ff9b21a37fbc784561076fb23670ae4694bb605` を起動時に照合します。他ビルドを試す場合は、新しい出力先と `--allow-unvalidated` を指定します。Chrome の通常プロファイルと更新設定には触れません。実験用の独立した公式配布版を使用する場合は `CHROME_DINO_BINARY` で指定し、同じ製品版・リビジョンが得られることを確認してください。 [Chrome for Testing](https://googlechromelabs.github.io/chrome-for-testing/)

```powershell
.venv/Scripts/python.exe -m pip install -e ".[chromium,render,dev,analysis]"
$vault = Join-Path $env:LOCALAPPDATA 'ChromeDinoResearch/phase1-v1-final.json'
.venv/Scripts/python.exe scripts/run_phase1.py --root outputs/phase1-eval prepare --vault $vault
.venv/Scripts/python.exe scripts/run_phase1.py --root outputs/phase1-eval run development --workers 4
.venv/Scripts/python.exe scripts/run_phase1.py --root outputs/phase1-eval freeze
.venv/Scripts/python.exe scripts/run_phase1.py --root outputs/phase1-eval run validation --workers 4
.venv/Scripts/python.exe scripts/run_phase1.py --root outputs/phase1-eval capture
.venv/Scripts/python.exe scripts/parallel_phase1.py --output outputs/phase1-eval/parallel.json
.venv/Scripts/python.exe scripts/plot_phase1.py outputs/phase1-eval outputs/phase1-eval/figures
```

完了したエピソードは1件ずつ保存します。中断したときは同じ出力先・設定で該当の実行コマンドを再度使えます。メモリに合わせて `--workers` を下げ、並列ベンチマークは評価処理が終了してから実行してください。 [評価プロトコル](docs/EVALUATION_PROTOCOL.md) · [エージェント](docs/BASELINE_AGENTS.md) · [実測結果](docs/PHASE_1_REPORT.md)

独自環境の Mesa Runner と、インストール済み Chrome の内蔵ゲームを操作する `ChromiumDino-v0` を収録しています。Mesa Runner はブラウザなしで動きます。新環境は隔離したヘッドレス Chrome の `chrome://dino/` に固定60 Hzの入力を渡す Gymnasium アダプタです。

## Chrome Dino を Gymnasium から動かす

Windows で Google Chrome をインストールし、下のセットアップで作成した Python 3.12 環境に追加依存を導入します。標準場所に Chrome がない場合は `CHROME_DINO_BINARY` に実行ファイルを指定できます。検証対象は Chrome 158.0.8127.108 です。

~~~powershell
.venv/Scripts/python.exe -m pip install -e ".[chromium,render,dev]"
.venv/Scripts/chromium-dino.exe play --seed 7 --record outputs/keyboard.jsonl --snapshots
.venv/Scripts/chromium-dino.exe replay outputs/keyboard.jsonl --frames outputs/keyboard-frames
~~~

手動プレイは Enter で開始・再試行、Space または ↑ でジャンプ、↓ でしゃがみ・急降下、F1 でデバッグ切替、F12 で撮影、Esc で終了します。

~~~python
import gymnasium as gym

from chrome_dino import register_env
from chrome_dino.controls import Action

register_env()
with gym.make("ChromiumDino-v0") as env:
    observation, info = env.reset(seed=7)
    observation, reward, terminated, truncated, info = env.step(Action.JUMP)
~~~

アダプタは1ステップずつ進み、`Discrete(3)` と `float32[27]` を使用します。`render_mode="rgb_array"` の `render()` で公式キャンバスをPNG経由のRGB配列に変換します。18,000ステップ上限や報酬は `config=ExperimentConfig.from_toml(...)` で変更できます。観測・リプレイの互換条件は仕様書を参照してください。 [Chromium 環境仕様](docs/CHROMIUM_ENVIRONMENT.md)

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

`--frames` はフレーム 0 から 1 ステップにつき 1 枚の PNG を出力します。動画制作 Phase では 60 fps の画像列として扱えます。`--snapshots` を外すと入力列・集計・検証用ハッシュを保存します。学習ループからは `ReplayWriter` に記録したいエピソードだけを渡せます。

## Chromium の固定 60 Hz 比較

Node.js 24 で公式メソッドを実行し、ジャンプ・走行・障害物・衝突・スコア・昼夜の計測値を出力します。グラフ生成には `analysis` 追加依存を使います。

```powershell
.venv/Scripts/python.exe -m pip install -e ".[render,dev,analysis]"
New-Item -ItemType Directory -Force outputs | Out-Null
node scripts/probe_chromium.mjs outputs/chromium-reference --fetch --traces |
    Set-Content -Encoding UTF8 outputs/chromium-traces.json
.venv/Scripts/python.exe scripts/compare_jump_trajectories.py outputs/chromium-traces.json outputs/jump-trajectories.png
$env:CHROMIUM_REFERENCE_DIR = 'outputs/chromium-reference'
.venv/Scripts/python.exe -m pytest -q
```

Chromium のメソッド計測ファイルは参照 SHA を、新環境のリプレイはブラウザビルドと環境版を識別子に使います。新環境を含む統合テストでは、上記の参照ファイルを取得したうえで `$env:CHROME_DINO_TEST = '1'` を設定し、pytest を実行します。

- [開発ロードマップ](docs/ROADMAP.md)
- [ゲーム・観測仕様と Chromium 比較](docs/GAME_SPEC.md)
- [構成とリプレイ形式](docs/ARCHITECTURE.md)
- [Phase 0 検証・性能報告](docs/PHASE_0_REPORT.md)
- [Phase 0.1 検証結果](docs/PHASE_0_1_REPORT.md)
- [Phase 0.2 実行結果](docs/PHASE_0_2_REPORT.md)
- [Chromium 項目別比較](docs/CHROMIUM_COMPARISON.md)
- [行動・観測スキーマと監査](docs/OBSERVATION_SCHEMA.md)
- [Phase 1 評価プロトコル案](docs/EVALUATION_PROTOCOL.md)
