# アーキテクチャ

```mermaid
flowchart LR
  Agent["Gymnasium の3行動"] --> Adapter["RunnerEnv"]
  Keyboard["手動プレイのキー状態"] --> Sim["Simulator"]
  Adapter -->|Keys| Sim
  Sim -->|GameState| Adapter
  Adapter -->|観測・報酬・終了| Agent
  Sim -->|GameState| Draw["Pygame Renderer"]
  Sim -->|記録を選んだ場合| Record["JSONL リプレイ"]
  Record -->|入力列| Sim
  Draw --> Output["ウィンドウ・RGB配列・PNG"]
```

- `simulation.py` は Python 標準ライブラリで動作します。次の描画を待たずに固定ステップを進められ、取得した不変の `GameState` をロガーや描画側へ渡せます。学習プロセスごとに1つ以上の独立したインスタンスを持てます。
- `controls.py` は 3 行動から低レベルのサンプリング入力へ変換します。将来 `Action` を変える場合は環境版と既存リプレイへの影響を検討します。
- `env.py` は正規化観測、実験上限、報酬、Gymnasium API を提供します。衝突時の報酬は既定で −5、生存時は `0.02 + 0.001 × そのステップで進んだ距離` です。`max_steps=18000` は時間にして300秒です。同じフレームで衝突と上限が成立すれば衝突を記録します。スカラー環境と `SyncVectorEnv` の起動を検証しました。
- `rendering.py` は不変の状態を読み、アニメーション位相や背景を計算します。`rgb_array` は行優先の `uint8[360,840,3]` を返します。将来の CNN には `Renderer.draw(..., hud=False, debug=False)` で世界の RGB を供給できます。1プロセスに1つの手動表示ウィンドウを想定し、オフスクリーンサーフェスは独立しています。
- `cli.py` のキーボード版ではウィンドウ時計の経過時間を蓄え、1/60 秒ずつ更新します。停止中や長時間 OS に止められた場合は蓄積を制限します。Windows のキーイベントをシミュレーションより高い頻度でポーリングし、1フレーム内で押して放したキーも一度サンプリングします。
- `Simulator.checkpoint()` は完全な中間再開用です。`save()/load()` の JSON は環境版・形式、フレーム時点の状態、押下状態、障害物種の履歴、乱数状態とシードを含みます。ゲーム状態だけを取得する場合は `simulator.state` を使用します。学習上限と報酬設定は Gymnasium 側の実験情報です。

Phase 0 は各機能の規模が小さいため、`src/chrome_dino/` のモジュール単位で責務を分けました。`configs/` は実験設定、`scripts/` は計測と参照検証、`tests/` は自動テスト、`docs/` は仕様と検証結果を扱います。

## Chromium の参照計測

`scripts/probe_chromium.mjs` が SHA を固定した公式 TypeScript を `outputs/` に取得し、Node.js でメソッドを個別に呼び出します。描画・音声・時刻の依存はテスト用の窓口に置き換え、キーボードイベントを使う試験では上流のキーハンドラを呼びます。障害物の試験には JavaScript 側の消費順に有限の乱数列を渡し、過不足を検出します。Chromium と Mesa Runner のゲーム用乱数は独立しています。

`--traces` の JSON は上流 SHA、形式 `chromium-method-measurements-v1`、フレームレートを持ちます。`scripts/compare_jump_trajectories.py` が出自を確認して Mesa Runner の軌跡と対応させます。比較 JSON はリプレイのヘッダー検証で拒否されます。

`ChromiumDino-v0` は `chromium_browser.py` で起動した専用 Chrome のキャンバスを使います。`chromium_bridge.js` はネイティブ更新の時計とイベントを制御し、`chromium_env.py` が Gymnasium に変換します。Chromium 用のリプレイは別ヘッダーとブラウザ識別子を要求します。 [Chromium 環境仕様](CHROMIUM_ENVIRONMENT.md)

## リプレイ v1

UTF-8 JSON Lines で、1ファイルが1エピソードです。ヘッダーには `schema`、`schema_version`、`environment`、実験ID、60 fps、シード、実際に使用した設定、入力モード、スナップショット有無、開始時のハイスコアを格納します。v1 の `environment="mesa-runner-1"` は Gymnasium の `MesaRunner-v0` に対応します。初期状態はヘッダーから復元します。

| レコード | 内容 |
| --- | --- |
| `header` | フォーマット情報と実験メタデータ |
| `step` | 1から連続するフレーム番号、行動の整数または `{jump, down}`。スナップショットを選ぶと、物理状態、スコア、学習報酬も保存 |
| `end` | 最終フレーム、スコア、報酬の合計、最終状態とステップ列の SHA-256、理由（`collision`、`step_limit`、`user_exit`） |

記録時はステップを順に書き出し、フッターを書いた時点で同一フォルダー内に完成ファイルを公開します。Windows の検証対象ファイルシステムは NTFS です。同名ファイルがあれば保持し、異常終了時に残る一時ファイルは完全なリプレイとして扱いません。再生は各フレームをシードと入力から再計算し、スナップショット、状態ハッシュ、入力列ハッシュ、集計値を照合します。`ReplayReader.frames()` は最後まで消費して整合性が確認できます。

Gymnasium には記録用 I/O がありません。例として、エピソードの全状態を保持せず入力列を出力する場合は以下のように使用できます。

```python
from chrome_dino.controls import Action
from chrome_dino.env import RunnerEnv
from chrome_dino.replay import ReplayMetadata, ReplayWriter

with RunnerEnv() as env:
    seed = 27
    env.reset(seed=seed)
    metadata = ReplayMetadata("example", seed, env.config, "agent", snapshots=False)
    with ReplayWriter("outputs/example.jsonl", metadata) as recorder:
        while True:
            action = Action.NOOP
            _, reward, terminated, truncated, info = env.step(action)
            recorder.append(action, env.simulator.state)
            if terminated or truncated:
                recorder.finish(info["end_reason"])
                break
```

PNG 出力はフレーム0を含む連番を生成し、リプレイ全体が検証された時点で出力フォルダーを公開します。再生や絵作りの速度に依存せず、連番を 60 fps の入力として扱えます。将来のモデルID、入力、活性値、出力/Q値、学習ステップ、世代、チェックポイントは実験ID・環境版・フレームをキーに関連づけられます。大きなテンソルを別トラックに保存すれば、同じリプレイからゲーム映像と複数の可視化を描けます。
