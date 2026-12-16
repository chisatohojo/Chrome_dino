# CINEMA制作と引き継ぎ

保存先は `outputs/phase7/`。今回のWindows実験ではDドライブにジャンクションを置いた。生成動画はローカルの `index.html` から再生できる。個別のMP4は `renders/`、シークとデコードの検証記録は `verification/`、モデルと素材の対応は `manifests/`。

## 実行

固定ChromeとPhase 1〜6のローカルアーカイブを用意する。FFmpegとFFprobeは、`CHROME_DINO_FFMPEG` と `CHROME_DINO_FFPROBE`、PATH、ローカルの2048 CINEMAツールの順に参照する。今回の実測は9.1 essentialsのNVENCを使用。音声・ゲーム画面・大容量ファイル・フォント本体はローカルで管理する。

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python scripts/phase7_audit.py before
python scripts/phase7_capture.py all
python scripts/phase7_render.py benchmark
python scripts/phase7_render.py render --movie C-cnn
python scripts/phase7_render.py render --movie C-cnn --scene night --preview
python scripts/phase7_playback.py --endurance
```

素材と動画を変更する場合は独立した出力先を選ぶ。完成済みの入力指紋が同じ場合は再利用される。処理を実験台帳から再開する場合は、既に検証済みの映像と現在動作する処理を確認し、足りない試作だけを指定する。

Windowsの再生検査を個別に実施する場合は、`scripts/phase7_media_player.ps1` の `-Video` にMP4、`-Receipt` に `outputs/phase7/verification/<動画ID>-windows-engine.json` を指定してWindows PowerShellから実行する。検証スクリプトは同じSHA-256の受領証を再利用する。`python scripts/phase7_finish.py` は公開用の報告書とローカル再生ページまでを生成する。

## Phase 8用の編集案

1. 未学習DQNの衝突を導入に使い、状態・行動・得点の読み方を説明する。
2. 100万枠のDQN系列を比較し、HDDQNの対応系統、PER-Eの中央値853.5点と終了後の低下を示す。
3. PER-Dは打ち切り到達の例として紹介する。全300秒の等速素材は別枠に置ける。
4. 固定GAとNEATは200万枠であることを画面に出し、独立した個体画面、親子の構造変化、新種の出現を組み合わせる。
5. CNN-Dの自然な夜間とCNN-Eの停滞を対比し、入力方式と学習系統によるばらつきを説明する。
6. 予算・学習時間・ネットワーク規模と最終成績を併記し、Rule v2を既出ベースラインとして締める。

最終ナレーション、音楽、公開用のクレジットと第三者素材の利用条件は本編制作時に確定する。最終評価の公開用表記はコースIDを使用する。

## Phase 8 最終工程

`configs/cinema/final.json` で9章52ショットの字幕・構成・ソースtickを定義する。字幕は一つの原稿から映像へ焼き込み、同じ出力フレーム境界をSRTの時刻に変換する。音楽と効果音はローカルの数式合成で生成し、ジャンプ・衝突・章切替・上限到達を出力フレームの先頭サンプルに配置する。試作Eは同一SHA-256で番外編に再利用する。

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python scripts/phase8_audit.py before --checksums
python scripts/phase8_assets.py
python scripts/phase8_render.py preview
python scripts/phase8_review.py
```

プレビュー受領証と `verification/preview-frames/` の静止画を使い、字幕と章構成、およびスマートフォン相当の縮小表示を確認する。レビュー結果の受領証 `verification/preview-review.json` にプレビューSHA-256と編集設定SHA-256を記録して本編を確定する。

```powershell
python scripts/phase8_render.py master
python scripts/phase8_playback.py endurance
python scripts/phase8_playback.py main
python scripts/phase8_release.py
python scripts/phase8_finish.py
```

WPFはPhase 7のPowerShellプローブを再利用する。Chromeは各章の境界・中央・終端付近をシークし、最初から末尾まで実時間で再生する。ローカル再生入口は `outputs/phase8/index.html`。公開文案とクレジットは `publishing/` に保存する。 [Phase 8実測報告](PHASE_8_REPORT.md)

## Phase 8.1 ゴースト試作

`configs/cinema/ghost-prototypes.json` にA〜Dのカット、同時表示するモデル、注目個体、再生倍率を記録する。`outputs/phase8-1/` を新規のDドライブ領域に接続し、共通コースの背景、走行・描画命令、MP4、検証記録を置く。公式のゲーム画像と書き出した恐竜素材はローカルで利用する。

```powershell
python scripts/phase8_1_audit.py before
python scripts/phase8_1_capture.py
python scripts/phase8_1_render.py
python scripts/phase8_1_review.py
```

`phase8_1_capture.py` は保存済み重みを読み、各モデルを独立した固定60 HzのChromeで走らせる。生存中は全世界項目、衝突tickは障害物配置と昼夜を照合する。背景と姿勢は同じ整数tickで結合し、映像時間・音声サンプル・参照姿勢を対応表に保存する。

各MP4を `scripts/phase7_media_player.ps1` の `-Video` へ渡してWPFの受領証を `verification/<動画名>-windows-engine.json` に作る。`python scripts/phase8_1_finish.py` でChromeのシーク・連続再生、比較ページ、報告書を検証する。試作の確認入口は `outputs/phase8-1/index.html`。 [Phase 8.1実測報告](PHASE_8_1_REPORT.md)

## Phase 8.2 ゲーム走行中心の改訂版

`configs/cinema/final-recut.json` が章・字幕・ショット・整数フレーム換算の編集元です。Phase 8.1の152件の独立走行と背景、Phase 8の検証済み映像・NNトレース、Phase 6の凍結済み比較統計を読み取ります。ゴーストのショットは等速とし、衝突後54 tickの間だけ終端姿勢を描画します。生存数と一覧は衝突tickで更新し、音は同一tickにつき一度、近接するイベント同士は8フレーム以上空けます。

新しいDドライブの成果物領域を `outputs/phase8-2/` に接続し、Python 3.12の環境で実行します。書き出し先の `renders/`、`previews/`、`verification/`、`manifests/`、`timeline/`、`subtitles/`、`audio/`、`publishing/`、`thumbnails/` を作成しておきます。

```powershell
python scripts/phase8_2_audit.py before
python scripts/phase8_2_render.py layout
python scripts/phase8_2_render.py render
python scripts/phase8_2_verify.py measure
python scripts/phase8_2_release.py
python scripts/phase8_2_audit.py after
python scripts/phase8_2_verify.py playback
```

`timeline/frame-map.jsonl.gz` に出力フレーム、ネイティブtick、音声サンプル、描画した姿勢、衝突と表示中の行動を記録します。1080pと720pの両方を全編デコードし、映像のPTS/DTS・音声時間・意図した再掲フレームを検証します。AAC音声は元のPCMとの相関でイベント位置も照合します。WPFとWindows Chromeでのシークを検証し、Chromeで本編を等速で最後まで再生します。Chromeは専用プロファイルの再生タブをアクティブにし、検証中だけWindowsの待機を抑制します。

F001のゲーム内時間を飛ばす位置は焼き込み字幕とSRTに表示します。最後の評価上限の状態を2秒間表示してから、走行を伴うクレジットへ移ります。番外編は300秒のPhase 8完成版を同じSHA-256でコピーします。`outputs/phase8-2/index.html` が視聴入口です。 [Phase 8.2実測報告](PHASE_8_2_REPORT.md)
