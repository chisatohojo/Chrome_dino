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
