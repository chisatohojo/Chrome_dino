# 第三者著作物

## Chromium

Chromium の通常デスクトップ版のルール調査に、Chromium Authors の BSD-3-Clause 相当のソースを参照しました。参照したコード、コミット、利用範囲は [ゲーム仕様](docs/GAME_SPEC.md) にあります。検証スクリプトは参照ファイルを利用者のローカル `outputs/` に取得します。公開ツリー中の Mesa Runner 実装・イラストはこのプロジェクトで作成したもので、Chromium の実装、画像、音声を配布する形にはしていません。Chromium のライセンスでは、ソース再配布時に著作権表示・条件・免責条項を保持し、バイナリ再配布時は同じ情報を付属文書等に再掲する条件があります。 [固定 SHA の Chromium LICENSE](https://github.com/chromium/chromium/blob/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/LICENSE)

## 依存パッケージ

依存は `pip` で導入します。配布元パッケージのライセンスと同梱通知は、仮想環境の各 `.dist-info` やパッケージ内で確認できます。

- Gymnasium は MIT です。 [Gymnasium LICENSE](https://github.com/Farama-Foundation/Gymnasium/blob/main/LICENSE)
- NumPy は BSD-3-Clause です。Windows wheel に付属するライブラリには個別の通知があります。 [NumPy LICENSE](https://github.com/numpy/numpy/blob/main/LICENSE.txt)
- Pygame は LGPL 2.1 系です。フォントはインストール環境のシステム書体を使い、利用できない場合は Pygame の既定書体にフォールバックします。公開ツリーにはフォントファイルを含めていません。 [Pygame のライセンスと謝辞](https://www.pygame.org/docs/tut/intro/intro.html#license)
- 開発用の pytest は MIT、psutil は BSD-3-Clause、Ruff は MIT です。 [pytest](https://github.com/pytest-dev/pytest/blob/main/LICENSE)・[psutil](https://github.com/giampaolo/psutil/blob/master/LICENSE)・[Ruff](https://github.com/astral-sh/ruff/blob/main/LICENSE)
- 比較グラフの生成には PSF ライセンスを基にした Matplotlib を追加依存として使います。 [Matplotlib LICENSE](https://matplotlib.org/stable/project/license.html)
- `ChromiumDino-v0` は利用者がインストールした Google Chrome を localhost で操作します。Chrome のバイナリ、ゲーム素材、ローカルの画面キャプチャは本リポジトリの配布物に含めません。追加依存は websocket-client と Pillow です。 [websocket-client LICENSE](https://github.com/websocket-client/websocket-client/blob/master/LICENSE) · [Pillow LICENSE](https://pillow.readthedocs.io/en/stable/about.html#license)
- Phase 2 のニューラルネットワークは PyTorch の追加依存を使用します。 [PyTorch 2.8.0 LICENSE](https://github.com/pytorch/pytorch/blob/v2.8.0/LICENSE)
- Phase 4.1 はBSD 3-ClauseのNEAT-Python 2.0.0を追加依存として使います。ライブラリの著作権・ライセンス原文は配布パッケージに付属します。 [配布パッケージ](https://pypi.org/project/neat-python/2.0.0/) · [ソースリポジトリ](https://github.com/CodeReclaimers/neat-python)

## CINEMAのローカル制作

- Phase 7は利用者のGoogle Chromeに内蔵されたゲームをローカルでキャプチャします。映像クレジットはGoogle Chrome内蔵Dinosaur GameとChromiumを出典として表示し、独立研究であることを明記します。GitHubには再生・検証コード、設定、数値の監査証跡を置きます。 [Chromiumの固定参照ライセンス](https://github.com/chromium/chromium/blob/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/LICENSE) · [Googleブランドガイド](https://partnermarketinghub.withgoogle.com/brands/google/overview/)
- FFmpeg・FFprobeは利用者側の外部コマンドです。実測は既存のGyan FFmpeg 9.1 essentialsを読み取り専用で参照しました。このビルドは `--enable-gpl --enable-version3` とlibx264・NVENCを含みます。バイナリの配布条件は配布元とビルドのライセンスを参照します。 [FFmpegのライセンス](https://ffmpeg.org/legal.html) · [Windowsビルド配布元](https://www.gyan.dev/ffmpeg/builds/)
- 字幕と図表はインストール済みのMeiryoとConsolasで描画します。試作の音声は自作の無音PCMです。フォント、音声、公式ゲームコード、スプライトの抽出ファイルは公開ツリーに含めません。

Phase 8の本編はプロジェクト用に合成した電子音楽と効果音を使用します。番外編はPhase 7の無音版を引き継ぎます。動画とサムネイルの公式Chrome画面には出典と独立研究の表記を付けました。Chromeの製品ビルドで表示された素材について、一般公開・収益化の利用根拠は別途確認が必要です。Windowsのフォントは画像化した文字に使用します。 [Chrome追加利用規約](https://www.google.com/chrome/terms/) · [MicrosoftフォントFAQ](https://learn.microsoft.com/en-us/typography/fonts/font-faq)
