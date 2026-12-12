# ゲーム仕様

Phase 0.2 の `ChromiumDino-v0` はインストール済み Chrome の内蔵ゲームを実行するアダプタです。初期化、固定刻み、乱数、観測、再生条件と Phase 0.1 との照合は [Chromium 環境仕様](CHROMIUM_ENVIRONMENT.md) と [実行結果](PHASE_0_2_REPORT.md) を参照してください。

Phase 0.1 では固定 60 Hz での上流メソッド計測を増やしました。観測と操作の実証例は [行動・観測スキーマ](OBSERVATION_SCHEMA.md)、実測値と一致度は [Chromium 比較](CHROMIUM_COMPARISON.md) に記録しています。

## Chromium の参照条件

Chromium 公式ミラーの `0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c` を取得しました。通常速度のデスクトップ、LTR、通常ゲームモードを調べました。ソースの参照・再配布条件は BSD-3-Clause 相当です。 [Chromium の固定コミット](https://github.com/chromium/chromium/commit/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c)・[LICENSE](https://github.com/chromium/chromium/blob/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/LICENSE)

| 項目 | Chromium の挙動 | 参照ファイル |
| --- | --- | --- |
| 座標と走行 | 基準面は 600×150。通常地上 Y は `150−47−10=93`。初回ジャンプ後の導入で左端から X=50 に進む。速度 6 から更新ごとに 0.001 を加算し、13 以上になった時点で加算停止。60 Hz では開始約 360 px/s。 | [constants.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/constants.ts)、[offline.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/offline.ts)、[game_config.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/game_config.ts) |
| ジャンプ | ↑/Space の押下で上向き初速 `−10−speed/10`。変位を `Math.round(v × Δt / (1000/60))` で加え、重力 0.6 を経過フレーム相当で加算。地上から 30 px より高くなってからのキー解放は上昇速度を最大 5 px/frame に制限。もう一方の `maxJumpHeight=30` 判定は画面絶対 Y<30 で発火し、到達高度のハードキャップにはならない。早過ぎる解放イベントは保留されない。 | [trex.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/trex.ts)、[offline.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/offline.ts) |
| しゃがみ・急降下 | ↓で地上はしゃがむ。空中では下向き速度を 1 px/frame に置き換えて変位を3倍にし、離すと急降下フラグを解除。立ち姿には細分化した6矩形、しゃがみには `(1,18,55,25)` の1矩形を使用。 | [trex.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/trex.ts)、[offline.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/offline.ts) |
| サボテン | 小 17×35、Y=105。大 25×50、Y=90。両者とも最低出現速度 0。群れは一様に1〜3本を引き、小は速度4未満、大は7未満なら1本へ戻す。群れでは中央・右側の衝突矩形を調整する。 | [offline_sprite_definitions.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/offline_sprite_definitions.ts)、[obstacle.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/obstacle.ts) |
| プテラノドン | 46×40、Y は 100/75/50 から選択。速度 8.5 以上、通常は単体。速度オフセット ±0.8。狭い頭部と身体を含む5矩形、羽ばたきは6 Hz。 | [offline_sprite_definitions.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/offline_sprite_definitions.ts)、[obstacle.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/obstacle.ts) |
| 間隔と難易度 | `runningTime > 3000 ms` で障害物を有効化。通常は候補から再抽選し、速度不足の種や同じ種の3連続を避ける。最小間隔は `round(幅 × speed + 種別の基礎間隔 × 0.6)`（基礎はサボテン120、飛行150）。最大は最小の1.5倍を丸め、両端を含む整数一様。最後の障害物の右端と間隔の和が画面幅を下回ると次を生成する。 | [offline.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/offline.ts)、[horizon.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/horizon.ts)、[obstacle.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/obstacle.ts) |
| 衝突 | 先頭障害物を検査。恐竜・障害物の大枠を各辺1 px 内に縮めて先に検査し、細分矩形を世界座標に移して比較する。各軸が厳密に重なったとき衝突し、辺の接触だけなら通過できる。 | [offline.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/offline.ts) |
| スコアと昼夜 | 生存フレームの距離を `speed × Δt / (1000/60)` で積算し、`round(ceil(distance) × 0.025)` を表示値に使う。700点の倍数で反転し、タイマーが 12,000 ms を超えると解除。OS のダークモードと反転状態の組み合わせが星・月を制御し、月のフェーズと透明度を更新する。 | [offline.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/offline.ts)、[distance_meter.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/distance_meter.ts)、[night_mode.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/night_mode.ts) |
| 時間・乱数 | `requestAnimationFrame` の経過時間に応じて物理・距離・障害物位置を更新。障害物変位は `floor(speed × FPS × Δt / 1000)`。加速は時間差に比例せず更新1回ごと。ゲーム・背景の抽選はブラウザの `Math.random()` を使う。 | [offline.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/offline.ts)、[obstacle.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/obstacle.ts)、[utils.ts](https://raw.githubusercontent.com/chromium/chromium/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/components/neterror/resources/dino_game/utils.ts) |

## Mesa Runner

| 項目 | Phase 0 のルールと判断 |
| --- | --- |
| 時間・座標 | 840×360、地面 Y=278、恐竜の基準 X=105。ゲーム内の全更新を 1/60 秒に固定し、距離と位置を小数で保持する。操作や描画を検証しやすいよう開始時点から走行する。 |
| 難易度 | 330 px/s から毎秒 12 px/s ずつ加速し、690 px/s で固定。132 フレームから生成する。速度に応じて背の高いサボテン、群れ、飛行障害物が順次登場する。 |
| ジャンプ | 上を正とし、初速は `515 + 0.1 × (speed−330)` px/s、重力は 1560 px/s²。`y += v×dt−g×dt²/2`、`v -= g×dt`。ボタンを放し、高さが 28 px に達した時点で上昇速度を 165 px/s 以下に制限する。短押しと長押しを再現できる。押し続けても再ジャンプは発生しない。 |
| しゃがみ・急降下 | 地上の ↓ で高さ23の姿勢、通常姿勢の高さは48。空中の ↓ 押下で速度を −555 px/s 以下にし、押している間だけ重力を 1940 px/s² にする。押したまま着地するとしゃがむ。同時押下は地上ならしゃがみ優先。 |
| サボテン | 小 26×34、最初から出現し 380 px/s から2本群れを許可。大 34×54、360 px/s で出現し 465 px/s から群れを許可。群れ解禁後は1本と2本を等確率で選ぶ。 |
| 飛行障害物 | 54×32、435 px/s から単体で出現する。地面から図形の下端まで 0/17/53 px の3レーンで、水平方向の速度補正は −36 または +42 px/s。低い個体はジャンプ、中段はしゃがみ、高段は立った走行で通過できる。 |
| 生成・間隔 | 解禁済みの種類から一様に抽選し、候補が2種類以上あれば同種の3連続を避ける。グループ右端から次の左端までの目標間隔は `speed × U(0.72,1.12) + (count−1)×32`。直前の障害物がその間隔を空けたフレームの右端で次を作る。1フレーム分の離散化と、飛行する障害物同士の速度差によりその後の見た目の距離は変わる。 |
| 衝突 | 恐竜は立ち3矩形・しゃがみ2矩形、各障害物は1体あたり2矩形。水平に重なり得る全障害物について、各軸の厳密な重なりを検査する。矩形の詳細は `simulation.py` の `STANDING_BOXES`、`DUCKING_BOXES`、`SHAPES` で定義する。 |
| スコアと昼夜 | 生存フレームの走行距離を積算し `floor(distance/12)` を表示。420点周期のうち 280〜419 点の区間を夜にする。ハイスコアはプレイセッション内で保持する。 |
| 乱数 | 1インスタンスに1つの Python `random.Random`。種、群れ、レーン、速度補正、間隔の生成だけに使い、描画は現在の距離とフレームから決まる。同一環境版とシード・入力列を揃えて実験する。 |

## 行動と観測

`Simulator.step(Keys(jump=…, down=…))` が低レベル入力です。押下と解放は連続フレームの押下状態から判定します。Gymnasium の 3 行動は、順に両キー解放・ジャンプのみ保持・下キーのみ保持へ変換されます。3 行動でも長短ジャンプと急降下が使え、2キー同時押下は低レベル API で扱えます。

観測は `float32[23]`、下表の速度の符号付き要素のみ `[-1,1]`、ほかは `[0,1]` です。障害物の左端が画面右端より内側で、かつ右端が恐竜の基準 X より右のときだけ等価の候補になります。手前から2件を並べ、未存在スロットは9要素すべて0にします。

| インデックス | 内容 |
| --- | --- |
| 0 | 走行速度 ÷ 690 |
| 1–2 | 足元の地上からの高さ ÷ 110、上下速度 ÷ 950（上向き正、各観測範囲にクリップ） |
| 3–4 | ジャンプ中、しゃがみ中のフラグ |
| 5–13 と 14–22 | 各スロットに存在フラグ、水平ギャップ ÷ 840（恐竜右端基準、負は 0）、幅 ÷ 68、高さ ÷ 54、障害物下端の対地高度 ÷ 53、水平方向の接近速度 ÷ 732、小サボテン・大サボテン・飛行障害物の one-hot |

`info` にはフレーム、スコア、走行距離、終了理由を返します。生成時に割り当てた未観測の間隔、乱数状態と内部ハイスコアは、学習用観測と `info` の外に置いています。
