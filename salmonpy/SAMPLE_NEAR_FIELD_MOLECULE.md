# 代表サンプル：ナノ構造の近接場で分子TDDFTを駆動する

[English](SAMPLE_NEAR_FIELD_MOLECULE.en.md)

このページは、既存の機能を一つの計算例として通して確認するための案内です。新しい機能の説明ではありません。入力の全項目と各段階の詳しい説明は [FDTD_MATERIALS.md の入力準備と計算実行](FDTD_MATERIALS.md#molecular-feedback-mpi8) を正とします。

## 1. 何を示すサンプルか

Drude金属の楕円体の先端（Tip）付近に C₂H₂ 分子を置き、z方向から入射したパルスを3次元FDTDで伝搬させます。Tipの近接場（空間に依存するE/H）で分子のTDDFTを駆動します。分子の双極子の変化を電流としてFDTDへ戻し、次のことを一回の計算の流れで求めます。

- 分子がない場合の場（`illuminate`）
- 分子がある場合の全電場と、分子自身の真空自己場の参照（`feedback`）
- 分子が構造に誘起した戻り場と、分子に由来する放射（`radiate`）
- 分子の双極子・電子数・密度変化と、それらの動画・図（`render`）

FDTDは不均一な局所格子を使い、TipとC₂H₂の周りだけ細かくします。

## 2. 入力ファイル

すべてソース配布の `tools/demo_assets/` にあります。コピーしてから編集してください。Pythonの編集は不要です。

| ファイル | 役割 | このサンプルの主な値 |
|---|---|---|
| `molecular-feedback-drude.json` | メイン入力（格子・時間・光源・並列・観測） | 下の「計算条件」の表 |
| `molecular-materials-drude.json` | 材料（Lorentz–Drude） | ωp = 0.3、共鳴 0、減衰 0.01（原子単位） |
| `molecular-geometry-tip.json` | 構造 | 楕円体、大きさ 192×128×128 bohr、中心 x = −96 bohr（先端は x = 0） |
| `molecular-c2h2.json` | 分子の位置・原子・既存GSの名前 | 中心 (48.37, 0.59, 0.41) bohr、z軸に沿ったC₂H₂ |
| `molecular-render.json` | 描画（色範囲・fps・視点） | 数値データには影響しない |
| `molecular-runtime.example.json` | 実行環境（ライブラリ・ビルド記録・既存GSの場所） | `runtime.json` にコピーして手元のパスを入れる |

金の実測光学定数による 800 nm の例は `molecular-feedback-gold-800nm.json` と `molecular-materials-gold.json` です。手順は同じですが、21000電子ステップの全パルスで費用が大きくなります。

単位は原子単位です（長さ bohr、時間 a.u. ≈ 0.02419 fs、電場 a.u.）。

`tools/`を使うコマンドは、導入wheelと同じ版のソース配布（sdist）を展開した場所で実行します。wheelだけの導入先には`tools/`はありません。配布元から対応するソース配布も入手してください。

入力例をまとめて新しいフォルダへコピーします。

```sh
mkdir MY_INPUT
cp tools/demo_assets/molecular-*.json MY_INPUT/
cp MY_INPUT/molecular-runtime.example.json MY_INPUT/runtime.json
```

`runtime.json`の`PATH_TO_...`を実在するパスへ置き換え、MPI版では`field_library`、`molecular_build`、`analysis_record`、`bundle`を指定します。`serial_worker`と`serial_validation`はこのMPI経路では使いません。次にメイン入力の時間・並列設定を編集し、その後に`prepare`します。

### 解析ライブラリの記録がない場合

配布済みの解析ライブラリと記録があれば再構築は不要です。ない場合は、macOS/LinuxでCコンパイラ`cc`が使える環境なら、同梱の`observables.c`から次のように明示的に作れます。新しいフォルダ名を指定してください。監査やコンパイルが失敗したらそこで終了します。MPIや電子計算は起動しません。

```sh
set -e
mkdir NEW_ANALYSIS_DIRECTORY
python tools/check_forbidden_eigensolvers.py --source-root tools/demo_assets
cc -O3 -fPIC -c tools/demo_assets/observables.c -o NEW_ANALYSIS_DIRECTORY/observables.o
python tools/check_forbidden_eigensolvers.py --object-tree NEW_ANALYSIS_DIRECTORY
cc -shared NEW_ANALYSIS_DIRECTORY/observables.o -lm -o NEW_ANALYSIS_DIRECTORY/libdemo.so
python - NEW_ANALYSIS_DIRECTORY/libdemo.so NEW_ANALYSIS_DIRECTORY/analysis.json <<'PYCODE'
import hashlib
import json
import sys
from pathlib import Path
library = Path(sys.argv[1]).resolve(strict=True)
with Path(sys.argv[2]).open("x", encoding="utf-8") as stream:
    json.dump({"library": str(library), "sha256": hashlib.sha256(library.read_bytes()).hexdigest()}, stream, indent=2)
PYCODE
```

作成した`analysis.json`の絶対パスを`runtime.json`の`analysis_record`へ設定します。解析処理はこのファイルに記録したライブラリのSHAを確認して使います。

## 3. 実行手順

準備後に `incident` で光源を残し、物質をすべて除きます。`incident/E.npy` は観測位置の電場（原子単位、時刻0から電子刻みごと）、`incident/record.json` の `peak_au` は偏光方向の入射ピークです。パルス全体の収録と標本間隔の収束を確認してください。光源が有効で側面が非周期の場合、feedback前に波形と入力のハッシュ一致を検査します。側面周期でも入射場で規格化する場合は省略できません。

```sh
python tools/demo_local_molecular_feedback_mpi.py prepare NEW_DEMO_DIRECTORY \
  --input MY_INPUT/molecular-feedback-drude.json --runtime MY_INPUT/runtime.json
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py incident NEW_DEMO_DIRECTORY --runtime MY_INPUT/runtime.json
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py illuminate NEW_DEMO_DIRECTORY --runtime MY_INPUT/runtime.json
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py feedback   NEW_DEMO_DIRECTORY --runtime MY_INPUT/runtime.json
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py radiate    NEW_DEMO_DIRECTORY --runtime MY_INPUT/runtime.json
python tools/demo_local_molecular_feedback_mpi.py render NEW_DEMO_DIRECTORY --runtime MY_INPUT/runtime.json \
  --render-input MY_INPUT/molecular-render.json
```

- 最初はメイン入力の `time.electron_steps` を20程度にして、新しい出力フォルダで接続を確認します。短い計算はパルスが届く前に終わるため、応答の大きさの評価には使いません。
- `prepare` は入力と格子を準備するだけで、時間発展もMPI起動もしません。
- 起動するランク数は、FDTDの分割（`parallel.field_grid` の積、この例では 3×2×1 = 6）と分子の分割（`parallel.molecular_decomposition` の積、この例では 2）の和です。
- 必要なもの：FDTDライブラリとそのSHA256、分子MPIライブラリのビルド記録、分子C₂H₂の既存GS、同じMPIを使うmpi4py。描画にはmatplotlibとFFmpegを使います。SCF・ビルド・ダウンロードは暗黙に実行しません。

## 4. 計算条件（`molecular-feedback-drude.json`）

| 項目 | 値 |
|---|---|
| FDTD格子 | 全体 [−384, 384]³ bohr、103×95×95セル（不均一） |
| 細格子 | x ∈ [−32, 80]、y, z ∈ [−40, 40] bohr を 3 bohr。外側は最大 12 bohr、隣接セルの幅の比は 1.15 以下 |
| 境界 | 6面すべてPML、厚さ 128 bohr |
| 時間刻み | 光 0.01 a.u.（真空のCFL上限 0.0126 a.u.）、電子 0.04 a.u.（電子1回につき光4回） |
| 長さ | 3000電子ステップ（120 a.u. ≈ 2.9 fs）、光は 12004 ステップ |
| 光源 | z = −240 bohr の面、x偏光、振幅 1×10⁻⁴ a.u.、ω = 0.1 a.u.（2.72 eV）、継続時間 60 a.u. |
| 分子 | C₂H₂、PZ、固定イオン、10電子・6状態、既存GSを再利用（新しいSCFなし） |
| 分子周りの場の受け渡し | 9×9×9点、間隔 4 bohr |
| 結合 | 逐次の陽的結合。過去の場から2次で予測して電子を1回進め、得られた電流で光を4回進める。区間内の反復なし |
| 戻す源 | 分子の電荷双極子（電気双極子近似）。分子自身の直接の真空自己場は差し引く |

## 5. 出力と図

| 出力 | 内容 |
|---|---|
| `incident/` | 光源ありの真空中の観測波形とピーク |
| `illuminate/` | 分子なしの場（断面と分子位置のE/H） |
| `combined/` | 分子ありの全電場と、自己真空参照 |
| `molecule/` | 双極子、電子数、密度変化 n(t)−n(0)、戻り場の履歴 |
| `radiate/` | 分子に由来する場 |
| `movies/` | 動画（電場断面、分子由来の場、強度変化、構造からの戻り場、密度変化）と分極の図 |

図の |E|² は瞬時の電場の二乗で、時間平均したPoynting流束ではありません。`|Eあり−Eなし|²` と、干渉を含む符号付きの `|Eあり|²−|Eなし|²` は別の量です。

描画設定は`--render-input`で別途読み直せるため、色範囲やfpsだけの変更に物理計算のやり直しは不要です。出力済みの`movies/`は上書きしません。別の描画先にするには描画JSONの`output_name`を未使用のフォルダ名へ変更してください。`polarization.png`と`overview.png`も保存します。

`radiation_control="difference"`では分子あり−なしの場の差を描きます。独立放射の重ね合わせ検査を実施した意味にはなりません。描画の成否は物理計算の成否と分けて扱います。

## 6. 費用（実測）

計測環境（Apple M5 Pro、18コア、64 GB、1ランク1スレッド）での実測です。

| 段階 | 並列 | 長さ | 経過時間 |
|---|---|---|---|
| `illuminate` | FDTD 6ランク | 光 12004 ステップ | 約 1200 秒 |
| `feedback`（旧版の別プロセス型） | FDTD 6ランク＋分子の別プロセス2つ（戻り場あり・比較用の戻り場なし） | 電子 3000 ステップ | 約 2730 秒 |
| `feedback`（このページの8ランク版） | FDTD 6ランク＋分子 2ランク | 電子 80 ステップ | 約 87 秒（2026-12-07）、約 101 秒（2026-11-30） |

3000ステップの行は、2026-11-30 時点の別プロセス型ツールでの記録です。比較用の戻り場なしの分子計算も同時に走らせていたため、このページの8ランク版の費用とは構成が違います。8ランク版で全3000ステップの時間は測っていません。80ステップの値から単純に比例換算しないでください（パルスの到着後は分子の計算量が変わることがあります）。

主な出力の大きさは、`combined/plane.npz` が約 90 MB、`molecule/density-change.npz` が約 45 MB です。

短い同条件の例で、MPIランチャーと全計算ランクの同時RSS合計を約0.1秒間隔で計測しました。測定対象は局所格子103×95×95、各ランク1スレッドで、場の更新は性能モードです。

| 段階 | MPIランク数 | 長さ | 経過時間 | 同時RSS合計の最大観測値 |
|---|---:|---|---:|---:|
| 照明 | 2 | 光324 | 65.5秒 | 2.69 GiB |
| 独立放射 | 2 | 光324 | 65.7秒 | 2.71 GiB |
| 戻り場付きFDTD＋分子TDDFT | 8 | 電子80／光324 | 121.0秒 | 4.09 GiB |

RSSには共有ページの重複があり、物理RAM使用量そのものではありません。短いピークを見逃す可能性もあります。各ランクのピーク値を足したものではなく、同時点の合計です。復元候補を作る区間や全パルスのピークはこの表の対象外です。別条件への予測には [MEMORY.md](MEMORY.md) を使い、同じ計算の短い実行で確認してください。

### 保存／復元時のメモリ

同じ8ランクの80電子更新の例で、40更新保存は51.0秒／4.44 GiB、40から80までの通常再開は58.4秒／5.26 GiBでした。値は同時RSS合計の最大観測値であり、共有ページの重複を含みます。

本計算FDTD→自己真空参照FDTD→新しい分子群の順に復元します。検証用に各保持区間を2秒延ばして計測した値は次のとおりです。区間ごとの値を足し合わせず、通常実行の時間とも混ぜないでください。

| 保持区間 | 同時RSS合計の最大観測値 |
|---|---:|
| 本計算FDTDの候補 | 4.96 GiB |
| 自己真空参照FDTDの候補 | 4.99 GiB |
| 分子の読込後・内部保存領域の解放前 | 5.23 GiB |

通常再開と保持付き再開は、連続80更新と25配列すべてがビット一致しました。この例は三状態を順に復元する経路です。実行中の三状態を一度に置き換える機能ではありません。

## 7. 確認済みのこと（ソフトウェア上の一致）

ここに挙げるのはソフトウェアとしての一致です。物理的な収束の確認ではありません。

- **8ランク版と基準計算の一致**：FDTD 6＋分子 2ランクで最初の80電子ステップを計算し、分子1ランクの基準計算と比べました。最大の差は、双極子 7.6×10⁻¹⁵、電子数 5.3×10⁻¹⁵、電場 3.8×10⁻¹⁶（原子単位）です。子プロセスは使っていません。
- **外部JSONからの再実行**：配布している `tools/demo_assets/` の金 800 nm 用JSONから準備し直し、8ランクで20電子ステップを計算しました。以前の結果とすべての配列で一致しました（差 0）。
- **金 800 nm 入力の準備の一致**：21000ステップの全パルス入力で、光源、格子座標、材料、形状とPMLが以前の準備と一致しました。時間発展は行っていません。
- **電子数**：3000ステップで 10 → 9.99999997（変化 3.4×10⁻⁸）。
- **戻り場の有無**：戻り場あり／なしの双極子の差は最大 9.2×10⁻⁸ a.u. です。構造からの戻り場（分子なしの場との差）の最大値は 9.5×10⁻⁹ a.u. です。場の予測誤差は、分子を駆動する場全体（照明の近接場と戻り場の和、最大 1.3×10⁻⁴ a.u.）について、過去の値から外挿した予測と、光を進めた後の実際の値との差です。その最大値は 2.5×10⁻⁹ a.u.（駆動場の最大値の約 2×10⁻⁵）です。相対的には小さいものの、戻り場の大きさの約4分の1に当たるため、戻り場の効果を定量的に議論する前に、時間刻みを変えた比較が必要です。
- 既存GSのファイルは変更されず、新しいGS計算もしていません。

## 8. 保存と再開

`feedback` 段階は途中で保存し、別のMPIジョブから続けられます。使い方は [FDTD_MATERIALS.md](FDTD_MATERIALS.md#molecular-feedback-mpi8) を参照してください。

```sh
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py feedback NEW_DEMO_DIRECTORY \
  --runtime MY_INPUT/runtime.json --stop-after 40 --checkpoint NEW_CHECKPOINT
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py feedback NEW_DEMO_DIRECTORY \
  --runtime MY_INPUT/runtime.json --resume NEW_CHECKPOINT
```

保存されるのは、分子ありと自己真空参照の両FDTD（E/H・LD・PML・電流）、分子の状態、場の予測に使う直近の履歴、観測の蓄積です。再開では過去のステップを再計算しません。

**確認済み**：このサンプルの条件を80電子ステップに短くし、FDTD 6＋分子 2ランクで計算しました。40ステップで保存して別のMPIジョブから再開した結果は、連続実行と全25配列（全電場と自己真空参照の断面、双極子、電子数、密度変化、戻り場と予測誤差の履歴）でビット単位まで一致しました。既存GSのファイルは変わっていません。

保存一式の大きさはこの条件で約2.1 GBです。`illuminate` と、分子の双極子履歴から独立に場を計算する `radiate` にも直接保存／再開があります。確認済みの分割変更は下記を参照してください。

### 照明・独立放射の保存と再開

同じ `--stop-after N --checkpoint NEW_DIRECTORY` と `--resume CHECKPOINT` を使います。ただし、`illuminate` と `radiate` の **Nは光の時間ステップ番号**、`feedback` のNは電子の時間ステップ番号です。例えば次の例は、光13更新で保存し、別の準備済み出力先で14更新目から継続します。

```sh
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py illuminate PREPARED_A \
  --runtime MY_INPUT/runtime.json --stop-after 13 --checkpoint NEW_LIGHT_CHECKPOINT
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py illuminate PREPARED_B \
  --runtime MY_INPUT/runtime.json --resume NEW_LIGHT_CHECKPOINT
```

PREPARED_A/Bは同じ入力から準備し、それぞれの実行段階の出力フォルダがまだ存在しない場所を指定します。入力と計算ライブラリは保存時と同じものを使います。保存にはE/H・LD・PML・電流源の進行状態、観測面と分子領域の取得済み配列を含めます。放射では同じ `molecule/observations.npz` を用意し、ファイルのSHAを照合します。再開時はこの履歴から再開区間の電流を設定しますが、過去の光・電子ステップは再計算しません。最終出力は保存前の観測値も含みます。

`radiation_control="difference"` は分子あり／なしの場の差を取る後処理で、時間発展がないためこの保存オプションは使いません。独立放射の入力設定を使う場合だけ `radiate` を保存できます。`record.json` に復元した光ステップ番号と今回進めた更新数を記録します。


照明・独立放射は、FDTD2ランクで光13更新保存→別プロセス再開→324更新までを検証しました。3出力アーカイブの28配列は連続実行とビット一致しました。電子区間の途中からの再開を含みます。この条件のソフトウェア検証であり、物理的収束や任意構成を保証しません。


照明・独立放射の保存／再開は、sdistから構築・導入したwheelでも同じ2ランク条件で確認し、28配列すべてが連続実行とビット一致しました。光13更新から復元し、残り311更新だけを実行しました。

### MPI分割を変えて再開する

準備済みの物理入力は変更せず、`feedback`の実行時に`--field-grid PX PY PZ`と`--molecular-grid PK POB PX PY PZ`を指定します。指定しない場合は準備時の配置を使います。分子のPKは1です。起動ランク数は場の積と分子の積の和に合わせます。実際の配置は`feedback-parallel.json`に記録されます。

```sh
mpiexec -n 3 python tools/demo_local_molecular_feedback_mpi.py feedback NEW_DEMO_DIRECTORY \
  --runtime MY_INPUT/runtime.json --resume NEW_CHECKPOINT \
  --field-grid 1 2 1 --molecular-grid 1 1 1 1 1
```

80更新の接続例で、場6＋分子2ランクの40更新保存を、場2＋分子1ランクへ直接復元し、残り40更新だけ実行しました。同じ3ランクでの80更新連続実行と全25配列がrtol=2e-10／atol=2e-12で一致しました。MPIの加算順序が変わるためビット一致とは区別します。構造・材料・光源・時間刻み・計算ライブラリを変える機能ではありません。他の分割・XCや物理精度を包括保証しません。

配布版でもsdistからwheelを構築・導入し、同じ8→3ランク再開を確認しました。全25配列が上記許容誤差内で一致しました。

## 9. 適用範囲と、利用者が確認すること

- 戻す源は電気双極子近似です。分子内の電流分布、高次の多重極や磁気双極子からの放射は返しません。
- 分子自身の直接の真空自己場を差し引くため、真空中の放射反作用・自然放出は含みません。
- 分子は固定イオン・PZです。分子の位置は真空中にあることを前提とします。
- 格子・時間・計算箱の収束は確認していません。物理的な結論に使う前に、少なくとも次を変えて、分子のE/H・分極・電子数・J・E仕事を比べてください。
  - 電子と光の時間刻み
  - 細格子の幅と範囲
  - 吸収境界までの距離
  - 分子周りの受け渡し点の数と間隔
- 動画が滑らかなことは収束の根拠になりません。最終的に結果を採用するかどうかは利用者が判断します。
