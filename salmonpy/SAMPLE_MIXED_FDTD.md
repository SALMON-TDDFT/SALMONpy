# 代表例：LD領域とSBE・TDDFTを含む3次元FDTD

## 1. この例で示すこと

FDTDの材料領域をLDで更新し、選んだマクロ点をSBEとTDDFTで扱います。場1ランク＋SBE1ランク＋TDDFT内部2ランクの計4ランクです。少数点の接続確認であり、全空間をTDDFTで計算する例ではありません。

## 2. 入力ファイル

`BUILD_JSON`は場とTDDFTを呼べる計算ライブラリのビルド記録、`SERIAL_RUNTIME`は独立比較用の対応シリアル計算プログラム、`GS_BUNDLE`は周期Si/PZの保存GSとRT入力です。これらの実在するパスを指定し、架空のパスのまま実行しないでください。既存GSを再利用します。

材料の配置は`--layers`、物質ごとの入力は`--tddft-materials`のJSONで変更できます。書式と準備は[混在計算](COUPLED.md)を参照してください。初回は既定配置を使い、材料の追加と並列分割の変更を同時に行わない方が比較しやすくなります。

LD／SBE係数、光源、形状、格子幅、境界条件はJSONで指定できます。まず次のコマンドで入力だけを書き出します。MPIや計算は開始しません。

```sh
python -m salmonpy.examples.mpi_mixed_native --write-input NEW_CONDITIONS.json
```

編集後は計算コマンドに`--input NEW_CONDITIONS.json`を追加します。`parameters.field`にLD材料・形状・光源、`parameters.sbe`にSBEの固有値と行列要素を指定します。行列は実部と虚部を別配列で指定します。形状の材料番号は`ld_materials`の並び順（1から）に対応します。材料の名前は利用者が指定できます。`--layers`は材料名による並び・厚み、`--tddft-materials`は保存GSと電子の並列分割を指定します。数値の単位は原子単位です。

`parameters.cli`には更新数・刻み・格子点数などの既定値を設定できます。明示したコマンド引数を優先します。各辺の格子点数は、このサンプルでは40以上の偶数です。使用したJSONと主要な実行条件は出力先の`conditions.json`に保存されます。異なる条件の保存状態を組み合わせて再開しないでください。

## 3. 手順

入力と対応機能を既存の入力監査で確認してから、計算ノードで明示実行します。このコマンド自体は準備専用ではありません。`NEW_OUTPUT`は新しい出力先へ置換してください。

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 4 python -m salmonpy.examples.mpi_mixed_native BUILD_JSON SERIAL_RUNTIME GS_BUNDLE NEW_OUTPUT --steps 128 --dt .003
```


`BUILD_JSON`の共有ライブラリと、`SERIAL_RUNTIME`の比較用実行ファイルの両方を使います。後者は完了後の独立比較に必要です。既存GSから計算し、新しいSCFは行いません。一般のファイル監査は、GS・MPI・計算プログラムの互換性まで保証するものではありません。

## 4. 条件

接続検証の条件は場40×40×40、格子幅2原子単位、128更新、dt=0.003原子単位です。場ランク内にDrudeとLorentzの小領域があり、SBE点とSiのTDDFT点を別に置きます。電子初期状態はPZ、16³格子、2×2×2 k点の既存Si GSを使った記録です。これを実物質の推奨精度として流用しません。各ランク1スレッドです。

## 5. 出力と図

完了後の`result.json`で`status="passed"`を確認します。`response.npz`には`point_ids`、`A_over_c`、`E`、電荷電流密度`j`と独立比較`serial_replay`があります。応答配列は（更新番号、物質点、xyz成分）の順です。

以下を`plot_mixed.py`として保存し、matplotlibのあるPythonで実行すると、点ごとのA/c・E・電流と独立比較を描けます。保存データを読むだけで、MPI・GS・ソルバーは起動しません。

```sh
MPLBACKEND=Agg python plot_mixed.py COMPLETED_OUTPUT NEW_FIGURE_DIRECTORY
```

```python
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

run = Path(sys.argv[1])
output = Path(sys.argv[2])
record = json.loads((run / "result.json").read_text(encoding="utf-8"))
if record.get("status") != "passed":
    raise ValueError("Use a completed run with result.json status=passed")
with np.load(run / "response.npz", allow_pickle=False) as saved:
    point_ids = saved["point_ids"].copy()
    data = [saved[name].copy() for name in ("A_over_c", "E", "j")]
    reference = saved["serial_replay"].copy()
output.mkdir(exist_ok=False)
steps = range(1, len(data[0]) + 1)
fig, axes = plt.subplots(len(point_ids), 3, squeeze=False, figsize=(12, 3 * len(point_ids)), layout="constrained")
for row, point in enumerate(point_ids):
    for column, (values, label) in enumerate(zip(data, ("A/c", "E", "charge current j"))):
        ax = axes[row, column]
        for component, name in enumerate("xyz"):
            line = ax.plot(steps, values[:, row, component], label=name)[0]
            if column == 2:
                ax.plot(steps, reference[:, row, component], "--", color=line.get_color(), alpha=0.6, label=name + " reference")
        ax.set(title=f"point {point}: {label}", xlabel="Accepted step number", ylabel="Atomic units")
        ax.grid(alpha=0.2)
        ax.legend(fontsize="small")
fig.savefig(output / "fields-and-current.png", dpi=160)
plt.close(fig)
```

横軸は受理した更新の番号です。A/cと新しい電流は電子更新後、Eは対応するFDTD更新後の値で、物理時刻は半ステップ異なります。時刻で重ねる場合は[結合の時刻番号](COUPLED.md)を確認してください。図の一致は接続の確認であり、スペクトルや物性の収束判定ではありません。

## 6. 費用

Apple M5 Pro・64 GiBのMac、4 MPIランク・各1スレッドでの短い実測です。場40³、電子16³、dt=0.003の接続例であり、実物質の推奨精度ではありません。

| ジョブ | 経過時間 | 同時RSS合計の最大観測値 |
|---|---:|---:|
| 連続128更新 | 13.2秒 | 0.65 GiB |
| 64更新で保存 | 3.7秒 | 0.56 GiB |
| 64から復元して128まで | 10.4秒 | 0.71 GiB |

完了ジョブの時間・メモリには独立応答との比較ワーカーも含みます。RSSはランチャーと子孫の同時点の合計で、共有ページを重複計上します。物理RAM使用量ではなく、サンプル間の待ち時間は0.02秒（実測間隔の最大は約0.063秒）で、短いピークを見逃す可能性があります。

復元候補が揃った区間を検証用に2秒保持した別実行では、53サンプルの最大値が0.55 GiBでした。これは再開ジョブ全体の最大値とは異なります。待機を加えた実行時間を通常性能へ混ぜず、単回の値を他条件へ比例換算しないでください。通常再開・候補保持付き再開とも、出力は連続実行とビット一致しました。

## 7. 確認できている範囲

既存の128更新の記録では、電子内部1／2ランクの最大差はA/cで1.20e-20、Eで4.34e-19、電流密度で7.66e-19原子単位以下でした。SBEは独立した直列応答と完全一致し、TDDFTも独立シリアル応答と許容誤差内で一致しています。LDを除くと場と電子電流が変わることも確認されています。これらは接続・実装の確認であり、物性収束や大規模性能の保証ではありません。

## 8. 保存と再開

同じコマンドに`--direct-save-at 64`を加えると64更新で内部状態を保存して停止します。新しい出力先を使い、全128更新・同じ入力・対応ライブラリ・同じMPI構成を保って`--direct-resume 保存先/direct-checkpoint`を指定します。`--compare 連続実行の出力先`で保存履歴を比較できます。

`result.json`の`restored_step`と`native_steps_this_job`で、復元した番号と今回だけの更新数を確認します。`--save-at`／`--resume`は経過分を再計算する別方式なので、再計算なしの再開には使いません。現在の形式・対応XC・失敗時の保証は[混在計算](COUPLED.md)の直接保存節を確認してください。

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 4 python -m salmonpy.examples.mpi_mixed_native \
  BUILD_JSON SERIAL_RUNTIME GS_BUNDLE CONTINUOUS_OUTPUT --steps 128 --dt .003
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 4 python -m salmonpy.examples.mpi_mixed_native \
  BUILD_JSON SERIAL_RUNTIME GS_BUNDLE SAVED_OUTPUT --steps 128 --dt .003 --direct-save-at 64
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 4 python -m salmonpy.examples.mpi_mixed_native \
  BUILD_JSON SERIAL_RUNTIME GS_BUNDLE RESTORED_OUTPUT --steps 128 --dt .003 \
  --direct-resume SAVED_OUTPUT/direct-checkpoint --compare CONTINUOUS_OUTPUT
```

## 9. 適用範囲と利用者が確認すること

3次元FDTDでも必要な場所だけにTDDFTを置けます。TDDFT点が多い場合は、計算量とメモリの見積もりに注意してください。次元や応答モデルは物理・目的に合わせて選びます。電子格子・k点・電子と光の時間刻み、境界条件、観測量の収束は別に評価してください。保存則・比較図を判断材料にし、物理的な採否は利用者が決めます。
