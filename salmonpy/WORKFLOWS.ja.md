# SALMONpyの基本操作

MPI配置を決める前に確認する項目は[ハイブリッドの対称性と交換方式の選択](RESEARCH_WORKFLOWS.md#hybrid-selection)を参照してください。
交換FFTの両見積もりを提示し、有効な明示指定を優先します。予測差10%以内では選択を確認して再監査します。

[English](WORKFLOWS.md)

形状の確認、波形作成、入力の書き出し、保存済み出力の解析は、新しい研究計算とは別の操作です。研究計算では条件・比較する量と図・資源・停止点を提案し、人間の確認後に実行します。新しくGSを計算した後は、保存と残差図を示して一旦停止します。[研究Workflow](RESEARCH_WORKFLOWS.md)と[計算前の準備](PREPARATION.md)も参照してください。

A/cと電流Jの観測CSVは[研究Workflow 4](RESEARCH_WORKFLOWS.md)に従い、ローカルで一括記録し、正常終了後に検証して転送します。

## 形状と物質IDの確認

```python
from salmonpy.geometry import Grid, Shape, Geometry

grid = Grid(counts=(32, 32, 32), spacing=(2., 2., 2.))
geometry = Geometry(grid, (Shape('ellipsoid', size=(8., 8., 8.)),))
material_ids = geometry.material_ids()
xy = geometry.slice(axis=2, index=16)
```

これは形状のプレビューで、FDTDや電子状態の計算を始めません。座標と格子幅はbohr、`Shape.size` は半径ではなく直径・全幅です。0は真空、物質IDは1から始まります。後から置いた形状が先のIDを置き換えます。この形状入口は軸方向の箱・楕円体を扱い、任意回転を推定しません。

材料格子の点とYee格子のE/H成分位置は異なります。プレビューの点を全成分の同位置観測と解釈しません。[材料と格子](FDTD_MATERIALS.md)で使う計算経路を選びます。数値は操作例で、実材料の収束済み設定ではありません。

[接合位置と6辺の検査例](FDTD_MATERIALS.md#crystal-contact)を参照してください。

**入射電場の確認**　伝播方向に直交する2軸の両面を確認します。側面にPML・PECがある場合や照射条件が不明な場合は結合前に局所波形を確認します。周期境界でも振幅の一致は保証されません。入射場で規格化するときは物質と誘起電流だけを除き、光源・格子・境界・PML・時間刻み・観測位置・標本間隔・時間窓を固定します。対象領域で振幅・位相・空間一様性を比較し、直線偏光では実測ピーク max|ê·E_vac(t)|、周波数別には励起帯域内の対応する複素スペクトルを使います。波形・単位・公称振幅・振幅比を記録し、条件変更時は再測定します。光源なしの自己場や構造を残した背景場は入射参照に使えません。

![TiO₂ の右端は −5 bohr。中心が 0 の Si は、接合面の Ex を含む6辺を担当。](yee-contact-ja.png)

## FDTD入力の準備と実行

```python
from salmonpy.fields import AcosPulse
from salmonpy.fdtd import FDTD, Dielectric, PlaneWave

pulse = AcosPulse(amplitude=.001, omega=10., duration=.05)
calculation = FDTD(
    geometry, materials=(Dielectric(epsilon=2.),), dt=.001, steps=200,
    source=PlaneWave(pulse, axis=0, position=-12.),
)
print(calculation.input_text())
# 条件と必要な比較を確認した後にだけ実行する：
# result = engine.run(calculation, 'NEW_OUTPUT')
```

上の`geometry`を使い、入力を表示するところで終了します。例示値を研究条件として採用しません。この`FDTD`は一様格子の実行ファイルを使う入口です。対応する計算プログラムと記録済みSHA256を[実行環境の準備](RUNTIME.md)で確認します。`run`は計算を開始する操作で、新しい保存先を指定します。

この入口の境界・光源・観測条件を、座標指定`FDTDState`／`MPIFDTDState`へ流用しません。後者は対応wheelの計算ライブラリを使います。PMLの幅、周期境界、光源と物質の位置、CFL、観測面の対応は[材料と境界](FDTD_MATERIALS.md)で確認してください。

## 計算を始めずに光パルスを作る

```python
import numpy as np
from salmonpy.fields import AcosPulse, sample_pulses

pulses = [AcosPulse(.01, .2, 100., start=10.)]
A = sample_pulses(pulses, np.arange(0., 120., .1))
E = A.electric_field()
```

Aは原子単位のA/cで、E=−d(A/c)/dtです。時刻も原子単位、CEPは周期単位です。`electric_field()`は隣接Aの後退差分を区間平均Eとして新しい端点の時刻に置き、初期Eを作りません。AとEの行数・時刻は同一とは限りません。

`amplitude`は包絡線の尺度で、電場の最大値をそのまま指定する量ではありません。`A.write_salmon('NEW_PULSE.data')`は明示的なファイル出力です。入力ファイル補間の範囲外と最終端点では0になるため、書き出すAの両端を0にしてください。複合パルスのファイル入力が全FDTD入口で使えるとは限りません。[場の規約](FIELDS.md)を確認します。

## k点FFTとハイブリッド汎関数の選択

1. [DFT設定](DFT_CONFIG.md)で境界条件、汎関数、占有数、擬ポテンシャルを確認します。SOCでは全元素に完全相対論的UPFを用い、スカラー基底状態の流用は避けます。
2. 周期系のSOC＋PBE0または対応するLibxc混成GGAの新規SCFでは、CPU、整数占有、全k点、k点分割のみ、電子数と同数の状態を指定します。分子SOCとハイブリッド汎関数の併用はVV10を含めて開発版限定です。公開版の分子ハイブリッド計算はスカラーのみ対応します。
3. HSE06は専用の高速経路を使います。[対称性の条件](FAST_HSE_SYMMETRY.md)とライブラリの機能を確認します。Pythonの NativeFastHSEBackend でSOCを使える範囲は、対称性縮約なし・単一状態・factor off の初期化までです。合成試験でのスピノール対称性演算と本番の時間発展は区別してください。

## 結晶TDDFTをPythonから呼ぶ

このタスクの`TDDFTInitialState`は、周期結晶をA/cで駆動し、電荷電流を返す別プロセス型の入口です。「独立した状態」は孤立分子の意味ではありません。分子のE／空間E/H駆動には[孤立系TDDFT](ISOLATED_TDDFT.md)を使います。

元の入力・擬ポテンシャル・対応するGS再開データをまとめた束と、対応する計算プログラムが必要です。新GSは保存・残差図・人間の確認を済ませてから使います。読み込み時に元のGSの物理的収束を認定しません。

```python
from salmonpy.fdtd import SalmonExecutable
from salmonpy.tddft import TDDFTInitialState

# 記録済みSHA256の計算プログラム、確認済みの保存GSを明示する。
# engine = SalmonExecutable(executable_path, validated_sha256)
# with TDDFTInitialState.from_salmon(
#     'reviewed-bundle', 'rt.inp', executable=engine, max_steps=100,
# ) as initial:
#     with initial.new_state(dt=reviewed_dt) as state:
#         charge_j = state.step(reviewed_A_over_c)
```

`new_state`から実行を始めるため、例は呼び方だけを示しています。返された電荷電流を生の物質電流と取り違えて再反転しません。この入口のPZ／TB-mBJ／Libxc-PZ/PBE、固定イオン、非スピン偏極、中点伝播、単一MPIランク等の条件は[英語の詳細](WORKFLOWS.md#tddft-called-directly-from-python-with-isolated-state)を参照します。共有モデル・SOC・ハイブリッドの別入口まで一括で同じ制限と解釈しません。[共有TDDFT](SHARED_TDDFT.md)と該当する専門タスクを確認します。

## 保存データのスペクトル解析

```python
from salmonpy.analysis import read_table, spectrum

table = read_table('obs1_at_point_rt.data')
spec = spectrum(table.column('Time'), table.column('E_z'), window='hann',
    time_unit=table.units[table.columns.index('Time')],
    value_unit=table.units[table.columns.index('E_z')])
```

既存の観測表を読み、計算プログラムは起動しません。時刻は等間隔が必要で、単位の自動換算や欠測補間は行いません。変換は実際の時刻原点を含む`dt*Σ(w*x*exp(+iωt))`で、非負周波数だけを返します。DC除去、窓の利得補正、片側スペクトルの2倍化はしません。

これは信号のスペクトルであり、誘電関数・伝導率・HHG放射強度へ自動変換した量ではありません。先頭1標本のインパルスはHann窓で消えるため、その入力には`window="none"`を明示し、駆動場と有効マスクを確認します。窓・観測時間への感度、テンソル抽出は[光学軌跡の解析](OPTICAL_TRAJECTORIES.md)と[LD・光学応答](LD.md)を参照します。再開前後の表は[出力の説明](OUTPUTS.md)に従って扱います。
