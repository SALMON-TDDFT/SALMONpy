# FDTDの独自材料と界面

[English](FDTD_MATERIALS.en.md)

検証済みv2計算プログラムで、`python -m salmonpy.examples.fdtd_layers MANAGED_RUNTIME NEW_DIRECTORY`
を実行します。1プロセス・1スレッドの人工的な有限サイズ二層の例であり、収束した無限多層膜の光学計算ではありません。

等方的な分散材料は `LorentzDrude(plasma_frequency=..., strength=[...], resonance=[...], damping=[...])`
で定義します。すべて原子単位で、周波数・減衰率は角周波数です。材料ごとに極数を変えられ、共鳴周波数0がDrude極です。
定数の等方媒質には `Dielectric(epsilon=..., mu=..., conductivity=...)` を使います。
別コードの係数を移す前に[LDの規約](README.md)を確認してください。係数は利用者が検証したものを指定します。
実験値への明示的なフィッティングはLD/OPTICAL_DATAを参照してください。収束保証はありません。サンプル係数は人工的なものです。

材料をタプルとして `FDTD` に渡し、形状の材料ID 1は最初の材料、2は次の材料に対応させます。0は真空です。
直方体と楕円体を組み合わせられます。IDの変更時は材料タプルと形状のIDを同時に変更してください。
形状が重なる格子では後の形状が優先されますが、材料IDの大小に物理的な優先順位はありません。
生成される材料IDのcubeを確認し、真空PMLから材料を離して、格子幅と時間刻みの収束を調べてください。
現在の上限は200材料、各LD材料100極、1000形状です。

`Geometry.material_ids()` はセル中心で判定した `(nx,ny,nz)` のプレビューです。
座標を指定したFDTDの `calculation.material_ids` は `(3,nz,ny,nx)` で、
先頭の成分はEx・Ey・Ezの順です。形状はそれぞれの電場成分の位置で判定されるため、
界面付近ではセル中心のプレビューとIDが異なることがあります。
プレビューの軸順を変えるだけで電場用の材料配置を作ることはできません。

形状の格子への割り当てと、PML・光源付近の物質の有無の確認は入力準備です。
時間発展やジョブ投入は開始しません。境界の検査のために全領域の材料ID配列を
生成する必要はありません。

既定の界面には、異種分散モデルを平均化しない、座標で決まる階段状の割り当てを使います。

- 電場の辺の両端が非真空なら、座標が小さい側のセルの材料モデル全体を使用します。どちらかが真空なら、従来の真空界面の係数を維持します。
- 磁場の位置では、固定した空間順序で最初の非真空セルを選びます。Hxでは `(i,j,k)`、`(i,j+1,k)`、`(i,j,k+1)`、`(i,j+1,k+1)` の順、HyとHzも対応する横断面で同様です。すべて真空なら真空係数です。
- 計算処理MPIの初期化時に材料格子の面・辺・角を通信します。E/HとLDの時間更新順は変更しません。

検証対象の単一材料・真空の結果は従来と一致します。異種材料界面では旧来のID優先処理から結果が変わります。
サブピクセル精度、回転に対する不変性、収束次数の改善を保証する方法ではありません。
観測点の従来形式のログに出る材料パラメーターは隣接する**セル**の値で、補間される電場の辺の有効係数ではありません。

複数材料の実行では旧v1計算プログラムを拒否します。v2を明示的に取得・ビルドしてください。importでの自動ビルドはありません。
`salmonpy-run.json` の `interface_assignment` に方式を記録します。各 `run` は独立した計算状態を作ります。
材料係数や時間刻みを変えるときは新しい計算を作成します。

バッチAPIはLDと定数誘電体を扱い、対応する計算プログラムでは後述の相反テンソルと横方向周期境界も使えます。
任意の電流コールバックや生の光学定数表、TDDFT/SBE材料を、このバッチ用材料タプルへ直接渡すことはできません。
光学定数は対応するLD模型へフィットし、電子計算は別の結合入口を使います。斜め入射への対応を意味しません。
PythonからMPI FDTDを起動する入口は下記を参照してください。
TDDFT/SBEのA→J入口および既存A形式のマルチスケール計算は別の機能です。


<a id="crystal-contact"></a>

## CP・LD領域と結晶TDDFT点を真空層なしで接合する

接合面は材料IDを割り当てる前に物理座標で定義します。x に垂直な面では、
Ex の x 座標は隣り合う節点の中点、Ey・Ez の x 座標は節点そのものです。
不等間隔格子では左右それぞれのセル面座標から中点を求めます。

以下は単位を bohr とした例です。TiO₂ は −45 ≤ x < −5、Si の応答点は
x = 0、隣の節点は −10 と +10 です。Si の双対セルは x 方向に −5 から +5
まで広がります。左端の −5 を接合面とし、面上の法線電場は Si が担当します。

| 成分 | TiO₂ を割り当てる x 座標 | Si の電流を結合する辺の x 座標 |
|---|---|---|
| Ex | −45、−35、−25、−15 | −5、+5 |
| Ey・Ez | −40、−30、−20、−10 | y・z 各方向の両側とも 0 |

![TiO₂ の右端は −5 bohr。中心が 0 の Si は、接合面の Ex を含む6辺を担当。](yee-contact-ja.png)

同じ厚さ 40 の膜を [−40, 0) に置くと、−5 の Ex が TiO₂ と重複します。
この例では膜を 5 bohr 左へ移しました。接合位置が物理条件で固定されている場合は、
格子と応答点を接合面に合わせてください。膜の両端、応答点、格子間隔、観測点までの距離を記録します。
ここでの接合は電磁場を介した結合であり、界面を越える電子移動は扱いません。

z 偏光でも、起動前に各応答点につながる全6辺が PML 外で材料ID 0 であることを確認します。
ID 0 はその辺で背景の CP・LD 応答を使わない指定です。物質間に空のセルを挟む必要はありません。
以下は内部節点での材料IDの検査例です。添字は 0 始まりです。

```python
def check_contact(ids, point):
    i, j, k = point
    _, nz, ny, nx = ids.shape
    if not (0 < i < nx and 0 < j < ny and 0 < k < nz):
        raise ValueError("expected an interior crystal point")
    for d in range(3):
        for offset in (-1, 0):
            edge = [i, j, k]
            edge[d] += offset
            x, y, z = edge
            if ids[d, z, y, x] != 0:
                raise ValueError(f"material overlap on E{'xyz'[d]} at {edge}")

check_contact(calculation.material_ids, (24, 2, 2))
```

PML の検査は別途行います。例の点番号は格子の原点に応じて変わります。

## MPI FDTDの各ランク内で多数のLDを管理

FDTDは元々SALMONでMPI並列化されています。今回のAPIは既存の空間分割を指定するもので、新しいMaxwell並列化ではありません。
各FDTDランクが担当する電磁場格子とLDのP/J/Q履歴を保持し、材料IDごとに係数を選びます。
一つのランクに複数種類の材料と多数のLDセルを置け、LDセルごとの専用MPI群は不要です。
既存の半陰的なE/LD/H更新順を維持し、別のA端点駆動LDサービスはこの計算には使いません。

```python
from salmonpy.fdtd import FDTDMPI, SalmonExecutable
solver = SalmonExecutable.from_mpi_build("MPI_BUILD_DIRECTORY/build.json")
result = solver.run(calculation, "NEW_OUTPUT", mpi=FDTDMPI((2, 2, 1)), threads=1)
```

mpiexecや初期化済みmpi4pyの内部ではなく、新しい直列Pythonプロセスから実行します。
FDTDMPIの3整数が空間分割、その積がMPIランク数です。既定の `launcher=("mpiexec",)` は呼び出し元プログラム用の引数タプルへ変更でき、シェル展開は行いません。
各方向に最低2セル/ランクが必要です。MPI起動の対象は現在macOS/Linuxです。

`python -m salmonpy.runtime build` にUSE_MPI=ONと呼び出し元プログラムのMPI C/Fortranコンパイラを指定して明示的に構築します。
RUNTIME.mdに従い、ビルド並列数はメモリ・CPU予算で選んでください。完成時のビルド記録とバイナリのハッシュでMPI対応を確認します。
対応情報のない古い記録は再ビルドが必要で、CMakeCacheの書き換えだけではMPI対応になりません。配布済み直列計算プログラムはMPI版ではありません。
別の手段で監査済みの実行ファイルを用意した場合、低水準の `SalmonExecutable(...,mpi_enabled=True)` は呼び出し側による明示的な対応表明です。
バイナリの自動判定ではありません。

`salmonpy-run.json` に起動引数、ランク分割・数、スレッド数、完了・失敗・中断を記録します。
時間上限・中断時はローカルの起動プロセス群を停止しますが、遠隔ノードの後始末はMPI/スケジューラの起動機能にも依存します。
出力先はジョブごとに分けます。threadsはOpenMP設定で、別設定のBLASスレッドがあればCPU予算へ含めてください。

```sh
python -m salmonpy.examples.fdtd_mpi_layers MPI_BUILD_JSON NEW_DIRECTORY --grid 2 2 1
```

例は1・2・3極の人工的なLD三材料を使い、材料セル数を表示します。メモリ使用量は未測定です。本計算の規模決定には資源見積もりと収束確認が必要です。

TDDFTなどの電子応答をE/Hへ返すには、別の[Pythonから直接呼ぶFDTDと電子計算の結合入口](COUPLED.md)を使います。上記のバッチAPIの材料リストへTDDFTを渡す方式ではありません。

## 横方向周期のスラブ

`Boundaries(('pml','pml','periodic','periodic','periodic','periodic'))`でx方向をPML、y・z方向を周期境界にできます。周期指定は同じ軸の両面へ設定し、周期位相0で接続します。座標と材料IDプレビューは従来の中心原点を維持します。Fortranの場用通信が各軸の境界を使い、電子状態計算の周期設定を変更しません。PMLに接する材料への既存検査も維持します。旧計算プログラムではなく、この軸別境界に対応した計算プログラムを用意してください。

`python -m salmonpy.examples.fdtd_periodic_slab RUNTIME NEW_OUTPUT`は誘電体、`--ld`付きはLDスラブです。Fresnelの複素透過率との比較は明示的な`tools/test_fdtd_periodic.py AUDITED_MPI_BUILD_JSON NEW_RESULTS`で行います。計算はFortran、フーリエ和と解析式は検証用Cで評価します。256×8×8、1／2ランクの検証で、3周波数の相対複素誤差は誘電体で最大約0.0554%、LDで約0.0375%でした。横方向の観測点と1／2ランクの結果も一致しています。これは指定した合成スラブの検証であり、任意材料や全条件の精度保証ではありません。現在の共通格子初期化には細いMPI分割での最小領域制約が残るため、この例は横8格子を使います。

背景誘電率は `LorentzDrude(..., epsilon_infinity=2.25)` で指定できます。既定値1の結果は維持します。非単位背景でもimpulseの時間発展は継続し、旧規格化スペクトルだけを警告して省略します。PlaneWaveの背景を含む伝播、CFL、P/JとDの区別は [LD.md](LD.md) を参照してください。

フィットしたLDのvalid_frequency_rangeも保持します。帯域外のキャリアや広帯域impulseは警告だけで継続します。パルス全体の帯域確認はLD.check_excitationへ利用者が用意したEスペクトルを渡してください。

## 全モード共通の等方テンソル設定

`model.tensor_config` / `config.tensor_config` は独立1成分のLDTensorModelConfigを返します。
epsilon_ij=epsilon*delta_ijです。LorentzDrude.from_config(tensor)、FDTDのmaterials、
LDMaterialProviderで共通に受け取ります。三次元E/Hに限定する方針は撤回しています。
permittivity_tensor(omega)は読み取り専用の複素(...,3,3)配列です。旧scalar入口も保持します。
FDTD.tensor_materialsと実行記録で表現を確認できます。Pythonから直接呼ぶFDTDは等方・独立対角・相反非対角テンソルに対応しています。単独／MPI物質応答の独立対角・非対角更新は下記の実装を参照してください。酸化物と仮定・帯域はOPTICAL_DATA.mdを参照してください。

## 対角テンソルFDTDと波長板

格子xyzに主軸が沿う `TensorLorentzDrude` をFDTDのmaterialsへ渡せます。
各軸の背景・極重みから、EとLD電流の半陰的係数をFortranが作ります。
P/J/Qの更新順とYee格子の物質界面割当は従来どおりです。
相反非対角の更新も下記のとおり接続済みです。非対角成分を黙って0に置き換えません。

対角入力は `media_type='ld-diagonal'` と `salmonpy-ld-diagonal.dat` の組です。
`input_text()` だけを保存して終えず、`input_assets()` も保存してください。
通常の `SalmonExecutable.run` と `NativeEHField` は資産を自動配置し、来歴にはSHA256を記録します。
資産がない旧計算プログラムへ新入力を渡さず、明示ビルドまたは対応配布を利用します。
scalarのepsilon_em/f_ldは先頭軸の互換情報で、完全な対角値はこの資産にあります。
元の等方入力は資産を持たず、従来と同じ入力・演算経路です。

```sh
# 既定はプレビューのみ。管理ノードでこの確認後に計算が自動開始されることはない。
python -m salmonpy.examples.fdtd_waveplate BUILD_JSON NEW_DIRECTORY --plate quarter
# 計算資源を確保した環境で明示的に開始
python -m salmonpy.examples.fdtd_waveplate BUILD_JSON NEW_DIRECTORY --plate quarter --run
# 半波長板、または空間・時間の細分化
python -m salmonpy.examples.fdtd_waveplate BUILD_JSON OTHER_DIRECTORY --plate half --run
python -m salmonpy.examples.fdtd_waveplate BUILD_JSON REFINED_DIRECTORY --spacing 4 --run
```

サンプルはn_x=1.5、n_y=2の人工的な無損失板です。実物質の光学精度検証ではありません。
`analysis.waveplate_diagnostic` は、全パルスと反射の減衰が入ったE時系列から
指定角周波数の複素振幅と正規化StokesをFortranで計算します。
比較先は真空中の平行平板・垂直入射・等振幅同位相の入射で、界面Fresnel反射と
多重反射を含みます。単なる幾何学的位相差との比較ではありません。
S3=2 Im(Ex conj(Ey))/S0、フーリエ規約exp(+i omega t)を明示します。
一つの周波数での検査であり、パルス全帯域や実物質の収束保証ではありません。
非単位背景／対角LDのimpulseでは、伝播とraw出力を続け、従来のscalar光学規格化は省略します。

phasorは台形則によるフーリエ積分で、単位はE(au)×時間(au)です。パルスのピーク振幅ではなく、偏光の評価には規格化した比を使います。

## 相反非対角Pythonから直接呼ぶFDTD

実験室系のSPD背景行列epsilon_infinityと、極ごとのPSD強度行列を持つ
TensorLorentzDrudeを渡します。共鳴・減衰は極の行列成分間で共通のスカラーです。
反対称な磁気光学応答は対象外です。FDTDのE/H更新計算処理の一次元相当・二次元相当・
三次元の構造で同じ材料表現を使います。別のmaxwell.pyのAのみの場へ異方性背景を
追加する機能ではありません。非ゼロBloch位相は新しい演算子では未対応です
（Python FDTDにはその指定口はありません）。

完全テンソルはmedia_type='ld-tensor'とsalmonpy-ld-tensor.datを使い、バッチと
NativeEHFieldの両方で自動配置します。対応計算プログラムと資産SHA256を確認します。
独立な6成分を保持し、位置の異なるYee電場を、対になる辺→節点の平均とその転置平均で
結びます。物質が所有する辺へ射影し、別物質の極履歴は混ぜません。
対角前処理付き共役勾配法でEを解き、同じ極演算子をJに加えてから従来のP・Qを更新します。
数値処理はFortranです。等方・対角入力は従来の演算経路を保ちます。

FDTD(..., tensor_rtol=1e-10, tensor_maxiter=200)で連立更新の許容誤差と回数を
指定します。有限値のまま回数に達した場合は警告して継続します。残差を確認して調整してください。
非有限演算や非正の曲率の場合は試行を拒否し、計算処理呼び出し元プログラムでは元の状態へ戻して再試行できます。
PEC固定電場は作用範囲から除きます。完全テンソルの直接チェックポイントは材料行列と
更新条件を照合し、不一致は反映前に拒否します。従来の等方・対角の保存形式は維持します。
場チェックポイントのMPI再分割を追加したものではありません。

```sh
# プレビューのみ。ソルバーも出力先も開始しない
python -m salmonpy.examples.fdtd_waveplate BUILD_JSON NEW_DIRECTORY --angle-degrees 30
# 資源を確保した環境で明示実行。入射の主軸2成分は等振幅・同位相
python -m salmonpy.examples.fdtd_waveplate BUILD_JSON NEW_DIRECTORY --angle-degrees 30 --run
```

waveplate_diagnostic(..., angle=pi/6)は実験室系Eを受け、phasorとStokesを実験室xyで
返します。位相差の報告は主軸成分間です。angleはラジアン、サンプルのCLIは度です。
パルスと反射の減衰を含む時間長が必要です。人工的なFresnel平行平板の検証であり、
実物質の精度保証ではありません。

ローカル回帰検査（CIでの必須検査にはしません）:
```sh
mpiexec -n 2 python tools/test_eh_deep_recovery_mpi.py BUILD_JSON NEW_OUTPUT --baseline --resume-midpoint --tensor
```
既存の計算処理復元検査を共用します。ソースの作業コピーと、確保した計算資源が必要です。


## LD専用：中心周波数に合わせた界面平滑化

界面係数の準備を任意で有効にします。

```python
from salmonpy.subpixel import SubpixelSmoothing
from dataclasses import replace
smoothed = replace(calculation, smoothing=SubpixelSmoothing())
# PlaneWaveではsource.pulse.omegaを参照角周波数として使います。
# Impulseには中心周波数が無いためSubpixelSmoothing(reference_omega=...)を指定します。
```

対象は明示的なLD材料を含むPythonから直接呼ぶFDTDです。一次元的・二次元的・三次元の
配置で利用できます。SBE・TDDFTや利用者のA→j状態には適用しません。
少なくとも片側がLDである界面だけを平滑化し、相手は通常の誘電体でも構いません。
LDが無い場合や磁性・導電率付き背景が未対応の場合は警告し、元の係数を保持します。
計算処理応答点の近傍は界面平滑化から除外します。電子密度や電流の規格化、
Maxwellとの結合仕様を変更する処理ではありません。

専用Fortranモジュールが直方体・楕円体の局所平面の占有率と法線を求め、
入力の中心角周波数に対応する受動的テンソル係数を初期化します。
複素界面場の補正行列を固定し、各実背景・極強度を変換します。
元の極の共鳴周波数と減衰は保ち、参照周波数では複素実効誘電率に一致します。
法線方向の調和平均・接線方向の算術平均も含みます。
複素定数誘電率や負の極強度で代用しません。差分curl、ADE漸化式、E/J/P/Q/Hの
更新順は変更せず、既存のテンソル演算部が空間依存係数を扱います。

分散媒質に対する一つの周波数での近似です。Meepと同一の実装、全帯域での
二次収束を保証するものではありません。広帯域応答と格子・時間刻みを確認してください。
角・異なる複数界面・参照周波数で特異な混合は、該当箇所で警告し階段状の係数を
保持します。材料IDの大小とは無関係にLD同士の界面も扱います。
形状が重なる場合の後勝ち規則は同じです。真空PML・PECを維持し、材料はPMLから離します。

salmonpy-subpixel.dat（版2）はrun()/NativeEHFieldが配置し、モデル・保存データの
識別情報に含めます。バッチ入力を自分で書き出す場合はinput_text()だけでなく
input_assets()も出力してください。対応する監査済み計算プログラムが必要です。
不足・破損した係数ファイルは黙って無視しません。
salmonpy-subpixel-summary.jsonに参照周波数、全体の極スロット数、除外した応答点数、
平滑化・局所代替の標本数、整合誤差、背景からの保守的な時間刻み目安を記録します。
時間刻み目安の超過は警告だけで継続します。実際の安定性は別途確認してください。
この説明ファイルの書き込みが失敗しても、警告して計算を継続します。

メモリは各材料の有効極スロット総数×担当格子数に比例し、セルごとのテンソルを
保持します。同じ共鳴周波数・減衰を持つ極も現状は統合しません。
多数のLDモデルでは計算処理の配列容量の見積もりを確認してください。
直接保存は係数も含み、不一致モデルの復元を拒否します。
この機能によってFDTDのMPI再分割再開に対応するわけではありません。

```sh
# 表示のみ。計算も出力先の作成も行いません。
python -m salmonpy.examples.fdtd_waveplate BUILD_JSON NEW_DIRECTORY --subpixel --angle-degrees 30
# 割り当て済みの計算資源内で明示的に実行
python -m salmonpy.examples.fdtd_waveplate BUILD_JSON NEW_DIRECTORY --subpixel --angle-degrees 30 --run
```

このサンプルは極強度ゼロのLD背景を用い、形状と偏光を物質フィットの精度から
分けて確認します。分散のある実験には実際の分散LDモデルを設定してください。
既定のsmoothing=Noneでは従来の階段状配置を使用します。


FDTD入力だけを保存して終える入口はprepare_fdtdです。既定ランク引数は従来どおりで、FDTDMPI.rank_argumentsとcommandでサイト固有のargvを組み立てられます。PREPARATION.mdを参照してください。runの二重MPI起動拒否は維持します。

## 波長によらない局所格子の準備

`salmonpy.geometry.plan_local_grid`は、細かくする物理領域と内外の格子幅から、
滑らかに幅を変える直交格子の座標を準備します。曲率・ギャップ・電子箱を基準に
`fine_bounds`と`fine_spacing`を指定し、波長分の細格子バッファは要求しません。

```python
from salmonpy.geometry import plan_local_grid

plan = plan_local_grid(
    bounds=[[-512, -512, -512], [512, 512, 512]],
    fine_bounds=[[-208, -80, -80], [80, 80, 80]],
    fine_spacing=(4, 4, 4), coarse_spacing=(32, 32, 32),
    max_growth=1.1,
)
print(plan['cell_counts'], plan['vacuum_cfl_dt_au'])
assert plan['uniform_solver_namelist_ready'] is False
```

長さはbohr、時間は原子単位です。計算処理はFortranで行います。
外側の端点を固定し、余った距離を最後の極小セルへ押し込まず、全体のセル数を調整します。
指定した細領域を守るため、各側に目標の細格子1セル分を加えて配置します。
これは物理的な収束を保証する余白ではありません。隣接セルの幅比の上限は
`max_growth`で指定し、1なら全体が細かい一様格子になります。

返るのは座標・セル幅・セル中心・実現した幅比・真空CFL上限の診断です。
`Grid.from_local_plan(plan)`で座標を保持する格子へ変換し、以下の`FDTD.new_state()`で実行できます。
平均幅の一様格子へ置き換えません。別の実行ファイルへ渡す一様格子namelistには対応せず、
`uniform_solver_namelist_ready=False`と`fdtd_state_ready=True`で区別します。
CFL値は実行刻みの自動選択でも、分散・テンソル媒質の安定性の認証でもありません。

```sh
python -m salmonpy.examples.local_fdtd_grid NEW_DIRECTORY --plot
```

このサンプルはJSONと任意の図を作って終了し、MPI・FDTD・DFT・TDDFTを開始しません。
`--input SETTINGS.json`で上の関数の引数をJSONとして渡せます。図の作成だけMatplotlibが必要です。
追加コンパイルやダウンロードは行いません。

図の任意依存が無い場合も格子データを保存し、警告を出して準備成功として終了します。
`report.json`で準備の成否と`preview_status`を別々に確認できます。


### 非一様格子の真空伝播を確認する

`salmonpy.convergence.run_vacuum_grid_check(plan, dt=0.005, steps=1000)` は、
指定した座標上で3次元・周期境界の真空E/H更新を実行します。
これは計算を開始する関数です。格子準備から自動では呼ばれません。
保存する例は計算を実行する場所で明示的に呼びます。

```sh
python -m salmonpy.examples.grid_propagation_check GRID.json NEW_DIRECTORY --dt 0.005 --steps 1000
```

`dt` は真空CFL上限より小さく指定します。`mode_numbers` で各方向の波数、
`seed_axis`（0,1,2）で回転の種となる成分を選びます。これは外場Aではありません。
戻り値は離散エネルギーの相対変動、E/Hの発散、観測点の履歴です。
Eはステップn、保存Hはn+1/2で、履歴のHはnに時間平均しています。
各成分の空間位置はYee格子上で異なり、`component_positions` に返します。
エネルギーは保存則検査用の離散量で、共通係数1/(4π)を省いています。

**この真空用入口は材料を扱いません。材料には下記の入口を使います。**
真空の電流パルスと任意の吸収層は後の節を参照してください。この入口のMPI・分子結合は未対応です。
`uniform_solver_namelist_ready=False` は維持します。真空検証の成功は材料を含む安定性や近接場精度の保証ではありません。


### 正の非分散誘電率を与える

`run_dielectric_grid_check(plan, epsilon=4.0, dt=0.005, steps=1000)` は、
非磁性の媒質を周期境界で計算します。数値更新・電束・エネルギーの計算はFortranで行います。

```python
from salmonpy.convergence import run_dielectric_grid_check
result = run_dielectric_grid_check(plan, epsilon=[2., 3., 4.], dt=0.005, steps=1000)
print(result['maximum_divergence_D'], result['max_relative_energy_drift'])
```

`epsilon` は実数・正の値で、等方的なスカラー、空間一様な3対角成分、
または形状 `(3,nz,ny,nx)` の配列を指定します。最後の形式は各E成分のYee位置にある値です。
セル中心の材料ID格子ではありません。界面の平均や平滑化は自動で行いません。
Exは `(x[i]+hx[i]/2,y[j],z[k])`、Eyは `(x[i],y[j]+hy[j]/2,z[k])`、
Ezは `(x[i],y[j],z[k]+hz[k]/2)` に置きます。添字はPythonの0始まりです。
入出力の軸順は成分,z,y,xで、成分配列の空間位置は共通ではありません。

初期のDを回転から作るため、界面があっても∇·D=0を検査できます。
入力係数はコピーされます。結果の `cfl_dt_au` は最小誘電率を含む保守的な上限です。
真空用の上限を材料へそのまま適用せず、指定dtをこの上限と照合します。
履歴の列8（0始まり）は∇·D、エネルギーは誘電率で重み付けした離散量です。

```sh
python -m salmonpy.examples.grid_propagation_check GRID.json NEW_DIRECTORY --dt 0.005 --epsilon '[2,3,4]'
```

大きな係数配列は `--epsilon-file EPSILON.json` で渡せます。指定しない場合は真空です。
これは計算を実行する例です。入力準備だけの例から自動で起動しません。

この入口は対角・非分散の伝播検査に限ります。LDには次の `run_ld_grid_check` を使います。
非分散の非対角テンソルには `run_tensor_grid_check` を使います。
電流源と真空PMLは後の節を参照してください。MPI・分子結合と保存／再開は未対応で、
`uniform_solver_namelist_ready=False` は維持します。
既存の一様格子FDTDの機能制限を変更するものではありません。


### 非一様格子でLDの分散・吸収を確認する

`run_ld_grid_check` は、非対角成分を含む相反LDと周期境界のE/Hを同時に更新します。
この検証用入口はwheelの計算ライブラリだけで使え、別のFDTD実行プログラムは不要です。

```python
from salmonpy.ld import LorentzDrude
from salmonpy.convergence import run_ld_grid_check
metal = LorentzDrude(plasma_frequency=.7, strength=[.4,.6],
                     resonance=[0.,.4], damping=[.08,.08], epsilon_infinity=2.)
result = run_ld_grid_check(plan, materials=[metal], material_ids=1, dt=.005, steps=1000)
print(result['max_relative_energy_balance_error'])
print(result['material_history'][-1, :5])
```

材料1は `materials[0]`、材料2は `materials[1]`、0は真空です。
`material_ids` は整数スカラー、3成分、または `(3,nz,ny,nx)` の配列です。
配列は各E成分のYee位置へ割り当てます。セル中心の材料IDをそのまま流用しません。
材料ごとに極数を変えられます。対角材料は既存の `LDTensorModelConfig` から作成できます。

LDのP・Jは初期値0です。各ステップでは、Eを更新し、物質電流を加え、
LDのP・Jを更新してからHを更新します。E・P・Jはステップn、Hはn+1/2に保存し、
履歴のHだけnへ時間平均します。電束は `epsilon_infinity*E + 4*pi*P` です。

`material_history` の列は、0:場の離散エネルギー、1:物質エネルギー、
2:減衰で失われた累積エネルギー、3:J·Eによる物質への累積仕事、
4:エネルギー収支の差、5〜7:観測点のP、8〜10:観測点のJです。
これらのエネルギー・仕事はGaussian原子単位です。列名も結果に返します。
P・Jの各成分は、それぞれ対応するE成分と同じYee位置にあります。
仕事は隣接ステップのJとEの中点値を使い、各成分の双対体積で積分します。
初期P・Jが0なので、物質への仕事は物質エネルギー＋減衰損失と照合できます。

`max_relative_energy_balance_error` は場＋物質＋減衰損失の収支、
`max_relative_material_work_error` は仕事−物質エネルギー−減衰損失の差で、
いずれも初期の場のエネルギーで規格化します。
`history` のエネルギー列と `initial_discrete_energy` は共通係数1/(4π)を除いた離散量です。
物理的な仕事・吸収量との比較には `material_history` を使ってください。

```sh
python -m salmonpy.examples.grid_propagation_check GRID.json NEW_DIRECTORY --dt 0.005 --ld-demo
```

この例は人工的な係数を使います。実材料の妥当性や収束を保証するものではありません。
電流源と真空PMLは後の節の指定で使えます。MPI・分子結合・保存／再開は、このLD用入口では未対応です。
`uniform_solver_namelist_ready=False` は維持します。通常の一様格子FDTDの対応範囲とは区別します。


### 主軸が回転した非分散テンソルを与える

`run_tensor_grid_check` は、実数・対称・正定値の誘電率テンソルで周期境界のE/Hを更新します。

```python
from salmonpy.convergence import run_tensor_grid_check
epsilon = [[2.,0.,0.], [0.,6.5,-2.5], [0.,-2.5,6.5]]
result = run_tensor_grid_check(plan, epsilon=epsilon, dt=.005, steps=1000)
print(result['tensor_max_relative_residual'], result['adjoint_work_relative_error'])
```

この例はy/z面で主軸を45度回し、主値を4と9にした人工的な非分散媒質です。
単一の3×3行列、または主格子点の `(nz,ny,nx,3,3)` 配列を指定します。
位置は `(x[i],y[j],z[k])`、添字は0始まりで、周期端の重複する上端を除きます。
これは対角用入口の `(3,nz,ny,nx)` とは位置・軸順が異なります。
周波数に依存する複素誘電率をそのまま入力する機能ではありません。

各E成分は軸方向の周囲2点から、Eの双対体積を重みとして主格子点へ平均します。
戻す際は隣接する2辺へ半分ずつ渡します。これは体積を考慮した随伴になり、
主格子点側とYee格子側の仕事が一致します。
対角係数もこの体積平均から作ります。一定の対角テンソルでは、対角用入口と同じ更新になります。
界面での近似や偏光変化の精度は、格子を細かくして別途確認してください。

`solve_rtol=1e-12` と `max_iterations=200` でEの反復解法を調整します。
回数上限で残差が目標に届かなくても、数値が有限なら警告と診断を返します。
`tensor_iteration_budget_hits` は初期化と各E更新で目標未達だった回数、
`tensor_max_relative_residual` は実際の構成式の最大相対残差です。
警告時は残差・電束の発散・エネルギー収支を確認してください。
`adjoint_work_relative_error` は試験源による仕事の差を、主格子点側の積分の絶対値和で規格化した値です。
`gather_constant_error` と `return_constant_error` は一様場の往復それぞれの最大誤差です。

```sh
python -m salmonpy.examples.grid_propagation_check GRID.json NEW_DIRECTORY --dt 0.005 --tensor-demo
```

任意の行列・場は `--tensor-file TENSOR.json` で渡せます。計算は明示的に実行し、準備から自動で起動しません。
この入口は非分散背景の検証用です。LDには `run_ld_grid_check` を使います。吸収境界・外部光源・MPI・分子結合・
保存／再開はまだ接続していません。`uniform_solver_namelist_ready=False` は維持します。


### 非対角のLDを使う

同じ `run_ld_grid_check` に、既存の `LDTensorModelConfig` から作った材料を渡します。
強度行列は実数・対称・半正定値、背景は実数・対称・正定値です。
ゼロ強度の方向も許され、人工的な小さい強度を足す必要はありません。

```python
from salmonpy.ld import LorentzDrude, LDTensorModelConfig
from salmonpy.convergence import run_ld_grid_check
model = LorentzDrude.from_config(LDTensorModelConfig(
    plasma_frequency=.7,
    strength=[[[.5,.5,0.],[.5,.5,0.],[0.,0.,0.]]],
    resonance=[.4], damping=[.08],
    epsilon_infinity=[[2.,.3,0.],[.3,3.,.2],[0.,.2,4.]],
))
result = run_ld_grid_check(plan, materials=[model], material_ids=1, dt=.005, steps=1000)
print(result['tensor_factor_relative_error'], result['max_relative_material_work_error'])
```

材料IDの形式と、P・JのYee位置は対角の場合と同じです。
各材料について、その材料が所有する辺だけを平均・戻しに使います。
非対角成分を他の材料へ混ぜたり、材料IDの大小で扱いを変えたりしません。
界面の近似精度は格子を細かくして確認してください。

テンソルを分解した補助振動子と、平均で失われる成分を表す補助振動子を持ち、
両者のエネルギーを `material_history` に含めます。返すP・JはこれらをYee格子へ戻した物理量です。
仕事は実際にEと結合したJから求め、物質エネルギー＋減衰損失と照合します。
`tensor_factor_relative_error` は、強度の分解・再構成の最大相対誤差です。
`solve_rtol` と `max_iterations`、残差と回数の診断は非分散テンソルと共通です。
有限な結果で反復回数の上限に達した場合は、警告して結果を返します。
すべて対角の材料なら、従来と同じ対角更新を使います。

```sh
python -m salmonpy.examples.grid_propagation_check GRID.json NEW_DIRECTORY --dt 0.005 --steps 20 --ld-tensor-demo
```

これは人工的な係数による周期境界の検証例です。実材料の光学定数や近接場の収束は別に確認します。
このLD用入口には電流源と真空PMLも指定できます。MPI・分子結合・保存／再開はまだ未対応です。

このサンプルの既定は20ステップの短い導入確認です。物理的な時間長は目的に合わせて `--steps` で指定します。

### 準備した格子への外部電流パルス

真空の検証計算に、固定した空間分布と時系列を持つ外部電流を指定できます。値はすべて原子単位です。
`source_profile`は3成分、または`(3,nz,ny,nx)`の配列です。各成分は対応するEのYee辺に置き、共通のセル中心値とは扱いません。
`source_samples[n]`との積が光の更新`E[n] → E[n+1]`に使う`J[n+1/2]`です。サンプル数は`steps`と一致させます。初期の源電荷はゼロで、その後の電荷を連続の式から求めます。縦成分を持つ電流も指定できます。

```python
import numpy as np
from salmonpy.convergence import run_vacuum_grid_check
# 準備済みplanを使い、計算実行が許された場所で明示的に実行します。
# result = run_vacuum_grid_check(plan, dt=.005, steps=20,
#     initial_amplitude=0., source_profile=[0.,1e-5,0.], source_samples=np.ones(20))
```

`initial_amplitude=0`で初期場をゼロにします。既定値1では従来の初期モードを残します。
Fortranで`W = Σ dt × 体積 × J × (E[n]+E[n+1])/2`を計算し、注入エネルギーは`-W`とします。源が場からエネルギーを回収するときは減少します。
`source_history`の列は累積外部仕事、注入エネルギー、境界仕事を含めないエネルギー収支、全源電荷、そこまでのGauss則残差の最大値です。
`source_charge_density`は最終電荷密度で、形は`(nz,ny,nx)`、位置は主格子の節点です。
収支では通常の時系列の離散エネルギーを`4π`で割ります。相対誤差は計算中の初期エネルギー・場のエネルギー・仕事の絶対値の最大で規格化します。源の収支の絶対誤差はHartree単位です。`initial_energy`と通常の`history`のエネルギー列の規格化は変わりません。
電荷があると`maximum_divergence_E`はゼロになりません。Gauss則には`maximum_gauss_charge_error`を使います。

保存した源は`grid_propagation_check`の`--current-source PULSE.npz`で渡せます。
NPZには`profile`と`samples`を入れ、必要ならスカラーの`initial_amplitude`も保存します。サンプルは源入力と電荷・仕事履歴を出力します。
`pml_thickness`を指定しないと境界は**周期境界のまま**なので、放射したパルスは反対側から戻ります。真空の吸収層は次節を参照してください。この入口には物質結合・MPI・再開はなく、通常FDTDの不均一格子対応を有効にはしません。

### 真空検証での吸収層

`run_vacuum_grid_check`に`pml_thickness=[[x下端,x上端],[y下端,y上端],[z下端,z上端]]`をbohr単位で渡します。片側でも厚みが正なら、その軸の両外端を完全導体（PEC）で閉じ、正の厚みの領域に分割場PMLを置きます。反対側の厚みがゼロなら、その面は吸収層なしの完全導体です。両側ともゼロの軸は周期境界を維持します。上下の層の間には真空内部を残してください。

```python
from salmonpy.convergence import run_vacuum_grid_check
# 準備したplanと、真空内部に置く電流パルスを明示的に実行します。
# result = run_vacuum_grid_check(plan, dt=.005, steps=len(samples),
#     initial_amplitude=0., source_profile=profile, source_samples=samples,
#     pml_thickness=[[64.,64.],[0.,0.],[0.,0.]])
```

FortranでEとHの実際の位置における多項式の減衰係数を求め、各微分方向の主格子幅・双対格子幅を使います。既定値は`pml_order=4`、`pml_reflection=1e-7`です。後者は**連続体・垂直入射での往復振幅の目標値**であり、実際の格子での反射率を保証しません。吸収層の厚み、格子幅、パルスのスペクトル、境界距離を変えて確認してください。
源がPMLや外端に重なる場合は警告して継続します。その領域での物理的な源・仕事の診断は未検証です。反射を測るときは初期場をゼロにし、真空内部に電流源を置きます。組み込みの初期モードは完全導体の空洞の固有モードではありません。

PML使用時、源履歴の`energy_balance_without_boundary_work`は、蓄積エネルギー変化と材料発熱、外部仕事の和です（真空では`Ufield[n]-Ufield[0]+W[n]`、Hartree）。人工的な境界損失を含む量であり、**保存誤差・物質の発熱・合否判定とは扱いません**。全収支の誤差には、後述の境界仕事を含む`balance_history`を使います。
`maximum_interior_gauss_charge_error`はPMLと外端の節点を除いたGauss則残差です。通常の`maximum_divergence_E/H`には人工的な吸収領域も含まれます。

既存サンプルには`--current-source PULSE.npz`とともに`--pml-thickness '[[64,64],[0,0],[0,0]]'`を指定できます。必要なら`--pml-order`と`--pml-reflection`も指定します。吸収層なしの計算結果は変わりません。
真空用入口は真空だけを扱います。材料用入口と真空PMLの接続は次節を参照してください。物質内部のPML、通常FDTDの状態への接続、MPI、直接再開は別の作業です。

有限のPML領域は、孤立境界の静電Poissonソルバーの代わりにはなりません。低周波・準静的な場やパルス後の残留場は、境界距離と格子を変えて別に確認してください。値が有限であることや、垂直入射の反射が小さいことだけでは、この極限の妥当性は判断できません。

### LD・テンソル物質と真空の吸収層

`run_dielectric_grid_check`・`run_tensor_grid_check`・`run_ld_grid_check`にも、上記と同じ`source_profile`・`source_samples`・`initial_amplitude`・`pml_thickness`・`pml_order`・`pml_reflection`を指定できます。これらを指定しない周期境界の更新は変わりません。

実際の物質応答はPMLと外端から離してください。節点のテンソル場は、非真空の行が参照する両隣のE辺も吸収層の外に置きます。異方性・分散物質そのものの内部に置くPMLは未対応なので、真空係数を流用せず入力を拒否します。LDでは材料ID0の真空層、節点テンソル場では材料外を単位行列にします。判定はID番号ではなく背景と極強度の実際の応答に基づき、応答が真空と同じIDは吸収層にも置けます。PMLを選んだだけで材料の配置を自動変更することはありません。

真空・材料のいずれも、電流源やPMLを指定すると`balance_history`に次の7列を返します。エネルギーはすべてHartree単位です。

| 列 | 内容 |
|---|---|
| field_energy | 離散場エネルギーを4πで割った量 |
| material_energy | LDの正の補助振動子エネルギー。非分散媒質では0 |
| material_heat | LDの減衰による累積発熱 |
| source_work | 外部電流の仕事。注入エネルギーはその負値 |
| boundary_work | 分割場の減衰項から独立に積算したPMLの仕事 |
| energy_balance_error | 場＋材料＋発熱＋外部仕事＋境界仕事−初期蓄積エネルギー |
| gauss_charge_error | そこまでのGauss則残差。PML使用時は吸収層と外端を除く内部 |

`balance_history`がある場合、概要の`max_absolute_energy_balance_error`・`max_relative_energy_balance_error`はこの全収支です。相対値は実測した蓄積エネルギー・仕事・発熱の最大値を使うため、初期場ゼロでも評価できます。材料の仕事と材料内部エネルギー＋発熱も独立に照合します。`material_history`にはP/Jと材料の量を保持し、この計算での誤差列は全収支を指します。

境界仕事は他の収支列の差から逆算しません。電気の分割場の減衰項と、前後二つの磁気更新の減衰項から求めます。物質の発熱ではなく、一回の更新の増分が必ず正になる量でもありません。外部電流の仕事には、物質との結合を解いた後の最終的なEの中点値を使います。PML使用時のテンソルの平均・返却の診断は内部の節点を対象とします。完全導体境界で許されない一様場を検査対象とはしません。全領域の発散には人工的なPML内の電荷が含まれ得ます。

```python
from salmonpy.convergence import run_ld_grid_check
# idsは物質の周囲に真空を持つE辺のID配列、源は真空内部に置きます。
# result = run_ld_grid_check(plan, materials=[model], material_ids=ids,
#     dt=.05, steps=len(samples), source_profile=profile, source_samples=samples,
#     initial_amplitude=0., pml_thickness=[[512.,512.],[0.,0.],[0.,0.]])
# print(result['max_relative_energy_balance_error'])
```

既存サンプルでは、`--ld-demo`または`--ld-tensor-demo`と、`--material-ids IDS.npy`・`--current-source PULSE.npz`・`--pml-thickness`を組み合わせます。ID配列には真空層を明示します。非分散テンソルには、材料外を単位行列にした節点行列場を`--tensor-file`で渡します。一様な非真空のデモ背景を、PML指定時に勝手に有限膜へ変えることはしません。`history.npz`には`balance_history`も保存します。

合成パルスの一例では、吸収層の粗い幅64bohrで、大きな参照領域に対する反射波の差が反射ピーク比約3.7%残りました。光源位置・材料厚み・吸収層厚みを固定して吸収層の幅を32bohrへ細かくすると、確認した差は5e-6以下になりました。これは解像度を確認する根拠であり、一般の反射許容値ではありません。物理スペクトル・近接場・境界距離・物質界面の収束は別に検証します。通常FDTDの状態・MPI・直接再開の対応を有効にする入口ではありません。


## 座標を指定した格子でFDTD状態を使う

材料カタログのID・偏光・検証帯域は[全モデルの選び方](OPTICAL_DATA.md#catalog-models-fdtd)を確認します。

費用の見積もりや計算時間の延長の前に、全域を細かくした格子と、領域ごとに幅を変えた候補を比較します。
物理的な構造・領域・光源・観測位置を揃え、両案を人間に提示して確認を受けます。

| 領域 | 格子幅を選ぶ根拠 |
| --- | --- |
| 物質と界面 | 物質内波長、層の厚み、曲率、ギャップ。界面位置を保ちます。 |
| 真空 | 伝播波とエバネッセント場・近接場を解像します。遠いという理由だけで粗くしません。 |
| 格子幅の切替部 | 幅を徐々に変え、反射・数値分散を細格子の基準と比較します。幅の比を指定しても無反射は保証されません。 |
| PML・光源・観測点 | 吸収層の物理的厚みと十分なセル数、光源波形、補間精度を保ち、境界反射も別に確認します。 |

[計算を進めず格子を準備する入口](#波長によらない局所格子の準備)を使い、
`python -m salmonpy.examples.local_fdtd_grid NEW_DIRECTORY --plot`で座標とセル数を確認します。
細格子・粗格子の幅は方向ごとに選べます。座標面は領域全体に延びるため、箱の内部だけを細分する方式ではありません。
各候補でNx×Ny×Nz、各方向の最小幅、光dt、更新数、状態・保存・出力の容量と格子図を示します。
遠方を粗くしても各方向の最小幅と背景誘電率による全体のdt制約は残ります。CFLとは別に分散媒質の精度も確認します。

CPは真空も含めて`(3,Nx,Ny,Nz,ncp,nm)`の倍精度配列を4本持ち、補助配列だけで
`96*Nx*Ny*Nz*ncp*nm`バイトです。ncpは材料間の最大項数、nmは登録材料数です。
これにE/H・LD・PML・MPIの境界配列・復元候補や更新失敗に備えた状態・出力を加えます。ピーク実メモリとは異なります。
セル数の削減による速度向上は未測定のまま保証しません。確認後の短い試行で費用を測り、
スペクトル・近接場・境界反射を比較してから粗格子を採用します。長時間計算の費用を外挿する前にこの比較を行います。

`FDTD(Geometry(Grid.from_local_plan(plan)), ...)`は、LD・相反誘電率テンソル・真空PMLを
1プロセスで一ステップずつ進めます。初期場はゼロです。`CurrentSource`には
`profile.shape == (3,nz,ny,nx)`と`steps`個のサンプルを渡します。
`profile[d,k,j,i]*samples[n]`は光の更新`n→n+1`に使う`J_d[n+1/2]`です。
材料IDも同じ形で各E成分のYee位置に指定し、0は真空、1以降は`materials`の順です。
明示IDを省けば`Geometry`の直方体・楕円体を各成分位置で判定します。両方は同時指定しません。

```python
from salmonpy.fdtd import FDTD, CurrentSource, Boundaries
from salmonpy.geometry import Grid, Geometry
# plan: plan_local_gridの返り値。model: LorentzDrudeまたはTensorLorentzDrude。
calculation = FDTD(
    Geometry(Grid.from_local_plan(plan)), (model,), dt=0.01, steps=len(samples),
    source=CurrentSource(profile, samples), material_ids=ids,
    boundaries=Boundaries(('pml','pml','periodic','periodic','periodic','periodic')),
    pml_thickness=((128,128),(0,0),(0,0)),
)
calculation.prepare('NEW_INPUT_DIRECTORY')  # 入力を書くだけ。計算しない。
# 計算資源を確保した後、別の操作として実行する：
loaded = FDTD.from_input('NEW_INPUT_DIRECTORY/fdtd.json')
with loaded.new_state() as state:
    for _ in range(loaded.steps):
        state.step()
    result = state.balance_history
```

共通の`preparation.prepare_fdtd(calculation, directory)`でも同じ入力とハッシュ付き一覧を保存します。
`prepare`と`from_input`は状態を初期化せず、MPIも開始しません。入力には座標・材料係数・
物理的PML厚みを含む設定と、成分別材料ID・電流源の配列ファイルを保存します。`SalmonExecutable.run`へこのJSONを渡しません。

入力準備と実行が分かれた短いサンプル：

```sh
python -m salmonpy.examples.fdtd_local_materials prepare NEW_INPUT_DIRECTORY
# ジョブ内など、計算を許可された場所で明示的に実行：
python -m salmonpy.examples.fdtd_local_materials run NEW_INPUT_DIRECTORY/fdtd.json NEW_RESULTS
```

`step_number=n`ではEが`n`、保持するHが`n+1/2`です。`history`のHは前後の半ステップの平均で`n`へ揃えます。
各成分の空間位置は別です。E_dはd方向のセル中点、他方向はセル面座標、H_dは逆の配置です。
観測位置を含むセルを選び、`state.probe_index`に0始まりの番号を返します。面上なら正方向のセル、
最外面なら端のセルです。成分を同一点へ補間した観測ではありません。現在は観測点一つ・全更新の履歴です。

`fields_split`は`(12,nz,ny,nx)`、`material_history`は場エネルギー・物質エネルギー・熱・仕事・
残差・観測点のP/J、`source_history`は上記の光源診断、`balance_history`は前節の7列です。
返る配列は読み取り専用で、内部状態とは別です。状態を作るたびに場・物質・PML履歴が独立し、
他の状態を閉じても影響しません。更新は再計算でなく保持配列から進みます。
検査付き更新では候補状態を一つ複製し、成功後に置き換えるため、その分の追加メモリとコピーが必要です。
性能モード、面観測、界面平滑化はこの座標状態にはまだ接続していません。結晶TDDFTとの自己無撞着結合は[CoordinateEHField](COUPLED.md#非一様格子cp材料と結晶tddft)を使います（場群の空間MPIと、場側の分割変更を含む一括直接再開）。SBEとの実計算の一致は未検証です。空間MPIは後述の入口を、分子への一方向駆動はFDTDFieldStreamを使います。
`Dielectric`は現在`mu=1`・導電率0に対応します。PMLは対向する両面へ配置し、物質とテンソルの支持領域の外を真空にします。

等方・対角・非対角LDと非分散テンソルをPMLあり／なしで各600更新し、まとめて進める検証用入口と比較しました。
非対角系の履歴・場はバイト一致し、等方・対角系の場の相対差は約4e-15以下でした。
同じ入力から作った状態を異なる順に進めても最終場はバイト一致します。物理的収束の保証とは別の比較です。



### 準備した入力と保存状態を使い分ける

準備した`fdtd.json`と外部の配列ファイルは、`FDTD.from_input()`で読み込みます。
版、入力の識別、材料と光源の設定、配列の一覧・形・型・有限値・SHA256を確認し、時間更新は始めません。
ファイルを変更した場合は、同じ内容へ戻しても古い読込オブジェクトを使い続けず、もう一度読み込んで確認します。

一方、計算途中の`checkpoint.json`と`state.bin`は保存状態です。
`FDTDState.from_checkpoint()`は新しい状態を、`restore_checkpoint()`は読込が成功した候補から既存状態を置き換えます。
計算ライブラリ、入力、dt、E/H・物質のステップ番号、保存配列と観測履歴を照合します。
保存内部の`input.json`は保存状態用の形式なので、準備した`fdtd.json`と取り違えないでください。
MPI状態は、呼出し元の通信グループを渡して`MPIFDTDState`の入口から再開します。

読込の不一致や破損を拒否した場合は、元の状態を保持します。正しい保存先を確認して再試行できます。
これは対応する保存形式の検査であり、物理的な格子・時間刻みの収束を判定するものではありません。

## 臨界点（CP）材料

臨界点（CP）材料は、LDの分子を周波数依存にして一般化したモデルです。
原子Gauss単位・時間依存 exp(-iωt) では次のとおりです。

    ε(ω) = ε∞ + Σ_k (a_k − iω b_k) / (ω0_k² − ω² − iγ_k ω)

`CPTerm(a, b, resonance, damping)` が1項を表します。`a` の単位はエネルギー²、`b`・`resonance`（ω0）・
`damping`（γ）の単位はエネルギーです。原子単位では、すべて角周波数です。
`CriticalPoint(terms, epsilon_infinity=..., units='au'|'ev')` は原子単位とeVのどちらも受け付け、
`CPModelConfig` はその不変な設定です。共鳴周波数0がDrude項です。

- LDは `b = 0`、`a = f·ωp²` の特別な場合です。`CriticalPoint.from_lorentz_drude(model)` は
  `LorentzDrude` を厳密に変換し、`b = 0` のFDTD結果はLD経路と一致します。
- `CriticalPoint.from_etchegoin(epsilon_infinity, drude=(wp, gamma), terms=[(A, W, G, phi), ...])`
  はEtchegoin-Le Ruの項をCP項に変換します。
- `permittivity(omega)` は連続モデルの誘電率を返します。

大域的な受動性とは、すべての周波数で `Im ε(ω) ≥ 0` となることです。`passivity()` はこれをネイティブコードで
2段階に確認します。まず固定の対数格子（1e-6〜200 au、40001点）と、200〜1e8 auの対数の延長部（2000点）を走査し、
最小値が -1e-12 以上であることを求めます。次に、厳密な高周波条件を適用します。ω > 0 では

    Im ε(ω) = Σ_k ω (a_k γ_k − b_k ω0_k² + b_k ω²) / |ω0_k² − ω² − i γ_k ω|²
            ~ Σb / ω + Σ(a γ + b ω0² − b γ²) / ω³

なので、`Σb ≥ 0` を要求します。`Σb` が丸め誤差の範囲（`Σ|b|` の機械イプシロン64倍）で0のときは、
ω⁻³ の係数が（その大きさの機械イプシロン64倍の範囲で）非負であることを要求します。FDTDの双一次更新は
無限大までのすべての周波数を離散帯域に写すため、この極限が重要です。`passivity()` は `min_imag`、
`at_frequency`、`grid`、`high_frequency`（`sum_b`、`next_coefficient`、`passive`）と全体の `passive` を返します。
受動でないモデルは構築時に拒否されます。`passivity_check=False` は構築時の確認を省くだけで、`FDTD`・`FDTDState`・
`MPIFDTDState` は必ず確認をやり直し、ネイティブのセッションを作る前に受動でないモデルを拒否します。
個々の項は `b < 0` や `a < 0` でもよく、和だけが受動であれば十分です。

FDTDの離散更新は連続モデルの双一次（台形）写像なので、受動性が保たれます（離散感受率は `Im χ ≥ 0`）。
`b` の符号は、均一媒質の解析的な誘電率との比較で検証済みです。Au 20 nmスラブはFresnelの式と
2 nm格子で約1e-3の差で一致しました（550 auの計算で最大 |ΔT| = 1.04e-3）。

### CPを使える経路

`FDTDState` と `MPIFDTDState` はCP材料を単独またはLDとの混在で受け付け、保存・再開・空間MPI分割に
対応します。それ以外の経路は、`FDTDState` を案内する `InputError` でCPを拒否します：
`FDTD.run` のnamelist経路、subpixel平滑化、embedded/`NativeEHField` 連成、
`LDState`/`LDStateConfig`/`LorentzDrude.from_config`、`LDTensorModelConfig` とテンソル材料。
Phase 2（namelist経路、subpixel平滑化、点LD、異方性CP、エネルギー表現）は未実装です。

**CPでは蓄積量・熱を分けた収支は適用外です。** CP材料を含むと `FDTDState.energy_balance_applicable`（`MPIFDTDState` の
同名プロパティも）は `False` です。`material_history` と `balance_history` の `energy_balance_error` 列、
`source_history` の `energy_balance_without_boundary_work` 列は、逐次・MPIの参照と `observations.npz` で
NaNになります（他の列は有限）。`material_energy` と `material_heat` はLD材料の分だけで、CPの蓄積エネルギーと
散逸は含みません。これらの列でCP計算のエネルギーを判定しないでください。

### CPを含む仕事によるエネルギー収支

`state.work_balance_history` は、材料へ渡した累積仕事を使った収支です。
CPでもLDでも利用できます。`MPIFDTDState` では報告ランク0だけが読み、追加通信はしません。
結晶との結合では、場群全員で `field.gather_energy_balance()` を明示的に呼び、場群ランク0で受け取ります。
光の各更新に集約通信を追加しません。

列は `FDTDState.work_balance_history_columns` で確認できます。
`time_au` に続く量は、最初の行からの場エネルギー変化・材料の仕事・外部源の仕事・
境界への仕事・収支残差（いずれもHa）・符号付き相対残差です。
正の仕事は場から出る向きで、残差はこれら4量の和です。
相対残差は、初期場エネルギーの絶対値と4量の絶対値の最大値で割ります。
場エネルギーはE/Hの半ステップを整えた離散エネルギーです。
境界への仕事には吸収境界の損失を含み、材料の仕事にはCP/LDの全材料電流、
外部源の仕事には指定した源と結晶TDDFTから注入した電流を含みます。
結晶側の吸収仕事と足し合わせる際は、同じ注入電流の仕事を二度加えないでください。

材料の仕事は蓄積分と散逸分の合計です。全てを熱とみなしたり、
パルス途中の瞬間的な負の仕事を非受動性と判定したりしません。
CP項ごとの係数は符号を持ち得るため、独立な正の振動子のエネルギー式を適用できません。
従来の蓄積量・熱を分けた `energy_balance_applicable=False` とNaN列は維持します。
それらをゼロで埋める代わりに、この仕事形式の収支を使います。
蓄積量と不可逆な熱を個別に求める機能は未対応です。

保存済みの数値配列だけを診断する場合は、`coordinate_work_balance(times, values)` を使えます。
`times` は `(N,)` の原子時間、`values` は `(N,4)` の
`[場エネルギー, 累積材料仕事, 累積源仕事, 累積境界仕事]`（Ha）です。
Fortranで計算し、計算状態の生成・時間発展・MPI通信はしません。
これは有限性と収支の検査で、物理的収束や実験との一致を保証する値ではありません。

**メモリ。** CPの分極と電流の状態（4個の配列、各形状 `(3, nx, ny, nz, ncp, nm)`。`ncp` は最大のCP項数、
`nm` は材料数）は、LD材料やCP領域外のセルも含め、すべての材料について格子全体に確保されます。
約 `96 * nx * ny * nz * ncp * nm` バイトです。

### 時間刻み

安定な時間刻みの上限は、真空の限界の `sqrt(min(1, ε∞))` 倍とちょうど一致します。これは保守的な見積もりではなく
鋭い限界で、超えると不安定になり、ソルバーは `InputError` で拒否します。したがってε∞が小さい候補は、
`sqrt(ε∞)` に比例して小さい時間刻みを必要とします。AuのカタログCP候補はε∞=0.001なので、時間刻みは真空の約0.03倍です。
Cu（ε∞>1）は影響を受けません。自分のモデルで時間刻みと格子幅の収束を確認してください。

### カタログの候補

TiO₂・Al₂O₃・Ta₂O₅・HfO₂の採用済みCL近似は `.model()` の既定です。他材料のCP候補は明示的に選び、SiO₂の既定LD係数は維持し、銀は採用済み8項CP、Siは採用済み5項CPを使います。
`load_material(name).cp_model(name=None)` はチェックサムと受動性の確認後に `(CriticalPoint, report)` を返し、
名前を省略できるのは候補が1つのときだけです。候補はAuとCuの `drude+3cp-free-phase`、Agの `cp8-im_rel`、
Siの `cp6-im_rel`、TiO2の `tl2-cp4` です。AgとSiでは最適化の終了状態9（反復上限）がreportの警告として記録されています。

```python
from salmonpy.optical_materials import load_material
cp, report = load_material('ag-johnson-1972').cp_model('cp8-im_rel')
```

次はAuの候補を小さい格子の `FDTDState` で使う完全な例です（300ステップ、数秒で終わります）。

```python
import numpy as np
from salmonpy.optical_materials import load_material
from salmonpy.fdtd import FDTD, Boundaries, CurrentSource
from salmonpy.geometry import Geometry, Grid

# Auの別候補を明示的に選ぶ。採用モデルはmodel()、別候補はcp_model(name)で選ぶ。
cp, report = load_material('au-johnson-1972').cp_model('drude+3cp-free-phase')   # ('drude+3cp-free-phase')
print(report['name'], cp.passivity()['passive'])
grid = Grid.from_local_plan({'schema': 'salmonpy.local-grid-plan/1',
    'coordinates': [[-512, -384, -256, -192, -128, -64, 0, 64, 128, 192, 256, 384, 512],
                    [-128, 0, 128], [-128, 0, 128]]})
ids = np.zeros((3, 2, 2, 12), dtype=np.int64)
ids[:, :, :, 5:7] = 1                      # 2セル厚のAuスラブ
profile = np.zeros((3, 2, 2, 12))
profile[1, :, :, 3] = 1.                   # Ey電流シート
steps = 300
samples = np.zeros(steps)
samples[:4] = [.001, -.002, .001, 0.]
calculation = FDTD(Geometry(grid), materials=(cp,), dt=0.005, steps=steps,
                   boundaries=Boundaries(('pml', 'pml', 'periodic', 'periodic', 'periodic', 'periodic')),
                   source=CurrentSource(profile, samples), material_ids=ids,
                   pml_thickness=((128, 128), (0, 0), (0, 0)))
with calculation.new_state() as state:
    for _ in range(steps):
        state.step()
    print(state.energy_balance_applicable)      # False: 蓄積量・熱は分離しない。仕事収支は別途取得する
    print(np.isnan(state.balance_history[:, state.balance_history_columns.index('energy_balance_error')]).all())
```

### CPモデルのフィット

`fit_critical_point(omega, epsilon=None, *, nk=None, terms, drude, units, ...)` は、`terms` 個のCP項と
任意のDrude項からなる受動なCPモデルをフィットし、`(CriticalPoint, CPFitReport)` を返します。
任意の追加機能 `salmonpy[fit]`（SciPy）が必要です。最適化は局所的（乱数シードした複数の開始点からのSLSQP）で、
大域最適の保証はありません。複数の開始点を比較し、`report.converged`・`report.relative_rms_error` と
全帯域を確認してから使ってください。収束しなかった場合は警告が出ます。受動な開始点がなければ `RuntimeFailure` です。

```python
from salmonpy.optical_materials import load_material
from salmonpy.critical_point_fit import fit_critical_point
data = load_material('au-johnson-1972')    # omegaはau（昇順）、nkは形状 (N, 2)
model, report = fit_critical_point(data.omega, nk=data.nk, terms=3, drude=True,
                                   units='au', weighting='im_rel', starts=8)
print(report.passive, report.relative_rms_error)
```

## 座標指定のFDTD状態を直接保存・再開する

更新が正常に完了したステップの間で、明示的に保存します。

```python
from salmonpy.fdtd import FDTDState
# stateは開いている座標指定のFDTD状態です。
state.save_checkpoint('NEW_CHECKPOINT_DIRECTORY')
state.close()
# 元のプロセスを終了し、次のジョブでここから開始できます：
with FDTDState.from_checkpoint('NEW_CHECKPOINT_DIRECTORY') as resumed:
    while resumed.step_number < resumed.calculation.steps:
        resumed.step()
```

既定ではcheckpointを書きません。毎回新しい保存先を指定し、既存の保存データは上書きしません。
`checkpoint.json`にステップ番号・単位・計算ライブラリのSHA256・各ファイルのサイズとハッシュを記録します。
`input.json`には座標・材料IDと係数・以後の電流源を含めます。Fortranが読み書きする`state.bin`には
分割E/H、LD補助振動子（テンソルの分散成分も含む）、自由電荷、物質とPMLの履歴、累積仕事、
格子・差分・物質の係数と作業領域の配置を保存します。`observations.npz`は正常更新までの観測履歴です。

保存ステップnでE・P・Jはn、保持Hはn+1/2です。記録の`field_steps.E`と`material`はn、
`H_twice`は2*n+1です。PMLの電気・磁気損失の履歴も元の半ステップのまま保持します。
次に使う電流源は`samples[n]`です。復元は配列の直接読込みであり、場の初期化、格子・差分・物質係数の
再生成、過去の電流源の再実行、観測履歴を使った時間発展は行いません。
一時的なソルバー作業配列は確保・ゼロ化しますが、そのために計算を進めることはありません。

`FDTDState.from_checkpoint`は独立した復元候補を作ります。使用中の状態を置き換える場合は
`live.restore_checkpoint(directory)`を使います。候補の読込みと入力の一致確認が全て成功してから
置き換えるため、破損・I/Oエラー・異なる入力で失敗しても元の場と観測履歴は保持されます。
`checkpoint_capability`を共通のcheckpoint用コールバックへ渡すこともできます。この形式は直列用で、
MPIの復元はまだ接続していません。

同じwheel・計算ライブラリを保持してください。この版はSHA256の一致を確認し、再ビルドしたライブラリ・
異なるコンパイラ・OS間の再開は保証しません。同じ状態への復元には入力と電流源の時系列の一致が必要です。
バイナリには値と配列の下限・上限を保存し、メモリアドレスは保存しません。
復元候補一つとI/Oバッファ分の追加メモリを見込んでください。計算条件を変える場合は入力準備を別に行います。

サンプルでは指定ステップで保存して終了し、別プロセスから再開できます。

```sh
python -m salmonpy.examples.fdtd_local_materials prepare NEW_INPUT_DIRECTORY
python -m salmonpy.examples.fdtd_local_materials run NEW_INPUT_DIRECTORY/fdtd.json PART_RESULTS --stop-at-step 75 --checkpoint NEW_CHECKPOINT_DIRECTORY
python -m salmonpy.examples.fdtd_local_materials resume NEW_CHECKPOINT_DIRECTORY NEW_RESULTS
```

ステップ間隔・経過時間による保存には、既存の`CheckpointSchedule`を使えます。既定は無効で、
バックグラウンド保存はありません。各正常更新の後に呼びます。

```python
from salmonpy.checkpointing import CheckpointSchedule
schedule = CheckpointSchedule(interval_steps=100, stop_after_seconds=3600,
                              initial_step=state.step_number)
while state.step_number < state.calculation.steps:
    state.step()
    if schedule.after_step(state.step_number,
            lambda step: state.save_checkpoint(f'checkpoints/step-{step:08d}')):
        break
```

最後の更新と保存時間だけ設定時刻を越える可能性があるため、ジョブの制限時間には余裕を持たせます。
保存データを読んだだけで、残りの計算を自動実行することはありません。


## 非一様格子の空間MPI分割と直接再開

呼出し側で初期化したmpi4pyのコミュニケータと、x/y/z方向の分割数を渡します。
計算ライブラリの物理処理はFortran、隣接領域の交換と内積の集約はmpi4pyが行います。
別のSALMON実行ファイルは不要です。全ランクで同じ入力を使い、更新・保存・復元・終了を同じ順序で呼びます。

```python
from mpi4py import MPI
from salmonpy.fdtd import MPIFDTDState
with MPIFDTDState.from_input("INPUT/fdtd.json", comm=MPI.COMM_WORLD, grid=(2, 2, 1)) as state:
    for _ in range(53): state.step()
    state.save_checkpoint("NEW_CHECKPOINT")  # 全ランクから呼ぶ
# 別プロセスからも、同じ計算ライブラリで直接再開
with MPIFDTDState.from_checkpoint("NEW_CHECKPOINT", comm=MPI.COMM_WORLD) as state:
    while state.step_number < state.calculation.steps: state.step()
    fields = state.gather_fields()  # 全ランクから呼ぶ。全体配列はランク0だけ
    if MPI.COMM_WORLD.rank == 0:
        history = state.history
```

上のコードは計算資源を確保して4ランクで起動します。管理ノードでは入力準備だけを行います。
既存サンプルも次のように使えます。最初のコマンドはMPIを初期化せず、計算しません。

```sh
python -m salmonpy.examples.fdtd_local_materials prepare NEW_INPUT
mpiexec -n 4 python -m salmonpy.examples.fdtd_local_materials run NEW_INPUT/fdtd.json NEW_OUTPUT --mpi-grid 2 2 1 --stop-at-step 53 --checkpoint NEW_CHECKPOINT
mpiexec -n 4 python -m salmonpy.examples.fdtd_local_materials resume NEW_CHECKPOINT NEW_RESUMED_OUTPUT --mpi-grid 2 2 1
```

各ランクは担当セルと隣接一層の場・LD・テンソル物質・PML状態を保持します。
`local_fields_split`は担当セルのみ、`gather_fields()`は明示した全体収集です。
全体の観測・収支履歴はランク0にだけ蓄積します。更新中に全格子を全ランクへ集めません。
テンソルの反復解法には全体内積、更新の確定には異常の合意が必要です。
PMLは全体領域の外面に配置し、分割面には配置しません。

保存先は全ランクから見える新しい共有ディレクトリです。各領域の状態と全体の入力・履歴、
ステップ番号・分割情報を保存します。初期化や過去ステップの再実行なしで読み込みます。
`restore_checkpoint()`は全ランクの独立候補を読んでから置き換え、読込み失敗時は元の状態を保持します。
同じ計算ライブラリのSHA256を要求します。`grid`を明示すれば、ランク数・方向別の分割を変更して再開できます。省略時は保存時の分割を使います。
呼出し側のMPIは終了しません。MPI通信機構自体の故障からの復旧を保証する機能ではありません。

初期係数はFortranで担当セルと隣接一層に直接生成します。全体の場・係数を先に作る処理は行いません。
主格子幅・双対格子幅は全体の一次元座標から対応する値を取り、PMLは全体の外面からの距離で評価します。
入力照合では全体配列をJSONやPythonのリストに展開せず、そのままハッシュを計算します。
`prepare()`は小さな`fdtd.json`と、物質ID・光源の二つの`.npy`配列ファイルを保存します。
ディレクトリ一式を計算ノードから読める場所へ移してください。`MPIFDTDState.from_input()`は
ランク0で全配列のハッシュと物理入力の識別情報を一度だけ確認し、各ランクは担当セルと隣接一層だけを読み込みます。
全体三次元マップや大きなJSONリストを各ランクに残しません。座標・材料係数・光源の時間波形は全ランクで保持します。
読み込み後は入力ファイルを書き換えないでください。領域の読込み前後にファイルのサイズ・更新時刻を照合します。
`FDTD.from_input()`は全体マップを持たない`PreparedFDTD`を返します。MPIでは上の集合的な入口を使うと全ファイル照合を繰り返しません。
直列の`loaded.new_state()`だけは全領域の配列を明示的に読み込みます。
MPIチェックポイントの全体入力も同じ配列ファイル方式です。局所状態は直接読み込み、過去の更新を再実行しません。
Pythonで全体配列を構築してから`calculation.new_state(comm=...)`を呼ぶ場合、その入力配列は呼出し側に残ります。
2／4／16ランク、方向別分割・三次元分割で直列比較を行いました。多ノードでの検証は別途必要です。

### MPI分割を変えて再開する

保存先を全ランクから読める場所に置き、新しいランク数に合う分割を指定します。
例えば16ランクの`(4,2,2)`で保存した計算を、4ランクの`(2,2,1)`へ移します。

```python
from mpi4py import MPI
from salmonpy.fdtd import MPIFDTDState
with MPIFDTDState.from_checkpoint("CHECKPOINT", comm=MPI.COMM_WORLD, grid=(2,2,1)) as state:
    while state.step_number < state.calculation.steps: state.step()
```

新しい分割の各方向で、少なくとも1セルを担当できる必要があります。
サンプルの`resume ... --mpi-grid 2 2 1`でも同じ指定ができます。
`restore_checkpoint()`は稼働中の状態の分割を使って保存データを読み込みます。

Fortranが保存セルを対応する新しいセルへ直接コピーします。LDの極ごとの状態、
テンソル物質の内部変数、PMLの分割場・記憶変数、電荷、光源の積分値も引き継ぎます。
補間、物質係数の再生成、過去ステップの再計算は行いません。
保存前の吸収熱・仕事量は全体の累積値を一度だけ保持し、新しい担当セルでの増分を加えます。
この累積値を局所的な吸収密度として解釈しません。全体の観測履歴は保存時のままです。

復元時は、新しい領域と隣接一層に必要な保存領域だけを順に読み、担当セルからコピーします。
全領域をまとめた中間ファイルは作りません。読込み中は復元候補と保存領域一つ分の追加メモリを使います。
どこかの読込みに失敗した場合は、全ランクで候補を破棄し、稼働中の状態を保持します。
保存直後の場はそのままコピーされますが、再開後はMPI集約順が変わるため丸め誤差があり得ます。
異なる計算ライブラリ・機種への可搬性を保証する保存形式ではありません。

### 初期化時のメモリを確認する

`state.numerical_state_bytes`は、そのランクのFortran配列に割り当てたバイト数です。
隣接層・作業配列・LD・テンソル物質・PMLを含みますが、Pythonの入力マップ、
通信ライブラリ、初期化中の一時領域を含む全メモリ量ではありません。
実行条件を選ぶ際には、プロセスの最大メモリ使用量も併せて確認します。

Macの64³非一様格子・二物質・六面PML・4ランクの初期化試験では、
1ランク当たりのピークRSSの最大値は1003 MiBから192 MiBへ減少しました（約81%減）。
これはPythonで入力を組み立てた固定条件の測定であり、任意の入力・環境への保証値ではありません。
16ランクでは同じ格子のピークRSS最大値は約112 MiB、Fortran配列は1ランク当たり約29 MiBでした。
準備済み入力からの領域別読込みに対応しています。多ノードや他環境でのメモリ計測は別の課題です。

### 指定した位置のE/Hを取得する

`sample_fields(positions)`は、bohr単位の形状`(点数,3)`の座標でE/Hを返します。
成分ごとのYee配置に対して、Fortranで三重線形補間します。格子点との一致は不要です。

```python
values = state.sample_fields([[0.1, 0.2, 0.3], [1.2, 0.0, -0.4]])
E = values["E"]  # (点数, 3)、原子単位
H = values["H"]
step = values["step_number"]
```

Eはステップn、Hは保存したn−1/2とn＋1/2の平均で、同じステップnの値です。
`E_step`と`H_step`はいずれもn、`stored_H_twice`は保存Hの半整数ステップを整数で表す2n+1です。
`positions`・`E`・`H`は読み取り専用の独立配列です。状態や通常の観測履歴は変更しません。
領域外・非有限値の座標は拒否し、場はそのまま保持します。

MPIでは全ランクが同じ順序で呼び、指定したrootだけが座標を渡します。

```python
points = [[0.1, 0.2, 0.3]] if comm.rank == 0 else None
values = state.sample_fields(points, root=0)
if comm.rank == 0:
    E, H = values["E"], values["H"]
```

座標を各点の担当ランクだけに配信し、担当ランクが隣接層を使って補間してrootへ結果だけを返します。他のランクの戻り値はNoneです。
全体の場は収集しません。直接保存／再開では、過去のHも復元して同じ値を取得できます。
場を読み取るこの入口を`near_field.FDTDFieldStream`から呼ぶと、分子TDDFTを一方向に駆動できます（[分子の接続](ISOLATED_TDDFT.md)）。放射源を返す保存的な移送はこの接続には含めません。
界面付近の精度や、格子より細かい近接場の再現性は格子収束で確認してください。

`sample_fields(..., consumer=callback)`は、取得した辞書をcallbackへ渡し、その戻り値を返します。MPIではrootだけがcallbackを実行し、通常の取得結果通知で失敗も全場ランクへ知らせます。分子接続はこの入口を使い、別の異常合意通信を追加しません。callback自身が変更する外部状態の復旧は、その処理側の契約に従います。

### 曲面と近接場だけを細格子にする

`plan_local_grid`で、近接場を作る曲面・ギャップと分子の観測領域を細かくし、遠方を粗くします。
分子の位置だけを細かくしても、粗い材料境界による誤差は除けません。
これは方向ごとに幅を変える直交格子で、完全な局所ブロックAMRではありません。
座標面は細領域の外まで延びるため、準備結果の`cell_counts`と実測メモリを確認してください。

平面波形から電流シートを明示的に作る場合は、次の入口を使います。

```python
from salmonpy.fdtd import CurrentSource, PlaneWave
from salmonpy.fields import AcosPulse
plane = PlaneWave(AcosPulse(1e-4, .1, 60., polarization=(1., 0., 0.)), 2, -192.)
source = CurrentSource.from_plane_wave(grid, plane, dt=.01, steps=12000)
```

`grid`は`Grid.from_local_plan`で作ります。波形微分とシートの保存的な配置はFortranで処理します。
シートは物質・吸収層から離して置いてください。上下流の両方向に放射し、下流の真空波を指定した平面波形に合わせる方法です。
別の計算プログラムの一方向入射とは異なる入口なので、同じ格子の真空参照で波形を確認します。
`PlaneWave`を渡すだけで暗黙に変換する動作はありません。対応する計算ライブラリが必要です。


細格子と粗格子の幅は独立に、x・y・zの順で指定できます。単位はbohrです。

```python
from salmonpy.geometry import plan_local_grid
bounds = [[-512., -512., -512.], [512., 512., 512.]]
fine_box = [[-208., -80., -80.], [80., 80., 80.]]
reference = plan_local_grid(bounds, fine_box, fine_spacing=(3., 3., 3.),
                            coarse_spacing=(32., 32., 32.), max_growth=1.15)
coarser = plan_local_grid(bounds, fine_box, fine_spacing=(3., 3., 3.),
                          coarse_spacing=(64., 48., 32.), max_growth=1.15,
                          reference_grid=reference)
```

`reference_grid`には`plan_local_grid`の結果を渡します。細領域を囲む格子面と隣接セルを保持し、
外側だけを既存のFortran処理で作り直します。幅と増加率を変えていない軸は全座標を保持します。
基準を使うのは準備時だけで、完成した結果には全座標が入るため、実行時に基準ファイルを読み直す必要はありません。
外部箱・細領域・指定した細幅は基準と同じにします。細幅を変えて比較するときは基準を渡さず生成します。
基準を渡さない自動生成では、箱への調整により粗幅の変更でも細領域の座標が少し変わることがあります。
幅の指定は上限なので、`cell_widths`、`minimum_spacing`、`maximum_spacing`で実際の幅を確認してください。
`fine_coordinates_fixed`は基準座標を保持したかを示します。細領域の幅・格子幅・外部境界の影響は分けて調べます。

`salmonpy.examples.local_fdtd_grid`の設定JSONも、`fine_spacing`と`coarse_spacing`を3方向の配列で受け取ります。
ソース配布の比較ツールでは、方向別の幅と、既に準備した格子の保持を次のように指定できます。
いずれも入力準備だけで、計算は開始しません。

```sh
python tools/scan_tip_near_field.py prepare-local anisotropic.json --fine-spacing 3 4 5 --coarse 64 48 32
python tools/scan_tip_near_field.py prepare-local coarse-only.json --reference-plan local-tip.json --reference-case 2 --coarse 64 48 32
```

2行目の基準は、下の例で準備する3条件目（細幅3 bohr）の格子です。基準ファイルから引き継ぐのは格子です。
`--fine`は等方的な細幅の比較条件、`--fine-spacing`は方向別の比較条件です。
方向別の条件を複数作る場合は`--fine-spacing X Y Z`を繰り返します。
`--coarse`には等方的な1値、または方向別の3値を指定できます。
`--pml-thickness`はz方向のPMLの物理厚み（bohr）で、格子幅とは独立です。
粗幅だけを比較するときは厚みも固定します。PMLが数セルしかない場合は吸収精度も確認し、厚みの影響を別に調べてください。

ソース配布のTip例は入力準備と実行を分けています。

```sh
python tools/scan_tip_near_field.py prepare-local local-tip.json --fine 8 4 3 --coarse 32
```

計算ノードでは、各格子の構造あり・真空を順に計算してから比較します。出力先は新しいディレクトリを指定してください。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for case in 0 1 2; do
  mpiexec -n 8 python tools/scan_tip_near_field.py run-local local-tip.json study/tip-$case --case $case --kernels CALCULATION_LIBRARY --grid 2 2 2
  mpiexec -n 8 python tools/scan_tip_near_field.py run-local local-tip.json study/vacuum-$case --case $case --kernels CALCULATION_LIBRARY --grid 2 2 2 --vacuum
done
python tools/scan_tip_near_field.py compare study comparison.json --kernels CALCULATION_LIBRARY --rtol .05
```

`prepare-local`では計算を始めません。`--fine-lower`／`--fine-upper`で細領域、`--growth`で隣接幅の比を指定します。
光dtは最小格子幅のCFL条件を満たす値にします。PMLは物理的な厚みで指定します。
この例は横方向周期境界のTip配列です。孤立Tipの収束検証とは区別してください。
真空参照は`--vacuum`で別に計算します。細領域の幅と格子幅、境界距離を独立に変えて確認します。

二つの格子を比較しただけでは収束とは決めません。波形差が許容値を超えたら、CFL条件内でさらに細かくします。全場と真空差し引き後の場、絶対誤差を併せて確認し、細領域の広さは別に変えて比較します。

## 座標指定の格子へ分子電流を渡す

`FDTDState`と`MPIFDTDState`では、既に設定した光源に電流密度を加えられます。

```python
current = state.dipole_current(position, old_dipole, new_dipole, dt=electron_dt)
for _ in range(optical_steps):
    state.step(current=current)
```

`position`はbohr、双極子は電荷双極子（e·bohr）、`electron_dt`は分極が変わった区間（au）です。光の刻みが電子の1/4なら同じ区間平均電流で4回更新します。電流は各E成分のYee位置へ、補間重みと格子体積を使ってFortranで配置します。電流の体積積分は双極子の変化率と一致します。位置の補間支持点は計算領域内に必要です。

MPIでは、`dipole_current`がそのランクの担当領域と共有境界に必要な配列を返します。各ランクで準備して`step`へ渡し、全領域の電流配列を配る必要はありません。返す配列は独立した読み取り専用データです。

MPIの`step`は全ランクで同じ回数呼び出してください。外部電流がないランクは`current=None`で構いません。いずれかのランクの電流入力が不正なら、全ランクで更新前に拒否し、入力を修正して同じステップを再試行できます。


これは電気双極子源の入口です。高次放射、自己場の除去、分子への戻り場を自動で追加するものではありません。双方向接続では自己場の扱いと、電子・光の更新順序を別に決めます。新しい電流源に対応する計算ライブラリを使ってください。

## 局所格子でナノ構造と分子を同時に計算する

LDのナノ構造を照らし、空間依存E/Hによる分子TDDFTの応答と、分子が構造に誘起する戻り場を計算します。先端と分子の周囲だけ細かくし、遠方を粗くする格子です。分子位置はFDTD格子点と一致しなくても構いません。

### 入力ファイルを用意する

ソース配布の `tools/demo_assets/` を自分の入力フォルダへコピーします。Pythonを書き換えず、次のJSONを編集します。長さ・時間・場・材料係数はGaussian原子単位です。`source.wavelength_nm`だけはnmです。

| ファイル／項目 | 指定する内容 |
| --- | --- |
| `molecular-feedback-gold-800nm.json` | 金800 nmの出発点。格子全体・細かい領域・各軸の細／粗格子幅・幅の増加率、光／電子の刻みとステップ数、入射方向・位置・偏光・振幅・パルス長・位相 |
| `molecular-feedback-drude.json` | 人工的なDrude材料を使う短めの別例 |
| `molecular-materials-*.json` | 材料ID、LDの各極・減衰・来歴。`type`は `lorentz_drude`、`lorentz_drude_tensor`、`dielectric`。形状の `material` はID文字列か1始まりの番号、0は真空 |
| `molecular-geometry-tip.json` | 構造の形状・位置・寸法・材料。現在の形状は直方体と楕円体 |
| `molecular-c2h2.json` | 分子位置、保存GS内の入力・擬ポテンシャル等のファイル名、描画する原子と結合。別分子では対応するGSと一緒に変更 |
| メイン入力の `parallel` | FDTDの3軸分割と分子の `[k, 軌道, x, y, z]` 分割。孤立分子のk分割は1 |
| `near`、`plane`、`boundaries`、`observations` | 分子へ渡すE/H格子の点数・幅・中心からのずれ、出力断面の2軸・範囲、境界とPML厚、保存・進捗表示間隔 |
| `feedback`、`execution_mode` | 戻り場あり／なしと、`checked`／`performance`。性能モードでは毎更新の検査を省くため、まず通常の検査付き実行で条件を確認 |
| `radiation_control`、`retry_step` | 放射を別に伝播する `independent`、または分子あり／なしの差だけを使う `difference`。再試行試験はステップ番号、通常はnull |
| `molecular-render.json` | 色範囲・カラーマップ・密度表示閾値・視点・画像寸法・解像度・fps・動画品質・描画用スレッド数 |

参照JSONのパスはメイン入力からの相対パスです。光の1更新と電子の1更新は別です。`electron_dt/field_dt` は正の整数とし、その回数だけ光を更新します。刻み比を満たさない入力は準備時に拒否します。格子点数と座標は指定幅から生成するので、別に手で設定しません。

### 実行環境を別ファイルで指定する

`molecular-runtime.example.json`を `runtime.json` にコピーし、次の実在する配布物を指定します。パスはこのJSONからの相対パスまたは絶対パスです。入力にMac固有のパスは含めていません。

- `field_library`：FDTD計算ライブラリ。同名に `.sha256` を足した照合ファイルも必要です。
- `molecular_build`：内部MPI並列・3フレームの空間依存E/Hに対応する分子計算ライブラリのビルド記録JSON。実行ファイルではありません。mpi4pyと同じMPIを使います。
- `bundle`：分子の保存済みGS。C₂H₂例は `input.inp`、`C_rps.dat`、`H_rps.dat`、`data_for_restart/` を参照します。原子座標は描画用構造と照合します。このサンプルは新しいGS計算を行いません。
- `analysis_record`：描画用解析ライブラリのパスとSHA256を記録したJSON。
- `threads_per_rank`：各ランクのスレッド数。`serial_worker`、`serial_validation`、`worker_timeout_seconds` は別プロセス型の分子計算を選ぶ場合に使います。

SALMONpy、NumPy、mpi4pyと対応するMPIが必要です。描画にはMatplotlibとFFmpegが必要です。[計算プログラムの準備](RUNTIME.md)も参照してください。importでのダウンロード・コンパイルは行いません。

<a id="molecular-feedback-mpi8"></a>

### 入力準備と計算実行を分ける

Drude例の条件・実測費用・確認済みの範囲・保存と再開の状況は[代表サンプルの案内](SAMPLE_NEAR_FIELD_MOLECULE.md)にまとめています。

最初はメイン入力の `time.electron_steps` を20程度にして、新しい出力フォルダで接続を確認します。短い計算ではパルス到着前に終わることがあり、応答振幅の評価には使いません。その後、別のフォルダで全パルスを計算します。金の例は21000、Drudeの例は3000電子ステップを指定しています。いずれも物理的収束の保証ではありません。

以下は例のFDTD 6＋分子2ランクです。分割を変えたら、起動ランク数も両者の積の和に合わせます。1スレッドなら8コアです。施設のランチャーを使い、計算段階は割り当てられた計算資源上で実行します。

準備後に `incident` で光源を残し、物質をすべて除きます。`incident/E.npy` は観測位置の電場（原子単位、時刻0から電子刻みごと）、`incident/record.json` の `peak_au` は偏光方向の入射ピークです。パルス全体の収録と標本間隔の収束を確認してください。光源が有効で側面が非周期の場合、feedback前に波形と入力のハッシュ一致を検査します。側面周期でも入射場で規格化する場合は省略できません。

```sh
python tools/demo_local_molecular_feedback_mpi.py prepare NEW_DEMO_DIRECTORY \
  --input MY_INPUT/molecular-feedback-gold-800nm.json --runtime MY_INPUT/runtime.json

mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py incident NEW_DEMO_DIRECTORY \
  --runtime MY_INPUT/runtime.json
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py illuminate NEW_DEMO_DIRECTORY \
  --runtime MY_INPUT/runtime.json
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py feedback NEW_DEMO_DIRECTORY \
  --runtime MY_INPUT/runtime.json
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py radiate NEW_DEMO_DIRECTORY \
  --runtime MY_INPUT/runtime.json

python tools/demo_local_molecular_feedback_mpi.py render NEW_DEMO_DIRECTORY \
  --runtime MY_INPUT/runtime.json
```

`prepare`は入力と格子の準備だけで終了し、MPI起動や時間発展は行いません。編集用の `input.json` と参照JSONの写し `inputs/`、実際に使用する座標や係数を展開した `configuration.json` を保存します。条件変更は元入力から新しい出力フォルダへ再準備し、生成済み座標との不整合を避けてください。各段階は既存の結果を上書きしません。失敗時はその段階のログを確認してから進めます。

このMPIサンプルは子ソルバープロセスや二重のMPI起動を使いません。本計算と自己真空参照は同じFDTD群で順に更新します。別プロセス型の分子計算を使う場合は `tools/demo_local_molecular_feedback.py` に同じ入力・runtimeを渡し、FDTD群のランク数だけで起動します。分子プロセス分の資源も確保してください。

`feedback` は途中で保存し、別のMPIジョブで続けられます。`feedback NEW_DEMO_DIRECTORY --runtime MY_INPUT/runtime.json --stop-after 40 --checkpoint NEW_CHECKPOINT` は、電子ステップ40を受け入れた直後に、分子あり・自己真空参照の両FDTD、分子、場の予測履歴と観測の蓄積をまとめて新しいフォルダへ保存して終了します。`combined/` と `molecule/` は書きません。続きは同じ出力フォルダに対して `feedback NEW_DEMO_DIRECTORY --runtime MY_INPUT/runtime.json --resume NEW_CHECKPOINT` で実行します。既存の状態を直接読み込み、過去のステップは再計算しません。保存は準備済みの `configuration.json` のハッシュに結び付けられ、別の条件や改変されたファイルからの再開は計算前に拒否されます。再開した区間の分子は新しい作業フォルダ `feedback-worker-from-NNNNNN` を使います。保存先の空き容量は、両FDTDの全配列と分子の状態の分だけ必要です。`illuminate` と独立放射の `radiate` も同じ保存／再開オプションを使えます。その場合Nは光のステップ番号で、FDTD内部状態と観測履歴を保存します。別の同一条件の準備済み出力先へ復元し、放射では同じ分子双極子履歴も用意します。差分後処理の `radiation_control="difference"` は対象外です。手順と範囲は[代表サンプル](SAMPLE_NEAR_FIELD_MOLECULE.md#8-保存と再開)を参照してください。

描画だけ変える場合は `render --render-input MY_INPUT/molecular-render.json` を追加します。再計算せず色範囲・fps・視点等を変更でき、数値データは変わりません。全フレームで共通の色範囲を使い、上限を超えた値は飽和色で表示します。

### 出力と更新順序

`illuminate/` は分子なし、`combined/` は分子ありの全電場と自己真空参照、`molecule/` は双極子・電子数・初期状態からの密度変化、`radiate/` は分子由来の場、`movies/` は動画と表示の説明です。`difference`は分子あり−なしの差であり、独立した放射計算の検証ではありません。`|Eあり−Eなし|²`と、干渉を含む符号付き `|Eあり|²−|Eなし|²` は異なり、どちらも時間平均Poynting流束ではありません。

戻り場ありでは、同じ分子電流を構造・入射光ありのFDTDと、構造・入射光なしの真空FDTDへ注入します。TDDFTへ返す場は `E_drive=E_total−E_vacuum,mol`、Hも同じ差です。分子のHartree相互作用を保ち、分子→構造→分子の場を残します。構造からの戻り場だけを表示するときは、さらに分子なしの場を引きます。

光更新数をqとすると、最初にq回進め、電子端点nは光更新 `q+q*n` に対応します。Eは整数ステップ、Hは隣り合う半ステップから中心化して渡します。既知の場から次の区間を予測して電子を1回進め、得られた双極子差 `(p[n+1]−p[n])/dt_electron` の電流で光をq回進めます。新しい差し引き済みの場は次の電子更新へ渡します。区間内の反復はしません。`feedback=false`では分子なしのE/Hだけで電子を駆動します。

電子は空間依存E/Hを受けますが、外向きの源は電気双極子近似です。微視的電流の全分布、高次・磁気放射は返しません。補間と対になる分配重みと格子体積を使い、電流の体積積分と双極子変化率、およびこの源の `J・E` 仕事を一致させます。直接真空自己場の横成分も除くため、真空の放射反作用・自然放出を求めるモデルではありません。

電子／光の刻み、細格子幅・領域の広さ、吸収境界までの距離をそれぞれ変え、分子のE/H・分極・電子数保存・`J・E`積分を比較してください。動画が滑らかであることは収束判定にはなりません。

保存した局所格子を `Grid.from_local_plan` で読む場合、実際の形状は `coordinates` の3軸のセル面座標で決まります。座標は有限・単調増加で、各軸に2セル以上必要です。セル数・中心・最小幅は座標から求め、入力の配列とは独立に保持します。この読込は計算を開始しません。保存JSONの診断欄や単位欄全体を再検証する入口ではないため、長さはbohrで準備し、格子幅・CFLの判断には `plan_local_grid` が生成した整合する計画を使ってください。

### 背景誘電率が1以上のCP候補

`load_material(id).model()` はカタログで採用されたモデルと記録を返します。
TiO₂ (`tio2-siefke-2016`) はUrbach裾付きCody–Lorentz参照
`cl4-urbach-20261209` の56項CP近似、銀は `cp8-refit-20261209`、
Siは `cp5-refit-20261209`、SiO₂は1極LDです。
TiO₂の校正帯域は約1.51–5.97 eV、収録データに対する全体相対RMSは0.0339%、
1.5–2 eVでのFDTD近似のIm ε最大絶対誤差は6.29e-10です。
この値は当該薄膜データに対するものです。結晶相・温度・異方性・帯域外の精度は保証しません。
HfO₂は約1.5–10 eVを対象とするCL2＋CL6参照の79項CP近似です。
採用モデル・校正帯域・局所誤差は[光学データの案内](OPTICAL_DATA.md)を参照してください。

`material.cp_fits`で名前を確認し、別のCP候補は`material.cp_model(name)`で明示的に選びます。
名前を省略できるのは候補が一つの場合だけです。複数候補から残差だけで暗黙に選びません。
保存済みLDを使う場合は`material.model(poles=...)`で極数を指定します。
モデル読み込みは再フィットを行いません。

背景誘電率を1以上に制約した比較候補として、Au/Cu/Ag/Siに
`cp-epsilon-infinity-ge-1-im_rel`、TiO₂に`cp-epsilon-infinity-ge-1-abs`を保持しています。
これらは現在の採用値とは別の候補です。旧TiO₂の単独CP候補とこのabs候補で報告された
約2 eVのIm εの過大評価を、採用済みCL由来近似の誤差と混同しないでください。
透明域はIm εの絶対誤差、高周波側は残差の形を別々に図で比較します。
残差のうねりを、直ちに追加の物理ピークや時間窓の影響と解釈しません。

`fit_critical_point`の`minimum_epsilon_infinity=1.0`は利用者が選ぶフィット条件です。
負の共鳴係数を許す場合は`signed_amplitudes=True`を明示し、Drude重みは正のままにします。
背景誘電率が小さければ、場の許容刻みは`sqrt(min(1, epsilon_infinity))`に比例して縮みます。
採用モデルを読み込んだ後に、実際の格子と係数で時間刻み・メモリを見積もってください。
受動性の検査は周波数格子・高周波域・漸近条件によるもので、全周波数での数学的証明ではありません。

CPを含む材料は座標指定のFDTD状態で使います。CPの物質蓄積エネルギーは追跡しておらず、
`energy_balance_applicable`はfalse、対応する収支列はNaNです。
E/Hや対応する流束・電流観測は利用できますが、NaNをエネルギー誤差ゼロと扱わないでください。

CPの仕事形式の収支は `work_balance_history` を使います。蓄積量と熱の分離とは別です。

## 通常格子TF/SFの真空・媒質検証

このソースから再ビルドしたバッチ実行ファイルを使います。旧版は
`wave_input='tfsf'` に対応していません。下の例は入力生成のみで、単位は原子単位です。
既存の両方向に放射する面電流源は `PlaneWave` で引き続き使えます。

```python
from salmonpy.fdtd import FDTD, FDTDMPI, TFSF
from salmonpy.fields import AcosPulse
from salmonpy.geometry import Geometry, Grid

pulse = AcosPulse(.001, 16., 1.2, start=.04, polarization=(.6, .8, 0.))
grid = Grid((40, 40, 40), (2., 2., 2.))
calc = FDTD(Geometry(grid, ()), (), .004, 448,
            source=TFSF(pulse, axis=2, direction=1, margin=10),
            observations=((1., 1., 1.), (1., 1., -21.)))
text = FDTDMPI((4, 2, 2)).input_text(calc)
```

伝播軸は0/1/2、方向は+1または−1です。直線偏光のAcos2パルス1本を使い、伝播軸は両端PML、
横方向は軸ごとに両端PMLまたは両端周期境界にします。再開・組み込みステップ実行には対応しません。全電場領域はPML軸で
0始まりの `margin ... N-1-margin` です。周期軸では全域です。PML軸の両側にPMLの8セルを含め各10セル以上を確保します。
観測点の補間範囲が界面をまたがないようにします。上の2点は順に全電場と散乱場を測ります。

一次元補助Yee格子の駆動点は全電場領域の最初の添字から上流に2セルです。
遠端からの反射が戻らないよう各ランクで総step数の半分だけ補助格子を延長します。
ランク当たりのメモリはO(伝播軸の格子数＋step数)、演算量は最大でstep数の二乗に比例するため、
短時間の検証に使います。離散波形との一致と連続解への収束を別々に確認し、規格化には
引き続き実測した入射場を使います。

各ランク1スレッドでパッケージをPythonから参照できる状態にし、ソース直下で
`python tools/test_tfsf_mpi.py MPI_SALMON NEW_OUTPUT --refine` を実行します。
面電流源の回帰比較には `--baseline OLD_MPI_SALMON` を追加します。

`python tools/test_tfsf_material_mpi.py MPI_SALMON NEW_OUTPUT`

平滑化なしの等方誘電体・Lorentz–Drude媒質は全電場領域内に置き、各TF/SF面の内側2セルを真空にします。
16ランク試験では全6面PMLの有限物体の散乱場を全電磁場から真空分を引いた差と比較し、
横方向を周期境界にした薄膜の反射率・透過率を伝達行列法と比較します。
透過側では散乱場に位相を合わせた真空入射場を加えてから強度を求めます。

## 座標格子でのTF/SF

再ビルドしたネイティブライブラリを使い、全6面PMLの座標格子で
`model.new_state(comm=comm, grid=(4,2,2), tfsf=TFSF(pulse,0,margin=10))` を呼びます。
メモリ上のFDTDモデルにはゼロのCurrentSourceを設定します。軸別の不均一なセル幅を使い、
各PMLとTF/SF面の間に2セル、全電場側にも真空を2セル確保します。
等方誘電体とLDに対応します。入射は軸方向で、Eは整数時刻、Hは半ステップ先です。
入射仕事を収支に含めていないためエネルギー収支判定は無効です。
補助波源は状態作成時にだけ指定し、入力の保存・再開には対応しません。
`mpiexec -n 16 python -m mpi4py tools/test_coordinate_tfsf_mpi.py` で検証できます。
