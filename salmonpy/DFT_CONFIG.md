# 物質設定からDFT・TDDFTへ接続する

[English](DFT_CONFIG.en.md)

`builtin_material_registry()`にbackend `salmonpy.dft`、model `dft`、アダプター版`1`を
明示登録します。ローカル構造・擬ポテンシャルを既存DFT APIへ渡すもので、設定解決時に
計算プログラム起動・取得・コンパイルはしません。このresolverには任意依存のASEが必要ですが、
LD/SBEの登録はASEなしでも利用できます。

## 入力レシピ

```json
{
  "schema": "salmonpy.materials/1",
  "materials": {
    "film": {"backend": "salmonpy.dft", "model": "dft", "parameters": {
      "structure": {"path": "structures/cell.xyz", "format": "extxyz", "index": 0},
      "pseudopotentials": [{"path": "pseudo/Si_rps.dat", "atomic_number": 14, "local_channel": 2}],
      "xc": "pz", "states": 32, "kmesh": [2,2,2],
      "grid": {"spacing": {"value": 0.4, "unit": "angstrom"}}
    }}
  }
}
```

数値は書式例で、収束済み条件ではありません。構造、擬ポテンシャル、XC、states、kmesh、gridは必須。
indexの既定は0です。任意electronsは選択した擬ポテンシャルの価電子数から求める中性電子数と照合します。
gridは`{"counts":[16,16,16]}`か`{"spacing":{"value":0.4,"unit":"angstrom"}}`の片方だけです。
幅は3成分やbohrも指定できます。幅解決はSTRUCTURE.mdの正の軸方向直交・周期セルに限定し、
点数指定では既存DFTの幾何の仕様を維持します。ランク数から格子を変えず、未知キーは拒否します。

参照はbase_directory内のローカル相対パスです。構造は明示CIF/extxyzで、CIFの対称性展開を除き
指定スーパーセルを保持します。混合/部分占有、電荷/磁性、非周期ASE条件は既存入口の範囲で拒否します。
擬ポテンシャルは既存KY/NC-UPF読込、原子種との一対一対応、中性電子数の検証を使います。
追加でNC-UPFヘッダーの元素名とatomic_numberを照合します。KYの元素メタデータや
擬ポテンシャルの汎関数/XC由来まで認定するものではなく、検証済みの適合した組を指定してください。
XCはpz/libxc_pz/libxc_pbeに加え、直列GS用のtbmbjに対応します。tbmbjでは任意の `cval` を指定でき、省略/nullは自動係数です。Libxc全般の対応を意味しません。

採用parametersに元参照・正規化条件・電子数・structure_record・grid_resolution・file_sha256を保持します。
読込前後のhashと、モデル作成時の再読込を照合し、変更時は明示的な再解決を要求します。
点数モードは点数を、幅モードは希望幅と実際の幅も保存します。大きい波動関数をJSONへ格納しません。

## 実行とID継承

```python
from salmonpy.builtin_materials import builtin_material_registry, material_from_catalog
from salmonpy.config import load_materials
from salmonpy.dft import SCFSettings
from salmonpy.runtime import load_runtime

registry = builtin_material_registry()
catalog = load_materials("inputs/materials.json", registry=registry)
material = material_from_catalog(catalog, "film", base_directory="inputs")
engine = load_runtime("runtime", required=["dft", "tddft", "pz", "single-rank"])
gs = material.run(engine, "new-gs", scf=SCFSettings(max_iterations=300, tolerance=1e-9), threads=1)
with gs.tddft_initial_state(executable=engine, max_steps=100, threads=1) as initial:
    with initial.new_state(dt=0.02) as state:
        j = state.step([0.001, 0.0, 0.0])  # 原子単位のA/c。戻り値は電荷電流j
        identity = state.material_id, state.definition_digest
```

計算プログラム、SCF停止条件、threads、timeout、warm startは実行引数で、固定の物質定義から分離します。
選んだXCに必要な計算プログラム機能（必要ならLibxc）を指定してください。既存DFTの検査、収束報告、
GSからTDDFTへの検証済みローダーを使い、機能・物理条件の制限を解除しません。
結晶の基本はtransverse・A/c駆動です。2回のnew_stateで既存の独立子プロセス状態を作れます。

material.runはConfiguredGroundStateを返し、resultが従来のGroundStateResultです。他の属性は委譲します。
initial_guessにはラッパー結果も従来結果も渡せ、展開後に既存のwarm start互換性検査を通します。
tddft_initial_stateは従来TDDFTInitialStateを持つConfiguredMaterialを返し、with終了時に所有初期状態を
閉じます。closeを持たないモデルのwith終了は何もしません。時間発展状態も通常どおりwithで解放します。

物質IDと定義hashは、実行中のDFT→GS→TDDFT→stateで継承します。material/GSのrecord()を結果へ明示保存できます。
このhashは固定物質入力を識別し、SCF実行・GS実体・波形・dtの識別子ではありません。
GS/TDDFT自身のmanifestとデータhashは従来どおり別に保持します。汎用のJSON TDDFT backendや
catalog.initial_statesのレシピ選択ではありません。ディスクへのID自動保存、point/run ID、MPI配置、
任意の保存済みGSの選択は後続です。model/resultを他のAPIへ渡す場合、呼出側がID対応を保持します。

## オフラインSiサンプル

```sh
python -m salmonpy.examples.configured_si RUNTIME_DIRECTORY NEW_OUTPUT_DIRECTORY
```

同梱Si入門データと明示したローカル計算プログラムを使い、構造・擬ポテンシャルを一式にまとめます。
短いGS/TDDFT計算で逆符号の波形を持つ2状態の交互実行と完全一致の再生を確認し、
既存期待値との許容誤差付き比較、物質ID・電流の記録を入力一式の外へ保存します。
各プロセス1スレッド、TDDFTワーカーは最大2つです。メモリ強制制限はありません。
接続確認であり、格子/k/時間収束済み光学計算ではありません。通信や計算プログラムビルドは行いません。

保存済みGS/1に限定した明示的なID選択は、別入口の
`tddft_from_catalog`で利用できます。[INITIAL_STATES.md](INITIAL_STATES.md)参照。
上記の汎用material構築自体は初期状態を選びません。

直列の点/run IDと結果対応表は、別層の[PointRun](POINT_RUNS.md)で保持・保存できます。
上記の未対応範囲は従来API単体の自動継承、MPI、restartに関するものです。

## GSを計算し、次の計算へ渡す

通常の`DFT.run()`は別プロセスで計算します。同じPythonプロセス内でGSを保持する場合は、
[保持GS](NATIVE_GS.md)の`NativeGSSession`を使います。汎関数・SOC・MPIの対応条件と、SCFの保存／再開はそのガイドで確認してください。
SCF未収束時は結果を保持して確認待ちにします。TDDFTへ進む前に残差を確認してください。

明示的な対称操作は `salmonpy.dft.SymmetryOperations` をDFTのsymmetryへ渡します。
操作はsym.dat資産として保持し、既定Noneは従来どおりです。縮約k点HSEのSCF継続の
対応範囲・サンプル・対称力の座標基底修正はNATIVE_GS.mdを参照してください。

### TB-mBJの直列GS入口

**原子・分子の孤立系ではTB-mBJを使用できません。** 自動係数・固定`cval`のどちらも禁止です。周期系の対応入口だけで使用します。`DFT.molecule`はモデル作成時に拒否し、生のnamelistも投入前の`python -m salmonpy.runtime check-input`で拒否します。点検が通っても計算は開始しません。

`DFT(..., xc="tbmbj", cval=None)` または `dft_from_atoms(..., xc="tbmbj", cval=1.2)` を使います。JSONの物質レシピでも `xc` と任意の `cval` を指定できます。係数はGS記録、warm startの整合性検査、TDDFT入力へ引き継ぎます。TB-mBJはモデルポテンシャルのため、全エネルギーと力は未検証の診断値として警告し、計算は続行します。ASE Calculatorによる最適化の対象にはしません。サンプルは `python -m salmonpy.examples.dft_tbmbj --help` で確認できます。今回の確認は合成密度の計算処理XC評価とインターフェース検査であり、実材料の物理精度保証ではありません。


## Libxcのグローバル混成GGAと範囲分離型混成GGA

分子と固体の新規SCFでは、`DFT.molecule(..., xc="HYB_GGA_XC_BHANDHLYP")` や
`DFT(..., xc="HYB_GGA_XC_PBE38")` のようにLibxcの正式名を指定できます。
大文字と小文字は区別しません。SOCでは `spin_orbit=True` と完全相対論的UPFを使います。

`backend.open(context)` で開いたセッションの `session.libxc_global_hybrids()` は、
リンク済みLibxcから利用可能な名前と厳密交換率の辞書を返します。動的ライブラリが一覧APIを公開していない場合は個別に名前を指定してください。
入力準備だけでは実行環境での利用可否を確定しません。SCF開始前に対応を検査します。

CPU、整数占有、対称性縮約なし、初期推定の移送なし。分子は状態数・格子点数の範囲で軌道／空間分割（スカラーのみ、範囲分離型は1ランク）、固体は複数k点でk点分割のみ。スカラー版は座標軸に沿った直交セルに限定します。固体SOCでは `states=electrons` が必要で、GSプロトコル2では右手系の非直交セルも使えます。
対象はエネルギーと一次微分を持つ3次元の交換相関一体型です。混成meta-GGA、途中再開、時間発展はこの指定では未対応です。HSE06には既存の `xc="hse06"` を使います。

分子SOCとハイブリッド汎関数の併用はVV10を含めて開発版限定です。公開版の分子ハイブリッド計算はスカラーのみ対応します。

### 長距離補正型の選択

`xc="HYB_GGA_XC_CAM_B3LYP"`（短距離19%、長距離65%）や
`xc="HYB_GGA_XC_LC_BLYP"`（短距離0%、長距離100%）を指定できます。
`session.libxc_range_separated_hybrids()` は名前ごとに `omega`（bohr⁻¹）、
`short_range`、`long_range` を返します。対象は短距離より長距離の厳密交換率が高い誤差関数型とYukawa型です。
Yukawa型には `kernel="yukawa"` が付きます。例は `HYB_GGA_XC_CAMY_B3LYP` と `HYB_GGA_XC_LCY_PBE` です。
分子のYukawa型では長距離項に (1−exp(−ωr))/r を使い、原点では ω とします。
固体では短距離に 4π/(q²+ω²)、長距離に球形打切りクーロン核と ω²/(q²+ω²) の積を使います。
Libxcの既定値を用い、外部RSHパラメータとの併用はできません。予備SCFにはPBEを使います。

誤差関数型の分子では孤立境界のクーロン核に滑らかな erf(ωr)/r 項を加えます。
誤差関数型の固体では短距離に周期的な erfc 核、長距離にガウス因子 exp(−q²/4ω²) を掛けた球形打切りクーロン核を使います。
有限k点での長距離核は打切り方に依存します。実材料ではセル・格子・k点の収束を別途確認してください。

## ハイブリッド汎関数の入力準備

HSE06・PBE0・遮蔽PBE0は同じ厳密交換の実装を使います。違いは[SHARED_HSE](SHARED_HSE.md#対象とするハイブリッド汎関数)の表にまとめています。HSE06は `DFT(..., xc="hse06")` で選びます（[DFT](DFT.md)参照）。`DFT(..., xc="pbe0")` は通常PBE0の入力を作ります。遮蔽パラメータを使う場合は、ローカルに用意したファイルを明示します。

```python
from dataclasses import replace
from salmonpy.dft import RSHParameters
from salmonpy.preparation import prepare_dft

# calculation は構造・擬ポテンシャル・格子等を指定した既存のDFTモデル
parameters = RSHParameters.from_file("Si-tf.rsh")
calculation = replace(calculation, xc="pbe0", rsh_parameters=parameters)
prepared = prepare_dft(calculation, "new-pbe0-input")
```

この処理は入力作成だけで終了します。パラメータの内容をコピーして保持し、元ファイルを後から変更してもモデルは変わりません。出力した `pbe0.rsh` のSHA256も初期推定・再開条件の照合に含めます。係数の数値的な解釈と整合性検査は計算プログラムが初期化時に行います。

厳密交換の割合は通常PBE0で25%、遮蔽モデルでは短距離25%・長距離α、範囲の係数μはbohr⁻¹です。α・μはファイルから読み、namelistへの直接指定はしません。`xc="hse06"` がHSEの名称です。

この距離分離した交換の形は、Skone・Govoni・GalliのRS-DDH（[Phys. Rev. B **93**, 235106 (2016)](https://doi.org/10.1103/PhysRevB.93.235106)）に対応します。
μの当てはめに使うモデル `ε⁻¹(q) = 1 − (1−α) exp[−q²/(4μ²)]` は大きいq（短距離）で1に近づきますが、汎関数の短距離の厳密交換割合は0.25のままです。短距離に100%の厳密交換を使うChenらのDD-RSH-CAM（[Phys. Rev. Materials **2**, 073803 (2018)](https://doi.org/10.1103/PhysRevMaterials.2.073803)）とは異なります。μを決めるモデルと、汎関数の交換割合を同一視しないでください。


入力準備は計算を開始しません。SCFの実行には、PBE0対応の計算ライブラリを指定した `NativeGSBackend` の `session.run(calculation, ...)` を使います。スカラー版の範囲は全k点の複数k点格子・k点方向のみのMPI並列・温度幅なしの占有です。縮約k点、軌道／空間分割、初期推定の移送はこの入口には含みません。`DFT.run(...)` の別プロセス実行は未対応です。自動ダウンロード・ビルドは行いません。

固体SOC＋PBE0は `spin_orbit=True, xc='pbe0'` とし、`states` に電子数を明示します。完全相対論的UPF、右手系のセル（座標軸に沿った正の直交セル以外はGSプロトコル2が必要）、対称性縮約なしの複数k点、整数占有、CPUのk点分割、`simple_dm` を使用します。新規SCFのみ対応し、以下のRSH、途中保存・再開、時間発展はスカラー版に限ります。

保持中のPBE0/RSHのSCF状態は、`snapshot()` と `restore(snapshot)` で混合履歴・交換計算の状態を含めてメモリ上に一時保存・復元できます。同じ計算状態に属するスナップショットを使います。復元処理はSCFを再初期化せず、SCF反復も行いません。ディスクからの再開とは別の機能です。共通の操作は[保持したSCF状態](NATIVE_GS.md)を参照してください。


### 保持したGSからTDDFTへ進む

PBE0・遮蔽PBE0とも、保持したGSから独立したA駆動の電子状態を作れます。

```python
model = gs.tddft_model(dt=electron_dt, max_steps=number_of_steps)
state = model.new_state("point-a")
j = state.step(A_next)  # A/c、原子単位。返り値は電荷電流密度

# 各MPIランクが別のファイルを使う。保存先フォルダはあらかじめ用意する。
checkpoint_file = checkpoint_directory / f"rank-{solver_comm.rank:08d}.bin"
state.checkpoint(checkpoint_file, False)
resumed = model.new_state("point-b")
resumed.checkpoint(checkpoint_file, True)
```

`electron_dt`、`number_of_steps`、`A_next`、保存先とMPI群は呼び出し側で指定します。
元のGSを閉じても、作成済みモデルは初期状態を保持します。新しい電子状態は他の状態の励起を引き継ぎません。
復元先は同じモデル・dt・最大ステップ数・MPI分割で作った未更新の状態です。保存時の遮蔽係数も照合し、時間発展を繰り返さずに直接読み込みます。
現在はSOCなし・全k点・k点方向MPI・4次Taylorの入口です。GSを保持するモデルが必要で、別プロセスからの自己完結した再開、MPI分割の変更はこの入口には含みません。SCFのディスク再開は下記の別APIを使います。
使い終えた電子状態とモデルは、それぞれ `close()` で閉じます。


### PBE0のSCFをディスクへ保存して再開する

混合履歴を含むSCFの途中状態を保存できます。再開時は同じ物質入力、擬ポテンシャル、遮蔽係数、SCF設定、計算ライブラリを指定します。通常は同じMPI分割を使い、k点方向のランク数を変える場合だけ下記の `repartition=True` を指定します。

```python
# 計算ノードで実行。checkpoint_directory はまだ存在しない保存先。
gs = session.run(calculation, scf=scf_settings,
                 material_id="sample", steps=100)
gs.save_scf(checkpoint_directory)
gs.close()

# 同じジョブでも、後のジョブで新しく開いたsessionでもよい。
gs = session.run(calculation, scf=scf_settings,
                 material_id="sample", restart=checkpoint_directory)
gs.continue_scf(steps=100)
```

読み込みだけではSCF反復を進めません。軌道・密度・混合履歴・交換計算の数値状態を直接復元し、`continue_scf` で続きを実行します。初期推定として軌道だけを再利用する方法とは異なります。
この入口ではPBE0・遮蔽PBE0とも全k点・k点方向のMPI分割を使い、分割を変える場合は下記の明示的な再分配を使います。遮蔽パラメータファイルの内容変更や保存ファイルの破損は、読み込み前の照合で拒否します。
元の物質入力と擬ポテンシャル・遮蔽パラメータは別途保持してください。SCFのチェックポイントと、TDDFTの電子状態のチェックポイントは別の保存物です。


### SCF再開時にk点方向のMPIランク数を変える

PBE0・遮蔽PBE0では、保存時と異なるk点方向のランク数へ再分配できます。再開先のMPI群と `decomposition=(solver_comm.size, 1, 1, 1, 1)` を指定して計算ライブラリを開き、変更を明示します。

```python
gs = session.run(calculation, scf=scf_settings, material_id="sample",
                 restart=checkpoint_directory, repartition=True)
gs.continue_scf(steps=100)
```

物質入力・k点メッシュ・擬ポテンシャル・遮蔽係数・計算ライブラリは保存時と同じものを使います。k点メッシュ自体を細かくする操作ではありません。
軌道、混合履歴、交換計算の状態はFortranが再分配し、読み込み時にSCF反復を行いません。MPIでの和の順序が変わるため、継続結果には丸め誤差程度の差が生じる場合があります。
この変更はSCFのk点方向だけが対象です。PBE0の軌道／空間分割、TDDFTのMPI分割変更には適用しません。保存元の全ランクのファイルを再開先から読める場所に保持してください。

FDTDと組み合わせた多重刻みの直接保存／再開は別の入口です。同じPBE0／遮蔽係数の証明書付きGSフォルダを`FastHSEMaterialProvider`と`NativeFastHSEBackend`へ渡すと、全k点・Taylor法・内部k点1↔2並列の一括再開を使えます。詳しくは[結合ガイド](COUPLED.md#subcycled-repartition)を参照してください。


## SOCと分子ハイブリッドを選ぶとき

SOCを使う場合は、GSとTDDFTでSOCの設定と完全相対論擬ポテンシャルを揃えます。SOCの状態数の既定は電子数の2倍です。スカラーGSをSOCのGSとして読み替えません。

現在のSOC応答の対応条件と実行例は[Niの例](NICKEL_SOC.md)を参照してください。PZ／Libxc-PZ／PBEの対応を、TB-mBJやハイブリッド、孤立分子の対応と同一視しません。

分子PBE0は `DFT.molecule(..., xc='pbe0', spin_orbit=False)` を指定します。PBEによる予備SCFの後、厳密交換25%のPBE0へ移ります。CPUの1 MPIランク、整数占有、新規の固定イオンSCFに限定します。RSH、初期軌道の取込み、途中再開、時間発展には対応していません。

分子B3LYPは`DFT.molecule(...)`で指定します。原子位置と箱の大きさはBohr、格子は各方向の点数です。`xc='b3lyp'`が標準で、`b3lyp3`（VWN3）と`b3lyp5`（VWN5）も明示選択できます。LDAで軌道を準備してから選んだ汎関数へ移るため、予備LDAと最終SCFの残差を分けて確認してください。

分子SOCとハイブリッド汎関数の併用はVV10を含めて開発版限定です。公開版の分子ハイブリッド計算はスカラーのみ対応します。

以下は閉殻スカラー用です。OpenMPは使用できます。対応する計算ライブラリを`NativeGSBackend`へ渡して実行し、`state.save_scf(...)`で保存します。別プロセスでは、同じモデルとSCF条件で`session.run(..., restart=保存先)`を呼び、`state.continue_scf(steps=...)`で必要な反復だけを続けられます。このSCF入口のMPI分割変更は対象外です。分子TDDFTと保存GSの空間・軌道MPI読み込みは[分子の電場応答](ISOLATED_TDDFT.md)を参照してください。バッチ実行の`DFT.run`とは入口が異なります。

伝播法は通常の4次Taylorを基本とし、予測修正を必須条件にはしません。B3LYPの通常入力では`n_hamil=4`、`yn_predictor_corrector='n'`が既定です。予測修正を明示的に選ぶ場合だけ、局所項と交換項を同じ時間中心で評価します。選択の妥当性は時間刻みと観測量の比較で判断してください。Pythonからの電場応答と保存／再開は、[分子TDDFTの手順](ISOLATED_TDDFT.md)に沿って使います。

### 分子SCFの外部JSONサンプル

```sh
python -m salmonpy.examples.molecular_scf --write-input molecule.json
# JSON内の擬ポテンシャル名に対応するファイルを、JSONと同じ場所へ置く
python -m salmonpy.examples.molecular_scf new-inputs --input molecule.json
# ここまでは入力準備のみ。計算用環境で明示的に実行する
python -m salmonpy.examples.molecular_scf new-scf --input molecule.json --run --build BUILD_JSON
python -m salmonpy.examples.molecular_scf new-resumed --input molecule.json --run --build BUILD_JSON --restart new-scf/checkpoint
```

`BUILD_JSON`は使用するライブラリの構築記録に置き換えます。`numbers`、`positions_bohr`、`box_bohr`、擬ポテンシャル、電子・状態数、格子、SCF条件、`steps`（最初の反復数）、`continue_steps`（再開後の追加反復数）はJSONで変更できます。サンプルのC₂H₂は保存・再開の例であり、物理的収束の保証ではありません。部分計算の保存をSCF収束と取り違えず、`summary.json`とチェックポイントの残差履歴・図を確認してください。


### 孤立系のエネルギーを比較するとき

FT法と多重極境界を使うCG法では、ポテンシャルの基準と境界条件が異なります。全エネルギーの絶対値だけを直接比較せず、同じ解法・セル・擬ポテンシャルでエネルギー差を比較してください。格子幅・箱の大きさの収束と、力との整合性はそれぞれ確認します。

力の診断では、必要に応じて複数の原子変位幅によるエネルギー差、SCF残差、格子幅への依存性を図で比較します。これらは判断材料であり、GSや光応答を使うために力の収束を達成することを必須にはしません。SCF残差が閾値に達しても、力にはEgg-box効果が残る場合があります。

実空間格子では、分子を格子に対して移動しただけでエネルギーや力が揺れるEgg-box効果があります。微小変位のエネルギー差だけで力の式を誤りと判断せず、全原子を同じ量だけ平行移動した比較と、格子幅を細かくした比較を行います。箱が有限の場合は、1格子分の平行移動後に残る差も分けて確認してください。

力の格子依存性が残っていることだけを理由に、GSや光応答の計算を自動的に不合格とはしません。力は診断情報として、格子幅・原子位置・残差と比較図を併せて提示します。研究目的に十分かどうかは利用者が判断します。


### SOCでのエネルギーと内殻補正

SOCでは交換相関ポテンシャルをスピン行列として扱い、全エネルギーの重複分も同じ行列から取り除きます。非線形内殻補正（NLCC）の力には、この行列のスピン平均を用います。スピン基底の表現を変える操作と、物質に対する磁化方向を変えてSOCの異方性を調べる操作は別です。

分子B3LYPの一様電場応答と直接保存／再開は[孤立系TDDFT](ISOLATED_TDDFT.md)を参照してください。汎関数に対応する検証記録が必要です。
