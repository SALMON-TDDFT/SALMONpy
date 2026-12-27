# バンド図

[English](BANDS.en.md)

`salmonpy.bands.BandStructure.from_salmon('band.dat')` はSALMONの
`theory='dft_band'` のブロック形式を読みます。`k_cartesian` は実際に計算した
Cartesian k (bohr⁻¹)、`energies` は (k, band, spin) のHartree値です。
`plot(reference_ev=..., ticks=[(index,label), ...])` はMatplotlibのAxesを返します。
描画には追加依存のMatplotlibが必要です。対応する配布wheelをインストールした環境で
`python -m pip install matplotlib` を実行します。PyPI公開は未実施です。
ソースからの構築では `python -m pip install ".[plot]"` も使用できますが、
Fortranなどのビルド環境が別途必要です。import時のコンパイルはありません。

保存済み `band.dat` の読み込みにはSALMON実行ファイルもMatplotlibも不要です。
描画にはMatplotlib、新しいバンド計算には対応するSALMON実行ファイルと保存GSが必要です。
`reference_ev` はeV単位の表示用エネルギー基準で、バンド番号ではありません。
表示だけを移し、保存済みHartree固有値は変更しません。経路上の占有端を0 eVにしても、
全Brillouin域のバンド端や間接ギャップを決めたことにはなりません。
以下の立方Si用経路を別のセルへそのまま流用せず、セルに合う経路を提案して確認します。

```python
from salmonpy.bands import BandStructure
b = BandStructure.from_salmon('band.dat')
ax = b.plot(reference_ev=0.0)  # 明示的に絶対エネルギーのまま表示
ax.figure.savefig('bands.png', dpi=160)
```

## 計算

新規・変更GSは収束済み・承認済み系列でも保存・残差図で停止し、人間の確認後にバンド計算の経路・条件を提案して実行します。GSとバンド計算を一括で進めません。

現在は別途構築したSALMON実行ファイルを使用します。既存のGS入力と擬ポテンシャルを
独立した作業ディレクトリへコピーし、収束済み `data_for_restart` を `seed/` にコピーします。
GSと同じ格子、セル、状態数、汎関数、擬ポテンシャル、k点数を維持し、次を変更します。

```
&calculation
 theory='dft_band'
/
&control
 sysname='Si', yn_restart='y', directory_read_data='./seed/',
 yn_reset_step_restart='y'
/
&band
 lattice='non', nref_band=24, num_of_segments=4,
 ndiv_segment(1:4)=4,4,4,4,
 kpt(:,1)=0,0,0, kpt(:,2)=.5,0,0,
 kpt(:,3)=.5,.5,0, kpt(:,4)=.5,.5,.5, kpt(:,5)=0,0,0,
 tol_esp_diff=1d-5
/
```

この例は8原子の立方Siセル用。kptはそのセルの逆格子基底の分数座標です。
原始FCCセルの経路とは異なり、折り畳まれたバンドになります。
通常のSCFと異なり、バンド反復では読み込んだ密度からのポテンシャルを固定します。
終了ログだけでなく、各k点ブロックの必要バンドの収束を確認してください。
`nref_band=24` なら最初の24バンドまでが収束判定対象です。

最後の終点を含めて描画します。計算単位に合わせた余剰点は終点の複製です。
4区間×4分割なら17点を描画し、残りの余剰点を除きます。
ファイルを読めたことだけでは経路や必要バンドの収束は確認できません。
計算時の入力・ログと実際のk座標を確認してください。

`examples/plot_bands.py band.dat bands.png` はこのSi例を描きます。
32電子・非スピン分極の占有16バンドの経路上の最高エネルギーを0 eVにします。
これは全Brillouin域のVBMやFermi準位の自動推定ではありません。
今回の12³格子・粗い経路は接続確認用であり、定量的なギャップの収束計算ではありません。
この入口自体は対称点探索・unfolding・金属の占有判定を行いません。
GS作成はDFT.md、ASEによる経路生成はASE.mdを参照してください。

## 初期状態から計算する

`BandInitialState` は読み込み時の自己完結したGSディレクトリをコピーして保持します。
入力はそのGSを生成した元のDFT入力です。再開データは `data_for_restart/`、
擬ポテンシャルなどは同じ束の中に相対パスで置いてください。
バイナリの生成条件と入力の物理的一致は利用者が確認します。ハッシュ検査だけでは
異なる計算由来のGSを判別できません。

```python
from salmonpy.bands import BandInitialState, BandPath
from salmonpy.fdtd import SalmonExecutable

# この環境の監査済み実行ファイルと記録済みSHA256を利用者が指定する。
engine = SalmonExecutable(executable_path, validated_sha256)
path = BandPath(
    vertices=[[0, 0, 0], [.5, 0, 0], [.5, .5, 0], [.5, .5, .5], [0, 0, 0]],
    intervals=[4, 4, 4, 4], labels=['Γ', 'X', 'M', 'R', 'Γ'],
)
with BandInitialState.from_salmon('gs-bundle', 'gs.inp', executable=engine) as gs:
    result = gs.run(path, 'new-band-run', bands=24,
                    tolerance=1e-5, max_iterations=300, threads=2)
# 任意の明示的なエネルギー基準。0.0なら絶対エネルギー表示。
ax = result.plot(reference_ev=0.0)
ax.figure.savefig('bands.png', dpi=160)
```

- `vertices` は当該セルの逆格子の分数座標、`intervals` は各区間の分割数。
  最大10区間。始点と最後の終点を含め、描画用の余剰点は自動的に取り除きます。
- `bands` は必要な収束バンド数。`tolerance` は固有値変化の許容値（Hartree）。
  これは離散化・k点数・擬ポテンシャル由来の誤差限界ではありません。
- 保存先は初期束の外にある新規ディレクトリ。`native/` にコピーした初期ファイル、
  実際の入力、ログ、未加工の出力を、`result/` に配列と単位・条件を保存します。
  追加の図は `result.plot` で生成します。図の失敗で完了済みの計算を失いません。
- 同じ `gs` から異なる `path` を何回でも計算できます。前の計算の状態は再利用しません。
  `with` の終了で保持した初期コピーを解放します。計算結果の保存先は残ります。
- 正常終了に加え、全k点ブロックの `bands` 本が収束し、実際のk座標が指定と一致した
  場合だけ結果を返します。未収束・中断・旧実行ファイルで判定情報がない場合はエラー。
  失敗時も `band-run.json` と `native/stdout.log` を残します。

この入口の対応範囲は固定イオン・周期系・非スピン分極のPZ／Libxc-PZ／Libxc-PBEです。
Libxcには対応する別途構築のSALMONが必要です。TB-mBJ、SOC、DC、構造最適化、
MPI起動はこの入口では未対応です。元入力の解析出力と並列配置は引き継がず、
単一MPIランクのバンド計算として実行します。ソルバーの反復設定は引き継ぎ、
`nscf` は `max_iterations` に置き換えます。この回数は本体の規約どおり
全k点ブロックにわたる累積反復数の上限であり、ブロックごとの回数ではありません。

`band_status.dat`に`SALMONPY_BANDS_V1`を出力する計算プログラムが必要です。
旧wheelの対応OS一覧は、この外部実行ファイルの動作保証ではありません。
実GS結合テストはmacOS arm64で実施しました。斜交セルの検証は本体の経路生成・
k設定処理の単体テストであり、斜交セルのGS全体を検証したものではありません。

## 任意のk点列

`ExplicitKPoints(kpoints)` はASEに依存しない、分数座標 `(nk,3)` の読み取り専用コピーです。
`BandInitialState.run` に `BandPath` の代わりに渡せます。本体には
`&band/file_band_kpoints` を使い、点数に続く3列の分数座標を読み込ませます。
再補間は行わず、末尾の計算用余剰点だけを追加・除去します。
この列自体は経路の切れ目やラベルを持たないので、`BandRun.plot` では描画せず、
ASEなどの経路情報を持つ側で描画します。ASE接続は独立した [ASE.md](ASE.md) を参照。

## 高対称点を結ぶ経路の自動設定

任意依存 `ase f90nml seekpath` を導入すると、セルと原子配置から経路を選べます。対応するSALMONpy wheelの導入後に `python -m pip install ase f90nml seekpath` を実行します。ソース構築時は追加依存 `[bands]` も指定できます。手動経路にSeeK-pathは不要です。

```python
from salmonpy.ase import atoms_from_initial, automatic_bandpath, run_bands

atoms = atoms_from_initial(initial)
path = automatic_bandpath(atoms, reference_distance=0.025)
print(path.path)  # 点名とコンマで区切った経路。ここでは計算を起動しません。
# 経路を確認してから、保存GSを使った計算を明示的に実行します。
result = run_bands(initial, atoms, path, 'new-bands',
                   bands=number_of_bands, reference_ev=energy_zero_ev)
```

`run_bands(initial, atoms, directory='new-bands', bands=..., reference_ev=...)` と経路を省略しても自動設定します。条件を変える場合は `path_options={'reference_distance': 0.04, 'symprec': 1e-5, 'with_time_reversal': True}` を渡します。点間隔の目安はÅ⁻¹、対称性判定の許容値はÅです。`ase-input.json` に方式、ライブラリ版、点名、生成条件を保存します。エネルギーの基準は引き続き利用者が指定します。

SeeK-pathのHPKOT経路を元のセルの逆格子座標へ戻したものを使用します。GSのセル・原子配置を標準化／回転して置き換えません。スーパーセルでは原始胞の経路になり、点名がスーパーセルの高対称点を表さない場合があります。ライブラリの警告を確認してください。磁性体・SOCでは構造だけの対称性判定では不十分な場合があり、`with_time_reversal` を物理条件に合わせて指定し、必要なら手動経路を使います。自動設定は3方向周期系用です。孤立分子や、真空を含む二次元材料でk_z=0の面内経路だけを描く場合は、目的に合う手動経路を指定してください。

サンプル `ase_bands` は外部JSONの `path: null` で自動設定、文字列なら手動設定です。自動設定の条件は `automatic`、手動の点数は `points` で変更します。対称点経路はバンド図の表示用で、GSやRTのBrillouin域積分のk点分割を変更しません。

経路の定義：[Hinumaら, Computational Materials Science 128, 140 (2017)](https://doi.org/10.1016/j.commatsci.2016.10.015)。

## 保存結果を研究記録へ渡す

`result.research_record_data()`で保存済みのバンド配列と計算条件を取り出せます。再計算・描画・エネルギー基準の移動は行いません。保存形式と記録の一致の検査は、物理的な収束とは別です。残っている付随ファイルの扱いと照合の範囲は[出力の説明](OUTPUTS.md#保存済みバンド結果の照合範囲)を参照してください。
