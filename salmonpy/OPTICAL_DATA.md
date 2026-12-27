# CC0光学定数と採用済み材料モデル

[交換計算用の結晶テンプレート](FAST_HSE_SYMMETRY.md)を参照してください。

RefractiveIndex.INFOがCC0として公開する数値データの小さな固定スナップショットです。
ネット接続なしで一覧・元のn/k・測定条件・出典・採用済みモデル・保存候補を参照できます。
読み込み時にダウンロード、フィット、コンパイル、MPI初期化、SALMON計算は行いません。
波長からの単位変換とn/kからepsilonへの変換は同梱Fortran計算ルーチンで実行します。

```python
from salmonpy.examples.optical_materials import usage
from salmonpy.optical_materials import list_materials, load_material

for row in list_materials():
    details = usage(row)
    adopted = row.get('recommended_response')
    label = adopted['name'] if adopted else (details['fdtd_route'] or 'frequency-domain only')
    print(row['id'], label, details['fit_wavelength_nm'])

data = load_material('au-johnson-1972')
print(data.metadata['doi'], data.metadata['conditions'])
# 全元データ: data.omega (原子単位), data.energy_eV, data.nk, data.epsilon
model, report = data.model()  # 保存済み係数を読むだけ。再フィットしない
print(report)  # LD and CP reports have different fields
# この状態作成はAuのLDモデル用。CPは対応する座標格子FDTDで使います。
state = model.new_state(dt=0.01)
state.close()
# 別候補を明示選択する場合: data.model(poles=8)
```

## 現在の採用モデル

model()が読み込む既定値です。CL参照はUrbach裾付きで、FDTDではそのCP近似を使います。項数はFDTDで保持する項数（銀はDrudeを含む）です。相対RMSは校正帯域の複素誘電率に対する値で、最大誤差や物理精度の保証ではありません。

| ID | 採用モデル | FDTD項数 | 全体相対RMS |
|---|---|---:|---:|
| au-johnson-1972 | LD | 6 | 4.11451% |
| ag-johnson-1972 | cp8-refit-20261209 | 8 | 2.32482% |
| cu-johnson-1972 | LD | 6 | 4.59724% |
| al-mcpeak-2015 | LD | 4 | 0.161883% |
| si-aspnes-1983 | cp5-refit-20261209 | 5 | 1.25549% |
| sio2-rodriguez-2016 | LD | 1 | 0.0429784% |
| al2o3-zhukovsky-2015 | cl-6-relative-urbach-20261209 | 42 | 4.61053e-05% |
| tio2-siefke-2016 | cl4-urbach-20261209 | 56 | 0.0339102% |
| ta2o5-rodriguez-2016 | cl-4-log-urbach-20261209 | 71 | 1.16253% |
| hfo2-franta-2015 | cl2-cl6-urbach-10ev-20261209 | 79 | 0.0739959% |
| sin-beliaev-2022 | tl1-cp17-20261212 | 17 | 0.00337295% |

## 元データと保存済みLD候補

以下の極数・誤差は保存しているLD候補です。現在の採用値は上の一覧を参照してください。

| ID | 元の測定資料 | 条件の概要 | 候補極数 | epsilonの相対RMS |
|---|---|---|---:|---:|
| au-johnson-1972 | Johnson・Christy (1972) | 室温 | 6 | 4.11% |
| ag-johnson-1972 | Johnson・Christy (1972) | 室温 | 20 | 2.62% |
| cu-johnson-1972 | Johnson・Christy (1972) | 室温 | 6 | 4.60% |
| al-mcpeak-2015 | McPeakほか (2015) | Siから剥離した蒸着Al膜、150 Å/s | 4 | 0.162% |
| si-aspnes-1983 | Aspnes・Studna (1983) | 室温、<111>、n型2.3×10^14 cm^-3 | 6 | 4.65% |

元データの波長範囲全体を保持しています。初期のフィット要求は1.5–6 eVで、
実際に含まれた測定点の端はcatalog/listのfit_band_eV_actualに記録します。
波長の丸めと離散的な測定点のため、要求端点と実際の適用帯域は一致しません。
表の誤差は指定帯域の複素epsilon全体に対する非重み付き相対RMSです。
各周波数の最大誤差や反射率・共鳴周波数の誤差を5%以内と保証するものではありません。

保存済みLDには残差と内部時間スケールによるスクリーニング候補を含みます。採用済みCPは利用者が選んだ別のモデルです。
現在の選択候補はSciPyの最適化終了条件に達しています。
データに対する残差が小さいことと、最適化の収束・物理精度・大域最適解は別です。
元の測定条件を別の薄膜、温度、結晶、表面粗さへ無条件に移用しないでください。

## 選択と警告

各極数の候補と目的関数をカタログに記録しています。
極数ごとに重み付き目的関数の小さいSciPy候補を選び、他の試行はalternative_trialsに保存します。
LD候補の整理では、相対RMSが5%以下、recommended_dt*omega_maxが0.01以上、測定点の重み付き局所誤差が10%以下から最少極数を選びます。人間が採用したCPをこの基準で選び直すことはありません。
安定性・物理精度の保証でも、他候補の利用禁止でもありません。
Agの既定は採用済み8項CPです。減衰幅を制約した20極LDも保存しています。12極の候補（全体RMS2.74%、局所誤差26.7%）も明示指定できます。
Alの4極モデルのRMSは0.162%です。他の候補はalternative_trialsに記録しています。
Siの既定は採用済み `cp5-refit-20261209` です。保存済みLD6（4.65%）とLD8（3.53%）は`.model(poles=6)`／`.model(poles=8)`で明示指定できます。
acceptedは全体RMSの判定だけなのでcatalog_qualityも確認してください。
明示的な極数指定、精度不足、未収束、帯域外励起は警告で知らせます。
計算可能な候補を一律に停止しません。場のCFLと時間刻みの収束は別途確認します。

n+i*kからepsilonへの変換は非磁性mu=1、時間規約exp(-i omega t)です。
P/Jは分散極のみ、瞬時背景はepsilon_infinityです。[LD.md](LD.md)を参照してください。
材料を一度読み込み、同じmodelから独立した状態を作って再利用してください。

## 元データと権利・再現

- データベース: https://github.com/polyanskiy/refractiveindex.info-database
- 固定コミット: e6d15e364f70de1cad8a96a20f75689f2fba8b21
- 公式配布条件: https://refractiveindex.info/about （CC0-1.0）
- データベース引用: M. N. Polyanskiy, Scientific Data 11, 94 (2024), https://doi.org/10.1038/s41597-023-02898-2
- 個別論文DOI: https://doi.org/10.1103/PhysRevB.6.4370 、https://doi.org/10.1021/ph5004237 、https://doi.org/10.1103/PhysRevB.27.985

optical_data/rawに元YAMLをバイト同一で保持し、CC0-1.0.txtに元のライセンス、
SOURCE_README.mdに上流README、catalog.jsonにパス・URL・コミット・SHA256・測定条件を保持します。
元論文PDF・図版・ウェブサイト本文は取り込みません。コードのライセンスとデータのCC0を区別します。
元データと派生係数も区別し、読み込み時に元ファイルと選択係数のチェックサムを確認します。

全試行の再計算は明示操作です。導入済みwheelではSDK内のtoolsから実行できます。

```bash
python tools/fit_optical_materials.py NEW_RESULTS --poles 2 4 6 8 --initial-recorded
```

このLD再フィット用ツールは[LD.md](LD.md)の補間参照付き標準方式です。
極数・帯域は--polesと--energy-rangeで明示します。保存済み係数はデータとして読み込み、
再フィットでは自動更新しません。採用した結果を出力する場合だけ--export-catalogを明示します。
ネットからの再取得や既存の計算の実行はしません。

再フィットには任意依存 `salmonpy[fit]` が必要です。保存済みモデルの読み込みには不要です。

## 酸化物薄膜の追加

11データセットを保持します。酸化物は単結晶の一般値ではなく、次の試料条件のscalar n,k表です。

| ID | 試料 | 保存LD極数 | LD相対RMS |
|---|---|---:|---:|
| sio2-rodriguez-2016 | 300 °C基板上への反応性電子ビーム蒸着膜 | 1 | 0.0430% |
| al2o3-zhukovsky-2015 | Si上20 nm ALD膜、成膜温度120 °C | 1 | 0.0332% |
| tio2-siefke-2016 | 350 nm ALD膜、広帯域測定と分散モデル | 8 | 4.47% |
| ta2o5-rodriguez-2016 | 300 °C基板上への反応性電子ビーム蒸着膜 | 2 | 2.39% |
| hfo2-franta-2015 | c-Si上112.7 nm蒸着膜、非晶質／微細多結晶、室温 | 1 | 1.29% |

要求帯域は1.5–6 eVです。Al2O3表は短波長端のため実際の上限が約5.88 eVであり、
各entryのfit_band_eV_actualが有効範囲です。表の波長全域をこのモデルで保証しません。
保存している旧TiO2 LDの8/10極は残差基準を満たしますが最適化上限に達したため警告を保持します。
多くの元表は測定を分散モデル／Kramers–Kronig解析で再構成した光学定数であり、
未加工の実験点とは区別します。吸収係数がないnのみの資料にk=0を補うことはしていません。
旧66試行と酸化物22試行を合わせて88試行を保持します。

## 元データとLDのテンソル表現

誘電率は相対誘電率epsilon[i,j]、座標は実験室xyz、時間規約exp(-i omega t)です。
`data.epsilon_tensor` は(N,3,3)です。LDモデルの `model.permittivity_tensor(omega)` は
omega.shape+(3,3)を返します。複素吸収成分は保持され、戻り値は読み取り専用です。CPモデルにはこのLDテンソルAPIはなく、等方CPを受け付ける座標格子FDTDで使います。
scalar n,k資料で方向依存性が不明なら独立1成分のみを保存し、epsilon_ij=epsilon*delta_ij
として展開します。非対角は0で、対角3方向は同じ値です。異方性がないという実証ではなく、
方向情報のない資料に対する等方モデル仮定です。tensor_representation等に記録します。

```python
from salmonpy.optical_materials import load_material
from salmonpy.ld import LorentzDrude

data = load_material("sio2-rodriguez-2016")
measured_tensor = data.epsilon_tensor
model, report = data.model()
tensor = model.tensor_config  # LDTensorModelConfig: independent_components == 1
response = LorentzDrude.from_config(tensor)  # standalone / A-endpoint adapter
# FDTD(geometry, materials=(tensor,), dt=..., steps=...)
# LDMaterialProvider(tensor) is also accepted for MPI response groups.
```

FDTDはこの圧縮された等方テンソルを既存係数へ損失なく渡し、更新順・数式を保ちます。
A端点LDアダプターでも共通設定を使えますが、返すJは分散極のみで、瞬時背景は場側で別途扱います。
このスカラーデータから一般の異方性は決まりません。方向依存性を扱う場合は独立したテンソルデータを用意し、
テンソルのフィット・回転・非対角成分の場の更新はLDとFDTD_MATERIALSガイドを参照してください。
成分を黙って捨てる変換はしません。


## 減衰幅とフィットの確認

幅の下限はモデルの条件として選びます。小さすぎると測定点間に鋭い構造が入り、
大きすぎると本来の構造を広げます。どの下限でも、新しいLDフィットは[LD.md](LD.md)の
補間参照付き標準方式です。実部・虚部と測定点・点間の残差を比較し、透明域は別に確認します。

同梱Ag20候補の幅下限は0.002 auですが、測定から確定した幅ではありません。
係数の読込みではフィットを実行しません。新しい結果には実際の初期係数・幅下限・
補間参照・最適化設定を記録します。再現にはその記録と同じソフトウェア版を使います。
新しい係数は、対象用途に採用するまでは比較候補です。

## 読込時に照合する情報

一覧の形式とライセンス識別子・同梱ライセンス文のハッシュ、選んだ測定表のファイル名とハッシュを確認します。対応する表は波長・n・kの3列で、波長の正値と単調増加、n/kの非負、全値の有限性を確認してから周波数へ変換します。保存済みLDモデルの選択時には、係数のハッシュも照合します。読込はフィッティングやダウンロードを行いません。

出典・試料条件・適用帯域は記録として参照してください。ハッシュの一致だけでは、手元の試料への適用性やフィットの局所誤差、帯域外応答の精度を保証しません。推奨候補や残差の警告を確認し、対象帯域で測定値とモデルの実部・虚部、残差を比較します。スカラー測定値を対角テンソルへ埋め込むことは等方性の仮定で、独立した異方性測定ではありません。

## 材料別の読み出し方

`load_material(ID)` で各材料を読み込みます。返るモデルとFDTDでの扱いは次のとおりです。

| 材料 | APIと用途 |
| --- | --- |
| Au、Cu、Al、SiO₂ | `model()` でスカラーLD。名前付きの保存済みCP候補は `cp_model(name)` で選択。 |
| Ag、Si、Al₂O₃、TiO₂、Ta₂O₅、HfO₂、SiN | `model()` でスカラーCP。座標格子のFDTD状態で利用。 |
| `hbn-grudinin-2023`、`hbn-grudinin-2023-visible` | `model()` で結晶座標系のLDテンソル。近赤外位相用と可視用の校正条件を確認。 |
| `alpha-moo3-toksumakov` | `model()` で250–1700 nmの周波数領域テンソル。軸順は `a, b, c`。座標格子FDTDの固有偏光は `fdtd_cp_model("a")`、`fdtd_cp_model("b")`、`fdtd_cp_model("c")` で取得。 |
| `aln-feneberg-2013` | `model()` で200–1700 nmの周波数領域テンソル。座標格子FDTDの固有偏光ごとに `fdtd_cp_model("ordinary")` または `fdtd_cp_model("extraordinary")` を使用。用途と紫外の制約は返り値のレポートを参照。 |
| `ge-nunley-2016` | `model()` で200–1700 nmのGaussianモデル。座標格子FDTDには `fdtd_cp_model("isotropic")` でCP155極モデルを取得。100 nm膜の近赤外検証と微弱吸収の制約はレポートを参照。 |
| `gap-bulk-three-component` | `model()` で室温バルクGaPの200–1700 nm等方誘電率。間接吸収端、直接遷移、紫外を3成分で表現し、`permittivity(omega)` で評価。座標格子FDTDには `fdtd_cp_model("isotropic")` でCP243を取得します。 |

周波数領域テンソルは `model, report = material.model()` で取得し、`model.permittivity_tensor(omega)` で評価します。`omega` は原子単位の角周波数です。`wavelength_to_frequency(wavelength_um)` で真空波長から換算できます。

<a id="catalog-models-fdtd"></a>

### カタログ全モデルからFDTDへ

全IDと使用経路は `python -m salmonpy.examples.optical_materials` で一覧にします。
`python -m salmonpy.examples.optical_materials --material ID --usage` はモデルをロードせずに、
出典・試料条件、誘電率評価API、適用帯域、FDTD経路と検証記録を表示します。
`fit_wavelength_nm` は周波数領域モデルの適用帯域、`fdtd_verified_wavelength_nm` は
記録されたFDTD検証帯域です。後者が `null` の場合、帯域全体の検証済みという意味にはなりません。
偏光別の検証や個別波長の比較は `metadata.fdtd_cp_fit` や返り値の `report` を確認します。

| 一覧のFDTD経路 | FDTDへ渡すモデル |
| --- | --- |
| `scalar_ld`、`coordinate_grid_scalar_ld`、`coordinate_grid_scalar_cp` のスカラー材料 | `model, report = material.model()` で採用済み係数を読み、座標格子FDTDへ渡します。CPの別候補を選ぶ場合は `cp_model(name)` を使います。 |
| `tensor_ld` | `model, report = material.model()` でテンソルを読み、結晶主軸と格子軸を対応づけます。hBN・MgF₂のゼロ吸収はモデルの仮定です。 |
| `fdtd_loader` が `material.fdtd_cp_model(axis)` | MoO₃は `"a"`、`"b"`、`"c"`、AlNは `"ordinary"`、`"extraordinary"`、GeとGaPは `"isotropic"`。各呼び出しはスカラーCPを返します。軸の選択は入射偏光と結晶方位に合わせます。周波数領域応答の取得は `model()` を使います。 |
| FDTD経路が `null` | 周波数領域用の材料です。FDTDには別途検証済みの時間領域モデルが必要です。 |

`wavelength_to_frequency([0.532])` の入力は **µm**（0.532 µm = 532 nm）、返る `omega` は原子単位の角周波数です。
スカラーは `permittivity(omega)`、テンソルは `permittivity_tensor(omega)` を使います。
FDTDに渡す `dt` は原子単位です（1 au ≈ 24.188843 as）。たとえばNiの検証条件を再現する場合は、
準備済みの座標格子と光源・境界・観測点に対して次のように指定します。

```python
from salmonpy.fdtd import FDTD
from salmonpy.optical_materials import load_material, wavelength_to_frequency

material = load_material("ni-johnson-1974")
model, report = material.model()
omega, _ = wavelength_to_frequency([0.532])
epsilon = model.permittivity(omega)
# geometry、source、boundaries、material_ids、pml_thickness、observations は準備済み。
calculation = FDTD(
    geometry, (model,), dt=2.400 / 24.18884326505, steps=len(source.samples),
    source=source, boundaries=boundaries, material_ids=material_ids,
    pml_thickness=pml_thickness, observations=observations,
)
calculation.prepare("NEW_INPUT_DIRECTORY")
```

格子・光源の作り方、準備済み入力からの実行は[座標格子FDTD](FDTD_MATERIALS.md#座標を指定した格子でfdtd状態を使う)を参照します。
新しい試料や帯域向けに係数を作る場合は[光学フィットからFDTDの研究手順](RESEARCH_WORKFLOWS.md#3-光学定数のフィットからfdtd)へ進みます。
既存モデルの再利用では、使用する試料・偏光・パルス帯域を確認して座標格子の準備に進めます。

| モデルID | 選択・検証上の注意 |
| --- | --- |
| `w-weaver-1975` | CP9。200–1700 nmでFDTDと同じ係数の伝達行列を照合。近赤外の誘電率実部のゼロ交差は参照より約17 nm長波長側です。 |
| `ti-johnson-1974-shortband-ld5` | 200–800 nm用。FDTD検証は205–780 nm。 |
| `ti-johnson-1974-longband-ld3` | 800–1700 nm用。FDTD検証は820–1650 nm。実測との比較は821、1393 nmの保留2点です。 |
| `ni-johnson-1974` | 200–1700 nmでFDTD検証。1.25 nmの最小x幅を用いた検証格子でCFL上限は2.761 as、2.400 asで検証、3.750 asは初期化時に拒否。別の格子ではCFLを計算し直します。 |
| `pt-tselin-2024` | 200–1700 nmでFDTD検証。元データは石英上の80 nm蒸着膜、FDTDの検証は真空中の30 nm自立膜です。 |

Tiでパルスの有意なスペクトルが800 nmをまたぐ場合は、全パルス帯域を覆う単一の因果的材料モデルを選びます。
同じ係数を用いた伝達行列との一致は、その条件でのFDTDの数値精度を示します。手元の試料への適合性は、出典と試料条件、フィット残差で別に判断します。

### GaPの周波数応答とFDTD

`gap-bulk-three-component` は室温バルクGaPの等方モデルです。真空波長200–1700 nmで、`material.model()` は採用済み3成分Cody–Lorentzの周波数応答を返します。係数の出典はカタログの `sources` を参照してください。座標格子FDTDには同じIDからCP243を読み出します。

```python
from salmonpy.optical_materials import load_material

material = load_material("gap-bulk-three-component")
cp, report = material.fdtd_cp_model("isotropic")
# 準備済みの座標格子FDTDで materials=(cp,) を指定。
```

真空中の100 nm自立膜・垂直入射で、200–1700 nmの反射率・透過率・吸収率を検証しました。伝搬方向の格子幅は2.5 nmと1.25 nm、時間刻みは両格子とも3.75 as、観測窓は240 fsと360 fsです。1.25 nm格子・360 fsで、同じCP243を使った伝達行列解との差は最大0.161パーセントポイントでした。採用済み3成分モデルを使った伝達行列解との差は、399 nmの反射率で10.77ポイント残ります。

450 nmの吸収率は1.25 nm格子・360 fsで9.69%、3成分モデルの伝達行列解で10.63%でした。CP243の近似には532 nm付近に人工的な構造が残ります。550 nmの吸収率は1.25 nm格子で240 fsの0.00945%から360 fsの0.01168%に変化し、CP243の伝達行列値は0.01234%でした。この条件での弱吸収は概算に使えます。長波長の微小吸収は今回の観測窓では定量できません。格子別の誤差、観測窓の差、比較点の数値は `report["validation"]` に収録しています。

#### (110) GaPの第二高調波発生

室温バルクGaPの **1313 → 656.5 nm** のSHGには、Shojiらがバルク試料で測定した `|d₃₆| = |d₁₄| = 36.8 pm/V` を使います。式では単一ドメインの結晶座標で `d₁₄ > 0` と定めます。 [Shojiらの測定・表11](https://doi.org/10.1364/JOSAB.14.002268)

右手系の格子軸を、膜法線 `x ∥ [110]`、ポンプ偏光 `y ∥ [−1 1 0]`、生成光の偏光 `z ∥ [001]` に揃えます。1313 nmの `Ey` に対して非線形分極は `Pz = −2 ε₀ d₁₄ Ey²` です。この座標では `d_zyy = −36.8 pm/V` を使います。

座標格子FDTDのポンプ用と生成光用の入力を、同じCP243膜、格子、時間刻みで準備します。両入力の作成時に `materials=(cp,)` を指定し、膜の材料IDを1とします。ポンプ側は1313 nmの `Ey` を励起し、生成光側の入射源はゼロにします。面内一様な垂直入射では、`Ey` と `Ez` の伝搬方向のYee座標が揃うため、`Ey` の二乗の時間差分を `Ez` 成分の電流へ直接入れられます。

```python
from pathlib import Path
import numpy as np
from salmonpy.fdtd import FDTD, chi2_axis_current
from salmonpy.optical_materials import load_material

material = load_material("gap-bulk-three-component")
cp, _ = material.fdtd_cp_model("isotropic")
shg = material.metadata["nonlinear_optics"]["shg_d14_1313_nm"]
pump = FDTD.from_input("PUMP_DIRECTORY/fdtd.json")
signal_dir = Path("SIGNAL_DIRECTORY")
signal = FDTD.from_input(signal_dir / "fdtd.json")
ids = np.load(signal_dir / "fdtd-material-ids.npy", allow_pickle=False)
d_map = np.where(ids[2] == 1, shg["orientation"]["signed_d_zyy_pm_per_v"], 0.0)
with pump.new_state() as fundamental, signal.new_state() as generated:
    old = fundamental.electric_component(1)
    for _ in range(pump.steps):
        fundamental.step()
        new = fundamental.electric_component(1)
        generated.step(current=chi2_axis_current(old, new, d_pm_per_v=d_map, dt=pump.dt, axis=2))
        old = new
    trace = generated.history[:, [0, 4]]
```

`trace` の列は時刻と `Ez` で、どちらも原子単位です。656.5 nmの成分を抽出します。この使い方は指定方位での非枯渇ポンプ近似です。非線形係数の適用はこの波長対に限ります。

100 nm自立膜への垂直入射で7ケースを検証しました。時間刻み0.006 fsで、2.5 nm格子・108–132 fsの前方出力は入射強度0.1／0.4 GW/cm²で **0.32559／5.20945 W/cm²** でした。両格子で強度4倍に対する出力比は16.00でした。多重反射を含むCP243の平板解析解との最大相対差は2.5 nm格子で0.186%、5 nm格子で0.761%です。3成分モデルを使った解析解との差はそれぞれ0.417%、0.994%でした。格子間の出力差は0.596%、84–108 fsと108–132 fsの観測窓差は最大0.000003%です。`[001]` 偏光を入射した対照では、生成場は全観測時刻でゼロでした。詳細は `nonlinear_optics.shg_d14_1313_nm.fdtd_validation` にあります。

#### (110) GaPの差周波発生

**800 nmと1550 nmから1653.33 nm** を生成する非枯渇ポンプDFGを収録しています。両ポンプと生成光の線形分散にはCP243を使います。二次非線形係数は、Shojiらが1313→656.5 nmのSHGで測定したバルク値 `|d₁₄| = 36.8 pm/V` を基準とし、3成分Cody–Lorentzモデルの各波長での `Re(ε) − 1` の積を使ってMiller則で換算した **33.34 pm/V** です。1064→532 nmでの測定値70.6 pm/Vを基準にすると53.30 pm/Vとなり、同じ入射強度での絶対出力の予測は **約2.56倍**になります。これは測定点の選択に対する感度です。 [Shojiらの測定・表11](https://doi.org/10.1364/JOSAB.14.002268)

SHGの例と同じ右手系で、膜法線を `x ∥ [110]`、両ポンプを `y ∥ [−1 1 0]`、生成光を `z ∥ [001]` に揃えます。ポンプ用の入力は800 nmと1550 nmの `Ey` を同時に励起し、生成光用の入力は入射源をゼロにします。両入力のCP243膜・格子・時間刻みを揃え、SHG例の `d_map` を次のように指定します。合成ポンプ電場を二乗して得る `Ez` 電流で生成側を進め、出力から1653.33 nmを抽出します。

```python
dfg = material.metadata["nonlinear_optics"]["dfg_d14_800_1550_nm"]
d_map = np.where(ids[2] == 1, dfg["orientation"]["signed_d_zyy_pm_per_v"], 0.0)
```

真空中の100 nm自立膜に垂直入射する8ケースを、時間刻み0.006 fsで検証しました。2.5 nm格子・132–180 fsの出力と、多重反射を含む両解析解の比較を示します。

| 800 / 1550 nmの公称入射強度（GW/cm²） | FDTD（W/cm²） | CP243解析解（W/cm²） | 3成分モデル解析解（W/cm²） |
| --- | ---: | ---: | ---: |
| 0.1 / 0.1 | 0.104153 | 0.104156 | 0.100404 |
| 0.4 / 0.1 | 0.416512 | 0.416625 | 0.401617 |
| 0.1 / 0.4 | 0.416660 | 0.416625 | 0.401617 |

800 nm側、1550 nm側の入射強度をそれぞれ4倍にしたとき、出力は3.9990倍、4.0005倍でした。後半窓の細格子ではCP243解析解との差は最大0.027%、3成分モデル解析解との差は3.71–3.75%です。基準ケースの2.5 nmと5 nmの格子差は0.100%、84–132 fsと132–180 fsの観測窓差は最大0.116%でした。1550 nm単独入射の後半窓での差周波成分は `7.83e−17 W/cm²`、両ポンプを `[001]` 偏光にした対照の生成場は全観測時刻でゼロでした。各ケースの波長・強度・誤差と検証記録は `nonlinear_optics.dfg_d14_800_1550_nm.fdtd_validation` にあります。

### LiNbO₃の線形誘電率テンソル

`linbo3-zelmon-1997` は21 ℃の無添加コングルエント・バルクLNです。ZelmonらのSellmeier分散をそのまま誘電率に変換します。[バルクの出典](https://doi.org/10.1364/JOSAB.14.003319)

`linbo3-kovalevich-2016-xcut` は、He⁺イオン注入を用いて作製し、LN基板上のSiO₂に接合した厚さ700 nmの単結晶Xカット薄膜です。著者らの分光エリプソメトリー（測定範囲300–1700 nm）の公表分散式を使います。[薄膜の出典](https://doi.org/10.1364/OL.41.005616)

両モデルの適用帯域は **400–1700 nm** です。結晶座標の順序は `x, y, z` で、対角は `εo, εo, εe` です。Xカットでは結晶 `x` が膜法線、光軸 `z` は膜面内です。実験室座標で評価するときは、結晶の単位軸を実験室座標で表して列に並べた行列 `R` を用い、`R @ epsilon_crystal @ R.T` と回転します。透明域での `k=0` はモデル近似で、吸収評価には使えません。

```python
from salmonpy.optical_materials import load_material, wavelength_to_frequency

omega, _ = wavelength_to_frequency([1.550])
bulk, _ = load_material("linbo3-zelmon-1997").model()
film, _ = load_material("linbo3-kovalevich-2016-xcut").model()
epsilon_bulk = bulk.permittivity_tensor(omega)
epsilon_film = film.permittivity_tensor(omega)
```

1550 nmでの複屈折 `n_e − n_o` は、バルクが **−0.07355**、薄膜が **−0.05386** です。薄膜とバルクの差は **+0.01969** で、薄膜の絶対値が約27%小さくなります。薄膜の値は公表分散式から評価した値です。

#### FDTDに渡すLNのLDテンソル

`fdtd_ld_model()` は公表分散式と等価な無減衰Lorentz–Drudeテンソルを返します。バルクは各偏光にLorentz 3極、薄膜は各偏光にLorentz 1極とゼロ周波数のDrude 1項を持ちます。薄膜のDrude項は分散式の波長二乗項に対応します。

`optic_axis` は結晶の光軸 `z` を表す実験室座標の単位ベクトルです。次の薄膜例は計算格子の `z` 方向が膜法線（結晶 `x`）、格子の `y` 方向が光軸です。この配置の垂直入射では `E_y` が異常光、`E_x` が常光です。試料の積層を再現する場合、SiO₂とLN基板は別の層として設定します。

```python
from salmonpy.optical_materials import load_material

bulk_ld, _ = load_material("linbo3-zelmon-1997").fdtd_ld_model(optic_axis=(0., 0., 1.))
film_ld, _ = load_material("linbo3-kovalevich-2016-xcut").fdtd_ld_model(optic_axis=(0., 1., 0.))
# FDTD(..., materials=(film_ld,))
```

有意なスペクトル成分が400–1700 nmに収まり、DC成分が無視できるパルスを使います。両モデルとも `k=0` で、反射・透過と位相・複屈折の設計が対象です。

真空中の700 nm板に垂直入射させ、400–1700 nmで同じ分散の伝達行列解と比較しました。観測窓96 fs、時間刻み0.004 fsで、両格子を通じた反射率・透過率・透過位相差の最大絶対誤差は、バルク分散で0.366 pp・0.839 pp・0.263°、薄膜分散で0.388 pp・0.375 pp・0.182°でした（ppはパーセントポイント）。バルクでは72 fsと96 fsの透過率差が1644 nmで最大1.65 ppです。膜内の格子間隔は両ケースとも2 nmとし、外側領域の格子を比較しました。入力方法は[FDTD材料ガイド](FDTD_MATERIALS.md)を参照してください。

#### 二次非線形応答による第二高調波

材料メタデータの `nonlinear_optics` に、無添加コングルエント・バルクLNの
`|d33| = 25.2 pm/V`（基本波1064 nm、第二高調波532 nm）を収録しています。
Xカット薄膜でも比較用に同じバルク値を参照します。符号は結晶の極性に合わせて指定します。
[Shojiらの出典](https://doi.org/10.1364/JOSAB.14.002268)

座標指定の直列FDTDで、基本波と第二高調波の電場が同じ格子軸上の光軸に沿う
type-0過程を扱えます。下例の光軸は格子 `z` です。ポンプと信号は同じ格子・刻み・LD材料を
使う独立状態で、信号側の入射源をゼロにします。分極はSIで
`P_NL = 2 ε₀ d33 E²` です。`chi2_axis_current()` は隣接時刻の分極差を
同じYee成分の区間平均電流へ変換します。

```python
from dataclasses import replace
import numpy as np
from salmonpy.fdtd import CurrentSource, chi2_axis_current
from salmonpy.optical_materials import load_material

# pump は z 偏光で励起する、1064 nm 用の座標指定 FDTD 設定。
# 対象LNの材料IDは1で、結晶の光軸を格子 z に指定済み。
entry = load_material("linbo3-zelmon-1997")
d33 = entry.metadata["nonlinear_optics"]["type0_shg_d33"]["abs_d33_pm_per_v"]
d33_map = np.where(pump.material_ids[2] == 1, d33, 0.0)  # この例は正符号の単一ドメイン
signal = replace(pump, source=CurrentSource(pump.source.profile, np.zeros(pump.steps)))
with pump.new_state() as fundamental, signal.new_state() as generated:
    old = fundamental.electric_component(2)
    for _ in range(pump.steps):
        fundamental.step()
        new = fundamental.electric_component(2)
        generated.step(current=chi2_axis_current(
            old, new, d_pm_per_v=d33_map, dt=pump.dt, axis=2,
        ))
        old = new
    time_trace = generated.history[:, [0, 4]]  # 原子単位の時刻と観測点の Ez
```

信号波形の532 nm成分を解析します。この経路はポンプ非枯渇近似で、係数は1064 nmの
測定点付近の定数とします。線形テンソルの400–1700 nmは非線形係数の適用帯域とは別です。
Xカット薄膜用モデルは、真空中の700 nm膜への垂直入射で **1064 → 532 nmのtype-0 SHG** に採用しました。入射強度0.1／0.4 GW/cm²で、膜内2 nm格子の前方532 nm出力は81.85／1309.61 W/cm²です。多重反射を含む解析解との相対差は膜内2 nmで0.19%、膜内4 nmで0.72%でした。時間刻みは0.004 fs、84–112 fsと112–140 fsの観測窓の差は最大0.0038%です。ポンプ強度を4倍にしたときの出力比は両格子で16.00、`d33=0` の対照では生成場はゼロでした。検証数値と研究記録の識別子は、薄膜カタログの `nonlinear_optics.type0_shg_d33.fdtd_validation` にあります。

適用範囲は光軸偏光・非枯渇ポンプのtype-0 SHGです。薄膜の変換効率はバルク由来の `d33` を用いた数値予測です。実試料のSHG変換効率は未検証です。

#### 差周波発生

Xカット薄膜用モデルを **800 nmと1550 nmから1653.33 nmを生成するtype-0差周波発生（DFG）** に採用しました。検証は真空中の700 nm膜への垂直入射、両ポンプとも膜面内の光軸方向に偏光する非枯渇ポンプ条件です。上の例のポンプ源を同時に入射する2周波の波形に替え、光軸方向の合成電場を `chi2_axis_current()` に渡します。生成場から1653.33 nm成分を抽出します。

両ポンプが0.1 GW/cm²のとき、前方出力は膜内2 nm格子で32.188 W/cm²、4 nm格子で32.265 W/cm²でした。2 nm格子で片方のポンプを0.4 GW/cm²に上げると、どちらの波長でも出力は128.753 W/cm²に増えました。多重反射を含む解析解との相対差は2 nm格子で最大0.0621%、4 nm格子で0.2620%、基準強度での格子間差は0.2395%です。時間刻みは0.004 fs、84–132 fsと132–180 fsの観測窓の差は最大0.0158%でした。

`d33` はバルクの1064→532 nmのSHG測定値25.2 pm/Vを定数として代用しています。実薄膜のDFG変換効率は未検証です。検証条件と研究記録の識別子は `nonlinear_optics.type0_dfg_d33.fdtd_validation` にあります。

## CP候補を明示的に選ぶ

`material.model()` は現在の採用モデルを返します。各材料のLD・CP・テンソルの経路は上の一覧コマンドで確認できます。別のスカラーCP候補を試す場合は `cp_model(name)` で名前を指定します。
保存済み候補の読込みにSciPyは不要です。

```python
from salmonpy.optical_materials import load_material
material = load_material('au-johnson-1972')
print([fit['name'] for fit in material.cp_fits])
cp, report = material.cp_model('cp-epsilon-infinity-ge-1-im_rel')
```

モデルの読込みと検査だけで、FDTD・MPI・フィッティングを開始しません。
候補が複数ある場合、名前なしの`cp_model()`は曖昧なので拒否します。
単独フィット、背景誘電率1以上の候補、対応するFDTD経路とエネルギー診断の制限は
[CP物質応答の案内](FDTD_MATERIALS.md)を参照してください。
CPは座標指定FDTD状態に対応しますが、すべてのLD入口・テンソル・subpixel経路には対応していません。

旧TiO₂の単独CP候補には、全帯域RMSが小さくても透明域に過大な吸収が残るものがあります。
採用済み `cl4-urbach-20261209` のCL由来CP近似とは別です。モデル名・校正帯域と、
低エネルギー側のIm ε絶対誤差・高エネルギー側の残差図を確認してください。
TiO₂・Al₂O₃・Ta₂O₅・HfO₂は下記のCL由来CP近似、銀は採用済みCP8、Siは採用済みCP5を既定とし、SiO₂はLDを維持します。

## 透明域と吸収端を含む参照モデル

`salmonpy.band_edge.BandEdge` は Tauc–Lorentz (`tl`) と Cody–Lorentz (`cl`) の正の周波数での誘電率を評価します。TL はギャップ以下の吸収をゼロにし、CL は任意の Urbach 裾を値・一次微分が連続になる位置で接続します。実部は無限区間の Kramers–Kronig 積分で求めます。複数極の CL は共通の吸収端と裾を持つ拡張です。静的極限や FDTD 時間発展には対応していません。

```sh
python -m salmonpy.examples.band_edge_fit --write-input band-edge.json
python -m salmonpy.examples.band_edge_fit --input band-edge.json --run --output band-edge-results
```

実行には SciPy、図には Matplotlib が必要です。入力の `workers` で独立フィットの並列数を指定します。モデル構築時の `units='ev'` はエネルギーパラメータを換算しますが、`permittivity(omega)` の周波数は常に原子単位です。`fit_band_edge` は初期モデルを明示して呼び、重み・下限・終了理由を結果に残します。

TiO₂ 薄膜の 1.5–6 eV の比較では、CL の対数重み付き候補は全帯域相対 RMS 約0.91%、3 eV 以下の Im ε の最大絶対誤差約1.8×10⁻⁶でした。これは当該データの近似であり、すべての TiO₂ 結晶相の物性保証ではありません。全帯域 RMS だけで採用せず、透明域・吸収端・紫外側の残差を図で確認してください。FDTD に使う際の時間領域近似は別途必要です。

モデルの出典：[Jellison–Modine (1996)](https://doi.org/10.1063/1.118064)、[Ferlauto ら (2002)](https://doi.org/10.1063/1.1497462)。

`model.impulse_response(times, cutoff=256., panels=8192)` で因果的な分散応答の参照核 χ(t) を計算できます。時刻と周波数上限は原子単位です。P(t) = (1/4π)∫χ(t−s)E(s)ds と定義し、背景 ε∞ の瞬時応答は別に扱います。負の時刻ではゼロです。積分区間の分割数と上限は明示指定し、返される省略尾部の絶対誤差上限と、分割数を増やした差を別々に確認してください。尾部の上限には求積誤差は含まれません。これは連続モデルの参照計算であり、FDTDの材料更新器ではありません。高エネルギーへのモデル外挿は実測による検証とは区別してください。

### FDTD用の有理関数近似

`approximate_band_edge(reference, omega, rtol=..., max_terms=..., repair_pole=..., transparent_max_energy=...)` は、明示した周波数点のTL／CLをSciPyのAAA法で近似し、既存FDTDで使える `CriticalPoint` 候補と診断を返します。SciPy 1.15以上（任意の `fit` 依存）が必要です。増幅する極は反転・削除せず、その候補を不採用にします。実数の時間応答を持つ形への変換、吸収の補正量、スペクトルと誤差の評価はFortranで行います。

`repair_pole=None` は吸収を補いません。正の緩和率（原子単位）を指定すると、受動性検査で必要な非負のDebye吸収を追加し、その強さと補正前後の誤差を記録します。これは近似を変える操作なので、透明域の図を確認してください。安定な極、検査点での吸収、低・高周波極限を調べても、全周波数の数学的な受動性証明にはなりません。既存のFDTD用検査を通らない場合は、モデルとして `None` を返し、診断を残します。

```sh
python -m salmonpy.examples.band_edge_rational --write-input rational.json
python -m salmonpy.examples.band_edge_rational --input rational.json --run --output rational-results
```

サンプルは別の周波数点と時間応答でも比較し、小さい一様媒質FDTDを進め、途中保存からの直接再開と連続実行を照合します。時間応答の比較には参照積分の誤差も含まれます。候補の係数数・追加吸収・計算費用を見て選択し、実験データとの元のフィット誤差と、FDTD用近似で増えた誤差を区別してください。既定の材料モデルは変更しません。

TiO₂の今回の候補では、37項のモデルでCLに対する全帯域の相対RMS誤差約6.7×10⁻⁹、3 eV以下のIm εの最大絶対誤差約6.7×10⁻⁹となりました。最も吸収の小さい端では相対誤差が大きくなるため、絶対誤差だけで十分かは用途に応じて判断してください。

AAA法：[Nakatsukasaら (2018)](https://doi.org/10.1137/16M1106122)。周波数・時間の両方での近似検証に関する文献：[Prokopevaら (2022)](https://doi.org/10.1016/j.cpc.2022.108413)。

## TiO₂の採用モデル

`tio2-siefke-2016` はUrbach裾付きCody–Lorentz（4振動子）を採用しています。`load_material('tio2-siefke-2016').band_edge_model()` は周波数領域の参照モデルとフィット記録、`.model()` はFDTDで使える因果的近似と記録を返します。SciPyを使った再フィットや変換は読み込み時に行いません。

収録した薄膜データの約1.51–5.97 eVに対して相対RMS誤差0.0339%。1.5–2 eVのIm ε最大絶対誤差は参照モデル4.99e-10、FDTD近似6.29e-10です。近似は56項で、小さな受動性補正を含みます。結晶相の違いや異方性、測定されていない帯域の精度まで保証しません。CP材料を受け付ける座標格子のFDTD状態で使い、テンソル・subpixel等へ対応を広げたものではありません。旧LD係数は極数を明示した場合に取得できます。

## その他の採用済み酸化物

Al₂O₃ (`al2o3-zhukovsky-2015`) とTa₂O₅ (`ta2o5-rodriguez-2016`) はUrbach裾付きCLを使います。参照の振動子数は6・4、FDTD近似の項数は42・71です。複素相対RMSは順に0.0000461%・1.16%。SiO₂はLDを維持します。いずれも収録された薄膜・校正帯域に対するモデルで、普遍的なバルク材料定数とは扱いません。

### HfO₂：1.5–10 eV

`load_material('hfo2-franta-2015').band_edge_model()`は、Urbach裾付きCL2＋CL6を ε = ε₁＋ε₂−1 で合成した参照を返します。弱い吸収帯と主吸収帯を別の有効吸収端で表しますが、係数から微視的な遷移や電子バンドギャップを断定しません。各成分の設定は`reference.config.components`にあり、`reference.permittivity(omega)`は原子単位で合成後の誘電率を返します。

`.model()`は採用済み79項CP近似`cl2-cl6-urbach-10ev-20261209`を返します。1.5041–9.9949 eVの全659点でフィットし、相対RMSは0.0740%、元データ点での最大 |δε|/max(1,|ε|) は0.326%。4–5.2 eVのIm最大絶対誤差は0.00259です。変換だけによる追加の相対RMSは0.00000264%。1.5–2 eVでのIm ε最大値は参照9.22e-9、CP近似2.21e-8で、厳密なゼロ吸収ではありません。参照8振動子とFDTD用79項では必要な記憶量が異なります。

読み込みは保存係数とチェックサムの確認だけで、フィット・取得・SciPyは不要です。CPに対応する座標格子FDTD状態で使います。スペクトルの変換誤差と受動性の検査は時間刻み・格子の収束確認を代替しません。利用する形状で別途確認し、他帯域・別試料への外挿は避けてください。

## 銀の採用モデル

`ag-johnson-1972` の `.model()` は採用済み8項CP（Drude1項＋共鳴7項、`cp8-refit-20261209`）を返します。相対RMSは2.325%、測定点での最大 |δε|/max(1,|ε|) は26.7%です。点間の強い振動を抑えますが、全ての測定点で旧LDを上回るわけではありません。利用帯域の残差を確認してください。ε∞≥1で背景によるCFL刻み縮小はありませんが、格子と材料の時間刻み依存は別に確認します。CPを受け付ける座標格子FDTD状態で利用できます。

## 材料に合わせてフィット方式を選ぶ

物質名だけで方式を決めず、利用者が材料区分・利用帯域・吸収端が帯域内にあるかを指定します。金属はDrude＋CPを第一候補、Drude＋LDを比較。吸収端を含むギャップ系はCL＋UrbachとTLを比較し、ゼロ吸収を仮定する場合はTLから始めます。透明域だけを使う場合は少数Lorentz項を提案します。結晶の吸収端、励起子・欠陥ピーク等がこの模型で十分とは限らず、CP等を明示的に比較して構いません。自由キャリアと吸収端を同時に扱う自動フィットは、この入口では未対応です。

```python
from salmonpy.optical_fit import plan_optical_fit
plan = plan_optical_fit(material_kind="gapped", band_ev=[1.5, 6.0],
                        edge_in_band=True, tail="urbach")
print(plan["suggested_families"])  # ['cl', 'tl']：提案であり採用ではない
```

計画だけでは計算ライブラリを読み込みません。`fit_optical_candidates(omega, epsilon, plan=plan, cases=cases, windows_ev=...)` は、条件・初期値を明示した既存の4方式を実行し、測定点の誤差、指定領域の誤差、PCHIP参照に対する点間誤差、項数・背景・時間・警告を返します。omegaは原子単位、計画・領域のエネルギーはeV。CPのfit引数unitsは'au'、LDは'atomic_gaussian'。TL/CLのinitialのunitsは明示換算に使えます。補間を独立した測定として数えません。候補の失敗は記録して他を続け、提案外の方式も注意付きで比較します。

外部JSONで条件を編集し、まず計画と実際の実行候補を確認します。計画表示には物質・全casesの条件・Drude指定・初期値・試行数・領域が含まれ、提案との違いは注意として表示されます。planを変えてもcasesは自動で書き換わりません。初期テンプレートは銀の金属用です。他の材料はplan・casesの両方を編集し、TL/CLの初期値は[吸収端モデルのサンプル](examples/band_edge_fit.py)の既存サンプルを参照してください。

```sh
python -m salmonpy.examples.optical_fit_selection --write-input fit-selection.json
python -m salmonpy.examples.optical_fit_selection --input fit-selection.json
# 図・条件・費用の比較計画を確認し、人間が承認した後だけ実行する
python -m salmonpy.examples.optical_fit_selection --input fit-selection.json --run --output NEW_RESULTS
```

比較JSON・係数・配列・Re/Im図・低エネルギー拡大・点間残差を保存して終了します。CLIは収録済みデータ用、APIは自分の測定配列も渡せます。TL/CLにfdtd_approximationを明示した場合のみ、既存の因果近似を作り、独立点の追加誤差と図を保存します。設定にはsample_range_au、samplesとapproximate_band_edgeの引数を指定します。FDTD計算は開始しません。フィット終了や低RMSは人間の採用を意味せず、カタログの既定値も変えません。透明域は絶対誤差、最大誤差・高周波形状・求積感度・受動性・項数・時間刻みも見て採用します。CP/TL/CLの時間刻みはここで自動決定しません。

### 比較誤差の欄と透明域の指定

領域ごとの誤差は `windows[name].max_abs_imag_error`（その領域のIm εの最大絶対誤差）で読みます。`samples` は評価点数です。点がない領域は `status="no_samples"`・`samples=0`・誤差は `null`。点があり本当に誤差ゼロの場合の `status="available"`・誤差0と区別します。

全帯域の透明域を別に報告する場合は、APIの `transparent_max_ev`、またはJSONの `parameters.transparent_max_ev` に上限をeVで明示します。`null`／省略では透明域を推定せず、`transparent_region` と `above_transparent_region` は出しません。指定した場合も両側の件数と点なし状態を記録します。領域名をtransparentにすることや帯域上端は、透明域上限の指定を兼ねません。

TL/CLの因果近似に渡す `fdtd_approximation.transparent_max_energy` は、その近似診断用の明示した上限（原子単位）です。全帯域のeV入力と区別します。

金属用の初期JSONのtailはnull、LD比較候補はnative最適化です。CP候補には任意のfit依存（SciPy）が必要です。吸収端・透明域という指定が矛盾している場合は計画に注意を出し、利用者が修正または別方式を明示して比較できます。

## Siの採用モデル

`load_material("si-aspnes-1983").model()`は、Drude項を含まない5項CPの`cp5-refit-20261209`を返します。1.6000–5.9012 eVで複素誘電率の相対RMSは1.2555%、元データ点での最大 |δε|/max(1,|ε|) は3.9156%です。E1・E2を再現し、その間にあったLD6の波打ちを抑えます。ギャップ以下の吸収を厳密に0とするモデルではありません。CPに対応する座標格子FDTD状態で利用します。保存済みLD6は`.model(poles=6)`で明示的に選べます。既定の読み込み時に再フィットは行いません。

### 採用したPECVD SiN

`load_material('sin-beliaev-2022').model()` は17項CPを返します。`band_edge_model()` はTauc–Lorentz参照を返します。対象は100 nmのPECVD試料で、校正帯域は0.2114–1.68816 µmです。厚さ1 µmの膜の垂直入射試験では1.31 µmと1.55 µmで位相差が0.014°以内でした。250 nmで2.60°の位相差が残り、通信帯の微小吸収はこの試験の分解能以下でした。

### 近赤外の位相・複屈折設計用に採用したhBN

hbn-grudinin-2023 の model() は、面内・面外それぞれ1極の無減衰LDテンソルを返します。軸順は面内x、面内y、結晶c軸です。校正帯域は0.250–1.700 µmで、refractive_index は同じ軸順の読み取り専用屈折率表です。厚さ1 µmの膜では、0.80、1.31、1.55 µmにおける実験屈折率からの位相差誤差はそれぞれ+1.210°、−0.929°、−1.427°でした。公開表は屈折率のみで、無減衰はモデル上の仮定です。

#### 可視域の位相・複屈折設計用hBN

材料IDは hbn-grudinin-2023-visible です。校正帯域400–700 nmの面内・面外各1極の無減衰LDテンソルを返します。実験屈折率表は近赤外用モデルと共通です。厚さ1 µmの膜で、450・532・633 nmの偏光間位相差は実験屈折率から求めた解析解に対してそれぞれ+0.64°、+0.65°、−0.16°でした。吸収は未検証です。
