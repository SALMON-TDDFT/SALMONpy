# 熱振動を含む構造（試験的）

SALMONの力は診断値として扱い、構造最適化やフォノン生成の信頼できる入力として採用しません。構造緩和・力の定数にはQEなど別の計算手段を使い、得た構造をSALMONpyのGS／光応答へ渡します。NLCCなどの実装検証記録があっても、力の物理精度を保証するものではありません。

## 確認済みの範囲

| 接続 | 確認した条件 | この確認に含まないもの |
|---|---|---|
| QE → 力の定数の読込み | Siの2³・4³ qメッシュ。全q点の変換差は4×10⁻⁶ THz未満。音響和則による約0.229 THzの変化は別に記録 | 極性物質でのNACの実証、物理的なq点・カットオフ収束 |
| 変位構造の利用 | 実Siで0 K／300 Kの構造生成・外部構造読込みと、構造だけを使うバッチ準備を確認 | 一つの構造での熱平均の再現、SDMの位相・符号規約の完全な参照同等性 |
| GS → 3方向応答 → 保存・解析 | 16原子Siの完全結晶と300 K調和標本。各GSはSCF収束し、xyz各128更新（dt=0.02 au）、背景電流は保持 | 周波数分解能・格子・k点・標本数が収束した光学スペクトル |

これらは確認済みの接続を再利用するための記録です。同じ検証を初回手順として繰り返しません。利用者の物質・観測量に必要な収束確認は、別途計画します。

## 手元のデータで入口を選ぶ

| 手元にあるもの | 使う入口 | フォノンデータの読込み |
|---|---|---|
| 力の定数から構造を生成したい | `PhononModel` → `harmonic_sample` | 必要 |
| 作成済みの構造ファイルを電子計算に使いたい | `structure_batch` → DFTの構造バッチ | 不要。ASEで構造を読む |
| 構造を参照フォノンの変位分散と照合したい | `import_displaced_structure`、または`thermal_response`の`method="external"` | 参照モデルが必要 |

**作成済みスナップショットの電子計算だけなら、QEを再実行したり、力の定数を読み直したりしません。** 温度や生成条件の記録は、構造ファイルと一緒に保持します。この経路で振動数や熱分布を再検証したことにはしません。

### 構造ファイルだけからバッチを準備する

```sh
python -m salmonpy.examples.structure_batch --write-input snapshots.json
# 各itemsの構造・物質ID・電子計算条件・PPファイルを編集する。
python -m salmonpy.examples.structure_batch snapshots.json NEW_SNAPSHOT_INPUTS
python -m salmonpy.examples.structure_batch_mpi --write-input run.json
# DFT用runner_factoryと計算ライブラリ、MPI群の大きさを指定する。
python -m salmonpy.examples.structure_batch_mpi run.json --check
```

設定の形は[構造バッチのDFT条件](PREPARATION.md#dftのセッションをグループごとに保持する)を使います。各スナップショットには別の項目IDを付け、同じ物質の`material_id`は引き継ぎます。擬ポテンシャルは各項目の`files`へ指定します。温度・生成元・元入力SHAなどの記録も、`snapshot-source.json`などの追加ファイルとして収録できます。`conditions`はDFT用の指定項目に合わせます。

この経路は、生成元フォノンと電子計算のXC・擬ポテンシャルの一致までは自動検査しません。生成条件が分かる場合は比較して違いの扱いを確認し、不明な条件を一致とみなしません。参照モデルを使った照合が必要なら、フォノンモデルを保持する入口を選びます。

ここまでが構造・条件の準備と監査です。phonopy・MPI・計算ライブラリは起動せず、GS計算やジョブ投入もしません。計算用の`--run`は、施設のランチャーから別途明示して呼びます。

GSを再利用する際は保存形式を区別します。上のDFTグループ入口は、`save_restart=true`ならSCF状態のチェックポイントを保存します。これは`ground-state.json`を持つ別プロセス型GSの束ではありません。[GS状態の再開](NATIVE_GS.md)から`session.run(..., restart=...)`で保持GSを復元し、対応する結晶では`gs.tddft_model(...)`へ接続します。SCFの収束確認後に進め、形式の異なる保存先をそのまま別のGSローダーへ渡しません。

## 基本の使い方：フォノンから作った構造を使う

1. QEなどで平衡構造とフォノンの力の定数を用意します。SALMONの力は使いません。
2. 温度と標本の作り方を指定し、原子変位のスナップショットを作ります。基本の入口は調和振動の `harmonic_sample`、外部で作った構造には `import_displaced_structure` です。
3. 各スナップショットを別の固定構造としてGSを用意し、そのGSからTDDFT応答を計算します。完全結晶を対照にする場合も、同じ電子計算条件で別にGSを用意します。
4. 構造ごとの結果と条件を保持して比較します。一つのスナップショットの応答を熱平均とはみなさず、標本数・温度・スーパーセルへの依存を目的に応じて確認します。

これは原子の時系列をTDDFT中に追うMDではありません。各電子計算中の原子位置は固定します。試験的なSDMの最適化やZG.xとの同等性検証は、調和標本や外部構造を使うための前提ではありません。

生成・読込み済みの `displacement` は、共通の準備入口へ渡せます。

```python
from salmonpy.disordered_response import prepare_disordered_response

# 以下の条件は、物質と利用環境に合わせて事前に選んだものを渡す。
prepared = prepare_disordered_response(
    model, {"snapshot-001": displacement}, "new-optical-inputs",
    material_id=material_id, pseudopotentials=selected_potentials,
    dft_settings=reviewed_dft_settings, scf=selected_scf,
    dt_au=selected_dt, response_steps=selected_steps,
    impulse_A_over_c=selected_impulse,
)
```

この呼出しは入力準備だけです。QE・GS・TDDFT・ジョブ投入は開始しません。計算の起動は、入力監査後に実行用環境で別途行います。

## 現在使える入口

phonopyの非極性の力の定数から、調和振動の確率分布に従う構造を作れます。
ASEの原子配置・セル・質量を保持し、座標をセル内へ折り返しません。
これは構造生成だけで、QE・基底状態・TDDFT計算を開始しません。

```python
from salmonpy.thermal_disorder import PhononModel, harmonic_sample

# phononsは、収束と音響和則を確認済みのphonopyオブジェクト
model = PhononModel.from_phonopy(phonons, provenance={"source": "my force constants"})
displacement = harmonic_sample(model, temperature_k=300, quantum=True, seed=1234)
atoms = displacement.atoms
report = displacement.report
```

追加依存はASEとphonopyです。対応する計算ライブラリを含むwheelが必要です。
`quantum=True`は零点振動を含み、`False`は古典分布です。温度はK、座標はÅ、
質量はamu、力の定数はeV/Å²です。熱振幅と変位テンソルはFortranで計算します。
スーパーセルの全実数モードを対角化するため、配列のメモリは原子数の二乗で増えます。

`thermal_covariance_angstrom2`は各原子の解析的な熱平均テンソル、
`actual_second_moment_angstrom2`は生成した一構造の変位の積です。単一の確率的な
標本の値が熱平均と完全一致するわけではありません。複数標本の平均と誤差を比較します。
seed・NumPy版・力の定数のSHA256を記録します。乱数列や固有ベクトルの基底はNumPy版・計算ライブラリの変更で変わり得ます。
原子配置はコピーとして返されます。同種原子の並べ替えはファイルだけから識別できないため、
外部で生成する場合も参照構造と同じ原子順序を維持してください。

## モードの確認

音響和則を黙って補正しません。ほぼ零の3モードが一様並進の部分空間であることを確認し、
それだけを除外します。他の零モードや虚振動数は、構造や力の定数を確認してから扱います。
`from_phonopy`の直接入力はNACなしを対象とします。QEのNACを使う場合は、下記の
`from_qe`で全q点の振動数と単位・構造を照合します。実物質の極性物質による検証は別途必要です。

## 外部で作った構造

`import_displaced_structure(path, reference=model, source=...)`で読み込めます。
`source`には`program`、`version`、`inputs_sha256`を指定します。
セル・元素の並び・周期境界を照合し、実際の変位テンソルを記録します。
ZG.xを実行したり、非調和SDMをSALMONpyで計算したりする入口ではありません。

## QE入力の準備

`python -m salmonpy.qe_phonons --input conditions.json --output new-qe-inputs`
で、緩和・SCF・ph.x・Γ点の追加計算・q2r.xの入力を保存して終了します。
QEの起動・ジョブ投入・ダウンロードはしません。計算ノードへ移す前に
`verify_qe_phonon_plan("new-qe-inputs")`で保存したファイルを検査できます。
戻り値の`manifest_sha256`を別途保持して指定すると、一覧自身の変更も検出します。
これは入力ファイルの同一性確認であり、収束の認定ではありません。

外部JSONには次を指定します。構造・UPFへの相対パスはJSONファイルの場所が基準です。
数値は利用者がQE側で決めた条件を入れます。SHA256には取得時に確認した値を使います。

```json
{
  "structure_file": "relaxed-or-initial.cif",
  "pseudopotentials": {"Si": {"path": "Si.upf", "sha256": "取得記録の64桁SHA256に置き換える"}},
  "xc": "pbe",
  "ecutwfc": 40.0,
  "ecutrho": 160.0,
  "kpts": [4, 4, 4],
  "koffset": [1, 1, 1],
  "qgrid": [4, 4, 4],
  "supercell_matrix": [[4, 0, 0], [0, 4, 0], [0, 0, 4]],
  "tr2_ph": 1e-12,
  "conv_thr": 1e-10,
  "electron_maxstep": 100,
  "mixing_beta": 0.3,
  "occupations": "fixed",
  "relax": true,
  "relax_settings": {"forc_conv_thr": 1e-4, "etot_conv_thr": 1e-6, "nstep": 50}
}
```

この数値は書式例であり、Siの収束済み条件ではありません。
カットオフ・SCF閾値はRy、力の閾値はRy/bohrです。`tr2_ph`はQEの定義を使います。
温度・分散幅を指定する占有数なら`occupations="smearing"`と`smearing`・`degauss`（Ry）を
明示します。固定占有数と混在させません。QEのk点収束はQE側で確認してください。
初版は中性・非磁性・SOCなし・固定セルでの原子緩和を対象とし、PBE、PZ/LDA、PBEsolの
UPFメタデータを識別します。構造に付いた初期電荷・磁化や同じ元素の異なる同位体質量を
黙って捨てません。それらがある構造には、対応するQE入力の準備が別途必要です。

`relax=true`の`scf.in`は初期構造のひな形です。実行時には、緩和出力を読んで
SCF入力を作り直す必要があります。`step_order`にこの工程を記録しています。
CLIは準備だけで終了します。後述の明示実行がq2rまで完了しても、全q点の振動数検証が未完了のため、計画は`execution_ready=false`のままです。

極性物質では、元のΓ点の動力学行列を保存した後、`ph_gamma_no_born.in`で
`epsil=false`のΓ点を別に計算し、q2r用のΓ点ファイルを置き換える手順を予定します。
元のBorn有効電荷・誘電率はphonopy用に別に残します。明示実行では元のΓ点ファイルを保存してから置き換えます。NAC読込・全ての整合q点の
振動数照合は、計算終了後に下記の読込関数を明示的に呼びます。`dielectric="none"`もQE自身の`ldisp`による
誘電率計算を抑止する指定ではなく、後段でNACを使わないという計画上の選択です。

## QEを明示的に実行する

入力準備とは別に、利用者が計算資源と保存先を決めてからPythonで呼びます。
`plan`には準備関数の戻り値、または準備フォルダを渡します。

```python
from salmonpy.qe_phonons import run_qe_phonons

result = run_qe_phonons(
    plan, pw=pw_path, ph=ph_path, q2r=q2r_path,
    executable_sha256=validated_executable_hashes,
    launcher=["mpiexec", "-n", "4"], threads=1, timeout=3600,
    directory="new-qe-run",
)
relaxed_atoms = result.atoms
report = result.report
```

`validated_executable_hashes`は`pw`、`ph`、`q2r`をキーとしたSHA256の辞書です。
使用する実行ファイルの監査済み記録から指定します。この入口のハッシュ照合は、
監査自体を行ったことや禁止ソルバーを使わないことの証明ではありません。
シリアル計算なら`launcher=[]`にします。サイトのランチャー引数は利用者が設定します。
MPIランク内から別の外部計算を入れ子に起動する入口ではありません。

緩和→座標の読み戻しとSCF入力再生成→SCF→ph.x→BornデータなしのΓ点→元データ保存と差し替え→q2r
の順です。元の準備フォルダは変更しません。各段の版・コマンド・終了状態・時間・ハッシュを
`run.json`へ、標準出力と標準エラーを段階ごとの`.out`へ残します。
未収束、異常終了、タイムアウト、Γ点の取り違えでは後続を実行しません。
例外の`directory`から途中結果を確認できます。

q2rが完了した状態は`q2r-completed-not-frequency-validated`です。
この段階ではまだ全q点を照合していません。次の読込関数で、力の定数・音響和則・NAC・
振動数の整合を確認してから熱変位を作ります。
現在の試験は模擬QE出力による処理の確認で、実物質のQE比較ではありません。

## 力の定数を読み、全q点で照合する

```python
from salmonpy.qe_phonons import read_qe_phonons

checked = read_qe_phonons(result, frequency_tolerance_thz=0.01)
report = checked.report
phonons = checked.phonopy   # 独立したコピー
model = checked.to_model()
```

`0.01 THz`は書式例で、普遍的な許容値ではありません。絶対誤差の許容値を利用者が指定します。
`PhononModel.from_qe(result, frequency_tolerance_thz=...)`でも同じ照合からモデルを作れます。
読込だけではQE・GS・TDDFTを起動しません。元の出力も変更しません。

PH_Q2Rの力の定数をRy/bohr²からeV/Å²へ変換し、緩和構造の元素・順序・セル・座標と
qグリッドを照合します。既定ではASEで`ph.out`を読み、qのstarと時間反転の相方を
含めてスーパーセルの全てのq点を確認します。qはQEの2π/alatから逆格子の分率座標へ
変換します。時刻に依存しない非磁性の実力定数を対象とした時間反転の補完です。
点の欠落・不整合・許容幅を超える振動数の差があれば拒否します。振動数比較で拒否した場合は、
例外の`comparison`からq点ごとの振動数・参照値・誤差を取り出せます。

音響和則は既定でphonopyにより適用し、適用前・適用後の最大差とq点別の差を別々に返します。
NAC付きq2rファイルをそのまま二重補正することはしません。`dielectric="auto"`では元の
PH出力からBorn電荷・誘電率を読み、Born電荷の和則も適用します。補正前後の和を記録します。
`auto`で必要なテンソルがない場合は、黙ってNACを省略せず確認を求めます。
占有数のsmearingだけから金属と決めつけません。金属などNACを使わない計算は準備時に`none`を選びます。
`dielectric="none"`で準備した場合はNACを付けません。読込時の`nac="none"`でも、
QEを計算し直さず明示的に省略できます。この選択はレポートへ記録します。
テンソルを明示してNACを付け直す場合も、元の計算出力は変更しません。

Γ点はTO条件です。方向を選んだLOシフトをQEの裸のΓ振動数へ比較しません。
NACは3次元周期系の扱いで、極性2次元系・実物質の妥当性は別途確認します。
NACを含む整合q点の動力学行列から実数の力定数を再構成して熱変位モデルへ渡し、
NACを黙って落とさない経路にしています。虚振動数の数値許容は1e-4 THzで、
並進零モードの確認はモデル生成時にも行います。

別の読込器を使う場合は`reference`に分率座標`qpoints`、`frequencies_thz`、
`basis="bare-TO"`を指定できます。`nac`には`born`と`dielectric`を指定します。
この参照は利用者から渡された表として記録し、QE出力から自動取得した表と区別します。
比較の一致はソフトウェア上の整合であり、qグリッド・カットオフの物理的収束の認定ではありません。

## フォノンからGS・光応答へ接続する

この入口の流れは、QEで緩和した構造→DFPT→q2r→phonopy→変位構造→GS→3方向の
インパルス応答です。QEとSALMONには同じNC-UPFの実ファイルとXCを使います。
SALMONの実空間の力からフォノンを作る経路は使いません。

完全結晶・変位構造のGS入力と3方向応答の要求を準備する入口は、以下で提供します。
別の明示的な実行入口でGSと3方向応答を順に実行できます。準備時には起動しません。
以下のSDM試験機能は、ZG.xとの同等性を検証した代替実装ではありません。
この構造生成の合成試験を、実物質のSi／ZG.x比較や光学応答の検証と混同しません。
静的な熱振動構造は、調和・断熱近似の範囲での平均を対象とします。
格子へのエネルギー散逸、非調和性、熱膨張は自動的には含みません。

手法の参考：[Zacharias and Giustino, PRResearch 2, 013357 (2020)](https://doi.org/10.1103/PhysRevResearch.2.013357)。
QEのNACの注意：[phonopyのQEインターフェース](https://phonopy.github.io/phonopy/qe.html)。

## SDM：局所最適化による試験機能

```python
from salmonpy.thermal_disorder import special_displacement
sdm = special_displacement(model, temperature_k=300, seed=1234,
                           restarts=4, max_sweeps=20)
print(sdm.report["omitted_self_inverse_trace_fraction"])
print(sdm.report["sample_to_b_tensor_relative_error"])
```

最初のSDM検証は4×4×4以上のスーパーセルで行います。Zacharias–Giustinoの式(2)は、
qと−qが異なる組の片側（B集合）を用い、q=−q+Gの点（A集合）を省きます。
2×2×2の基本セルメッシュにはB集合がないため、ゼロ変位を成功として返さず、
`harmonic_sample`を使うよう案内します。16原子Siの通し試験は調和標本を用います。
細長いセルなどでは、B集合が存在するだけでは精度の確認にはなりません。

結果にはB集合だけの解析的変位テンソル、生成構造のテンソル、全モードの調和テンソル、
省いたA集合のトレースの割合を記録します。採用前に比較してください。
省略分を隠す再規格化は行いません。古典的な0 Kでは変位はゼロ、量子的な0 Kでは
零点振動を含みます。

Fortranでphonopyの原子位置を含む位相を周期的な固有ベクトルの規約へ変換し、
q点を辞書順にたどり、位相と縮退部分空間だけをProcrustes SVDで揃えます。
異なる振動数のモードをこの回転で混ぜません。分枝は振動数順で、交差の追跡は行いません。
縮退とみなす振動数許容値も結果へ記録します。符号は複数の初期値から局所探索し、
式(54)の分母に下限を置いています。大域的最適解の保証や、ZG.xの巡回符号表を
使う初期化の再現ではありません。目的関数の初期値・最終値、下限を適用した成分数、
乱数種、基底の診断を確認してください。再現にはモデル・依存ライブラリ・計算ライブラリの
一致が必要です。モデルは入力の独立したコピーを持つため、呼び出し元で力定数を変更しても
既存モデルは変わりません。スーパーセル内だけで同位体質量を変える場合は調和標本を使います。

位相・縮退基底の不変性、目的関数の独立評価、小セルの拒否は合成試験で確認しています。実Siの4³力定数では0/300 Kの分散診断とZG.x生成構造の読込みまで確認しました。SDMの完全な位相・符号・目的関数の参照同等性は未確認で、収束した光学応答の検証とは区別します。

異なるプログラムの変位分散を比べる際は、音響和則の処理も区別します。記録したSiでは、ZG.xの`simple`と`crystal`で熱平均分散が異なり、`crystal`がphonopy側と出力の丸め精度内で一致しました。これは個々のスナップショットやSDMの位相・符号の同等性を確認した意味ではありません。熱平均の前処理差を、符号探索の誤差として扱わないでください。

対になったq点からの変位合成は、[Zacharias・Giustinoの式(2)](https://arxiv.org/pdf/1912.10929)の実部を使う形です。熱平均分散が一致しても固有ベクトルの位相や一つの変位構造の座標は決まりません。他のプログラムとの構造一致を比べる前に、これらの規約を確認します。

外部ZG.xの検証では、入力値だけでなく実際に符号探索が動いたかをログで確認します。QE7.6では`T_array`を指定すると符号探索が無効になるため、熱平均・構造読込みの確認と最適化の確認を分けます。単一温度での探索成功だけで、異なる位相規約や目的関数を持つ実装同士の同等性は判断できません。


変位構造を採用する際は、探索の判定値だけでなく、原子ごとの変位二乗平均と`xy`・`xz`・`yz`を含むテンソルを熱平均と比較します。探索の閾値は各成分や光学スペクトルの誤差上限ではありません。必要な構造数・スーパーセルサイズは、求める物性の収束から判断します。

熱平均がゼロに近い成分を目的関数が強く重視する場合があります。調整用の`denominator_floor`（既定`1e-8`）は明示して比較し、下限値を変えた目的関数の数値同士は優劣判定に使いません。`1`では全成分を同じ尺度で評価します。記録したSi例では変位テンソルの残差が改善しましたが、全物質の推奨値とはしていません。残したq点での残差と、省いたq点の分散寄与も分けて確認します。

スーパーセルを大きくしたときの変位統計と、元の力定数を作ったDFPTのq点収束は別の確認です。同じ力定数を補間して構造を大きくしても、元のフォノン計算に含まれない情報は増えません。電子状態計算を始める前に、構造生成だけで省略モードの寄与と変位テンソルのセル依存を確認できます。

## 完全結晶・変位構造の光学入力を準備する

```sh
python -m salmonpy.examples.thermal_response --write-input thermal.json
# パス、ハッシュ、標本と数値条件を編集する
python -m salmonpy.examples.thermal_response thermal.json NEW_INPUT_DIRECTORY
```

この例は完了済みQE結果の全整合q点の振動数を検査し、構造を生成して
`prepare_disordered_response`へ渡します。QE・SCF・TDDFTは起動せず、ジョブも投入しません。
相対パスはJSONの場所を基準にします。テンプレートは16原子の調和標本の使い方を示すもので、
物性計算の収束済み条件ではありません。SDMは十分な大きさのQEスーパーセルで
`method="sdm"`を選び、分散の診断を確認します。状態数・格子・k点数はセルに合わせ、
インパルス強度・時間長・dtは観測量に対して収束を確認してください。

JSONの`sampling`では、各構造名の`method`を`"sdm"`にし、`parameters`へ探索条件を渡せます。例えば次の部分を置き換えます。数値は呼び方の例で、物理精度の採用値ではありません。

```json
"sampling": {
  "sdm-300K": {
    "method": "sdm",
    "parameters": {
      "temperature_k": 300,
      "quantum": true,
      "seed": 1234,
      "restarts": 4,
      "max_sweeps": 20,
      "denominator_floor": 1e-8,
      "degeneracy_tolerance_thz": 1e-10
    }
  }
}
```

構造名を分ければ同じJSONに複数の探索条件を並べられます。必須引数の欠落・項目名の誤記・別方式の引数は、フォノンモデルの読込み前に入力エラーとして返します。数値の妥当性は各計算APIで確認します。
準備した各構造の`conditions.json`に`displacement_report`を保存します。`verify_disordered_response`が返す`record.items`の`conditions`から場所をたどり、`sample_to_b_tensor_relative_error`、`omitted_self_inverse_trace_fraction`、変位テンソルを確認します。診断を見てもGSが自動で始まることはなく、実行は別の明示操作です。

Pythonではモデル、名前付き`Displacement`の辞書、物質ID、擬ポテンシャル、
`dft_settings`、SCF条件、`dt_au`・`response_steps`・正の`impulse_A_over_c`を渡します。
モデルの来歴にはフォノン側の`xc`と`pseudopotentials[元素].sha256`が必要です。
QE検査済みのモデルには保存されています。外部phonopyから作る場合は明示的に記録します。
この申告を物理的な来歴の認証とは扱いません。NC-UPFの実データ、スカラー相対論、XC、
変位構造のセル・元素順・質量の対応を検査します。最初の対応はPZ／Libxc-PZとLibxc-PBEです。
PBEsolやハイブリッドへの食い違いを黙って別の汎関数に置き換えません。

バッチの各構造にはGS入力と擬ポテンシャルを一組保存し、x・y・zの応答要求を添えます。
各方向はその構造の同じGSから独立に始め、最初のA/cはゼロ、以降の終端A/cを指定方向に
一定値とします。電場の積分はこのA/cの飛びの負号です。有限幅パルスや分子の長さゲージではなく、
結晶の速度ゲージの指定です。GSを3方向で再利用し、xで励起された状態をy・zへ引き継ぎません。

`verify_disordered_response(directory, manifest_sha256=...)`は計算を起動せず、ファイルの
一致と応答要求の規約を検査します。転送前に返されたハッシュを別途保持してください。
既存の構造バッチ形式なので、利用者が明示的な実行関数を用意すれば`run_structure_batch`に
渡せます。この準備例自体には実行関数は含みません。実行側でGSを計算・確認してから
3方向へ進めます。費用は未計測で、収束を認定しません。GS未収束なら診断を残して確認してから
応答計算へ進みます。厳密な再現では準備したGS入力を用います。extxyzは書出し精度を持つ
確認用コピーで、そこからGS入力をバイト一致で再生成するためのものではありません。

### 外部スナップショットをJSONから渡す

`sampling` 内の一つの項目を次の形にします。調和標本と同じJSON内に複数並べることもできます。

```json
"snapshot-001": {
  "method": "external",
  "parameters": {
    "path": "snapshots/T300.extxyz",
    "sha256": "REPLACE_WITH_SNAPSHOT_SHA256",
    "source": {
      "program": "EXTERNAL_PHONON_PROGRAM",
      "version": "REPLACE_WITH_VERSION",
      "inputs_sha256": "REPLACE_WITH_GENERATING_INPUT_SHA256",
      "temperature_k": 300
    }
  }
}
```

`path` はASEで読める構造ファイルです。相対パスはJSONの場所を基準とし、`sha256` には実ファイルのSHA256を指定します。`source` は生成元の記録で、`inputs_sha256` は生成に使った入力のSHA256です。構造ファイルのハッシュとは区別します。温度など追加の記録値は、生成元の条件をそのまま記載します。

ファイルの不在・ハッシュ不一致・未知の方法・必須項目の欠損は出力一式の作成前に拒否します。読込み時は既存の `import_displaced_structure` がセル・元素順・周期境界を照合し、変位の積をFortranで計算します。生成元の記録を保持することは、熱分布や温度の正しさを認定することではありません。


## GSと3方向応答を明示的に実行する

準備と実行は別です。選んだ計算環境でのみ、次へ進みます。

```sh
python -m salmonpy.examples.thermal_response_run --write-input run.json
# 準備入力、保存したハッシュ、監査済み実行ファイルとそのハッシュ、
# スレッド数と制限時間を編集する。この書出し自体は計算しない。
python -m salmonpy.examples.thermal_response_run run.json NEW_RESULT_DIRECTORY
```

Pythonの入口は`run_disordered_response(inputs, outputs, executable=...,
threads=..., scf_timeout=..., response_timeout=..., existing_gs=...,
item_ids=..., manifest_sha256=...)`です。構築・監査済みの`SalmonExecutable`を渡します。
この関数はビルド・取得・実行ファイルの自動選択をしません。ハッシュは変更されていないことの
検査であり、新しい実行ファイルのビルド監査の代わりにはなりません。
この入口は逐次実行です。指定スレッド数のスカラーDFTを一つずつ、その後に応答ワーカーを
一つずつ動かします。MPI群を起動する入口ではありません。MPIランク内や、準備専用の
管理ノードでは呼びません。

構造ごとにSCFを一度計算し、保存GSをx・y・zで再利用します。
`existing_gs={"pristine": "保存GSの場所"}`とすれば、その構造のSCFを省略します。
他の構造には各々のGSを作ります。既存GSには再開データが必要で、物理モデル・擬ポテンシャルと
実行ファイルが一致することを確認します。SCFの混合率や停止条件は異なっていても再利用できます。異なる構造へ励起済み状態を使い回しません。
計算にはJSONに保持した全精度のDFT設定を使い、準備済みGS入力をバイト一致で再現することを
確認します。丸められたextxyz座標からGS入力を再生成しません。

SCF未収束ならGSデータ・残差履歴・作成可能な図を残し、その構造を確認待ちの
`interrupted`として、応答開始前に止めます。他の独立な構造は続行できます。
自動再試行や混合率の変更はしません。途中の応答が失敗した場合も、それまでの出力を残し、
その構造を失敗として記録します。単にプロセスが終了したかではなく、`batch-results.json`と
各構造の研究記録を確認してください。例のCLIは失敗・確認待ちがあれば終了コード2を返します。
x・y・zの出力、GS診断、条件・費用の記録は新しい結果ディレクトリへ保存します。
スペクトルの統合、熱平均、物理的な収束基準の採用は別の解析です。

今回確認したのは模擬バックエンドによる順序・独立性と配布物の動作です。
実Siの16原子・完全結晶／調和標本で、GS→3方向応答と保存・解析の接続を確認しています。128更新の短い試験であり、物理的に収束したスペクトルや大規模計算の費用校正は確認していません。
DFT・TDDFTそれぞれの数値検証と混同しません。

### GSと各方向を別のジョブにする

`stage="gs"`は選んだ構造のGS計算・確認だけを行います。TDDFTの初期状態や
応答状態は作りません。各構造の結果に`ground_state_directory`が記録されるので、
このGSを次のジョブへ引き継ぎます。

`stage="response"`は選んだ構造すべての`existing_gs`を指定し、例えば
`response_axes=["y"]`として実行します。この段階ではSCFを起動しません。
GS指定の不足、方向の誤り・重複、存在しない段階は、結果ディレクトリ作成前に拒否します。
x・y・zの別ジョブで同じ保存GSを読み込めますが、結果ディレクトリは別々の新規の場所を
指定します。この逐次実行器がジョブの同時実行や投入を行うわけではありません。

既定の`stage="all"`では、GSを計算または再利用して指定方向を進めます。
実行用JSONに`stage`と`response_axes`を記載します。準備用入力には3方向すべての
独立した要求を残します。未選択の方向はゼロ応答ではなく未計算です。
誘電率テンソルを組み立てる前に、記録された`thermal_execution.stage`と
`thermal_execution.responses`を確認してください。

## 別ジョブの結果を集めて誘電率テンソルを見る

```sh
python -m salmonpy.examples.thermal_response_collect --write-input collect.json
# 準備入力と保存したハッシュ、各ジョブの結果ディレクトリを指定する
python -m salmonpy.examples.thermal_response_collect collect.json NEW_COLLECTION
```

完了した結果の時刻・A/c・電荷電流を、一つの出力アーカイブへコピーします。
電子計算は起動しません。xだけの結果も保存できますが、未計算方向は明示し、ゼロで埋めません。
方向が重複した場合は採用する結果を一つ選びます。同じ準備バッチ・物質・要求条件・時刻列、
各構造で同じGSマニフェストであることを照合します。単位・インパルス・ファイルの不一致は、
集約先の作成前に検出します。入力・GS・研究記録・応答のハッシュを残しますが、
出典の認証や物理的な精度の証明ではありません。コピー後の配列は元の保存場所がなくても解析できます。
来歴を確認するためだけに、古い波動関数をすべて再ハッシュする処理は加えません。

```python
from salmonpy.disordered_response import thermal_dielectric
result = thermal_dielectric("NEW_COLLECTION", "pristine", field_kind="total",
                            subtract_initial_current=False, window="none")
```

指定するのは物質IDだけではなく、どの構造かを表す項目IDです。このテンソル解析には
独立した3方向が必要です。背景電流は、保存時も解析時も既定では引きません。
差し引く必要があると利用者が判断した場合だけ、`subtract_initial_current=True`を明示します。
通常の前処理として自動では行いません。
場は全巨視的電場と確認して指定してください。自己無撞着な縦波計算での外場・入射場とは
取り替えられません。現在の横波ドライバは指定A/cで駆動しますが、任意データの場の種類を
この関数が物理的に判定するわけではありません。

既存のFortranの後退差分で`time[1:]`のEを求め、同じ終端の番号の電流を使います。
FFTと既存Fortranのテンソル変換で`[周波数, 電流方向, 駆動方向]`の誘電率を返します。
この離散的な対応だけで連続時間の精度は認定しません。dtと時間長の収束を確認します。
DCや駆動が弱い周波数・独立性が不足する周波数には`valid`マスクを使います。
先頭のインパルスにHann窓を掛けると駆動が消えるため、ここでは窓なしを出発点にします。
これはスペクトルの収束済み条件ではありません。減衰、長波長補正、熱平均を自動で選びません。
強い場では、誘電率として解釈する前に強度依存も確認します。一つの熱変位構造の結果だけで
熱平均が収束したとは扱いません。

数値だけでなく、`valid`が真の範囲の実部・虚部を図にして比較します。
Matplotlibを使う例です。

```python
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 1, sharex=True)
for i, name in enumerate(("x", "y", "z")):
    mask = result.valid[:, i, i]
    axes[0].plot(result.omega[mask], result.values[mask, i, i].real, label=name)
    axes[1].plot(result.omega[mask], result.values[mask, i, i].imag, label=name)
axes[0].set_ylabel("Re epsilon")
axes[1].set_ylabel("Im epsilon")
axes[1].set_xlabel("Angular frequency (a.u.)")
axes[0].legend()
with open("NEW_SPECTRA.png", "xb") as output:
    fig.savefig(output, format="png", dpi=150)
plt.close(fig)
```

対角成分だけでなく非対角成分も同じ添字順です。
非対角成分にはk点と対称性の検査も必要で、3方向のジョブが完了しただけでは精度を判断できません。
変換式は背景電流・非対角成分を含む合成伝導率テンソルで確認しています。実Siでも短時間の保存応答から解析へ接続しましたが、物理的に収束した光学スペクトルの検証ではありません。

各研究記録の収束状況と費用も`record_summaries`へコピーします。同じGSの費用が
方向ごとの記録に繰り返し含まれる場合があるため、自動で足して総費用とはしません。

## 来歴を含めてスペクトルを保存する

```python
from salmonpy.disordered_response import save_thermal_dielectric
saved = save_thermal_dielectric(
    collection, "pristine", "NEW_SPECTRUM", field_kind="total")
```

背景電流は既定で引きません。`epsilon`は有効な周波数だけの複素3×3テンソル、
`omega`は対応する角周波数（原子単位）です。`omega_all`、`valid_frequency`、
`frequency_indices`で除外した周波数も確認できます。無効なDCや欠けた方向を
ゼロの誘電率として扱いません。既存の保存先には上書きしません。

保存メタデータには解析条件と、元の集約マニフェストの全文・SHA256が入ります。
そこから物質・GS・方向別応答・収束状況・費用の記録へたどれます。
QEから作ったモデルでは、元の計画・実行JSONのバイト列とSHA256、力定数の識別情報も
完全結晶・変位構造の両方に保持します。外部phonopyモデルにはQEの来歴を捏造しません。
元のフォルダを移動しても保存済みの数値と来歴は読めますが、元ファイルを再検査するには
そのファイルが必要です。ハッシュは対応関係を示すもので、出典の真正性や物理的収束を
保証しません。この保存物は解析結果であり、計算再開用データでも熱平均でもありません。

## 計算ノードへ投入するジョブ例

管理ノードでは、次の操作で実行条件JSONとSLURMスクリプトを作成します。
ここでは計算もジョブ投入も始まりません。既存ファイルには上書きしません。

```sh
python -m salmonpy.examples.qe_phonon_run --write-input qe-run.json
python -m salmonpy.examples.thermal_response_run --write-input gs-run.json
```

```python
from importlib.resources import files
from pathlib import Path
for name in ("qe_phonons", "thermal_response"):
    with Path(name + ".slurm").open("xb") as output:
        output.write(files("salmonpy.examples").joinpath("jobs/" + name + ".slurm").read_bytes())
```

`qe-run.json`には、準備済みQE入力の場所と記録済みマニフェストSHA256、
監査済みの`pw.x`・`ph.x`・`q2r.x`の場所と記録済みSHA256を設定します。
相対パスはJSONファイルの場所を基準にします。`launcher`は施設指定の引数列です。
同梱例の`["srun", "--ntasks", "2", "--cpus-per-task", "1"]`はSLURM用の例で、
全3プログラムがそのMPI起動方法に対応する環境を想定しています。
逐次実行は`[]`です。別の施設では、その施設のランチャーに変更してください。
`timeout`はQEの各段階に対する秒数であり、ジョブ全体の制限時間とは別です。

GSと方向別応答では、同じ`thermal_response.slurm`を使い、別々のJSONと新規出力先を
指定します。現在のこの実行例は1ジョブ1 MPIランクです。多数の構造・方向は独立した
ジョブへ分けられますが、電子内部のMPI並列をこの実行例から指定する機能はありません。

| ジョブ | JSONの主な指定 | 実行前の確認 |
|---|---|---|
| GSのみ | `stage="gs"`, `item_ids=["pristine"]`など | 入力・擬ポテンシャル・実行プログラムの対応 |
| x応答のみ | `stage="response"`, `response_axes=["x"]`, `existing_gs` | 対象の全IDについて保存GSを明示 |
| y／z応答 | 同じGS、`["y"]`／`["z"]` | 各ジョブで別の新規出力先 |

GSの各物質の研究記録にある`ground_state_directory`を、次のジョブの
`existing_gs`に設定します。未収束の場合は残差を確認してから続行を判断します。
ジョブが終わっただけで応答へ進めず、SCF確認待ちや失敗の記録を確認します。
この例は後続ジョブを自動投入しません。

スクリプトのノード数・CPU数・メモリ・時間は小さい例で、必要量の見積もりではありません。
施設のキュー・アカウント・module設定を追記し、JSONの`threads`・`launcher`と
資源要求を合わせます。`SALMONPY_PYTHON`、`RUN_CONFIG`、`RUN_OUTPUT`を施設の方法で
バッチへ渡してください。`RUN_OUTPUT`は未作成の保存先にします。

**投入する際だけ**、施設の手順で編集済みスクリプトを送信します。SLURMでは
QEは`sbatch qe_phonons.slurm`、GS／応答は下記の検査付き入口で作った`NEW_JOB/job.slurm`を使います。
Pythonコマンド自体を`srun`や`mpiexec`で包まないでください。QEの外部MPI起動は
JSONの`launcher`が担当します。他のジョブシステムではヘッダーを施設の形式へ置き換え、
同じPythonコマンドを計算ノードで1回だけ実行します。

確認済みなのは、スクリプトの構文・入力書き出し・模擬コマンドへの引数の受け渡しです。
実際の施設へのジョブ投入やQE計算は検証していません。

### GS・応答の投入前検査とジョブ作成

```sh
python -m salmonpy.examples.thermal_response_run gs-run.json --check
python -m salmonpy.examples.thermal_response_run gs-run.json --prepare-job NEW_JOB
```

両方とも計算・MPI起動・ジョブ投入をしません。入力のファイル一覧・構造と、選択した実行ファイルの
SHA256・コンパイル時Libxc有効／無効を照合します。必要なLibxcが無効または確認できない場合、
投入用ファイルは作りません。Libxcライブラリの存在やリンクだけを根拠に有効とは判断しません。

`NEW_JOB`には`execution.json`、`check.json`、`job.slurm`を保存します。
スレッド要求はJSONに合わせますが、メモリ・時間・キュー・環境は施設と計算規模に合わせて確認・編集します。
確認後に利用者が`sbatch NEW_JOB/job.slurm`を実行します。出力先は`NEW_JOB/results`です。
相対参照は管理ノード上で解決するため、管理・計算ノードで同じ場所から読める配置で準備してください。
既存GSの内容や施設MPIの動作、収束・必要資源の十分さまで保証する検査ではありません。
元の雛形`thermal_response.slurm`は構成を参照する例で、選択済み入力の検査を代わりに済ませるものではありません。

実行時の照合は、投入前の検査後に入力や実行ファイルが変わった場合の補助です。
計算ノードで初めて不適合を発見することを前提にせず、投入前に上記を実行します。

QEの固定セル緩和では、原子配置を`data-file-schema.xml`の高精度な分数座標から取り出し、
セルは元の入力値を保ちます。標準出力の丸めたセル表示は再入力に使いません。
緩和XMLを別に保持し、SCFが元ファイルを更新した後もハッシュで確認できます。
音響和則後のΓ音響モードの差は補正量を含みます。`raw`の変換誤差と`after_ASR`の補正後の差を
分けて確認し、許容幅を広げたことを物理的収束の証拠にしないでください。

### 監査した設定とジョブ設定を揃える

`thermal_response_run --prepare-job`は、操作開始時に読んだ一つのJSONを監査し、その設定を`NEW_JOB/execution.json`へ書き出します。操作中に元JSONを編集しても、未監査の変更内容へ切り替えません。入出力先・実行ファイル・保存GSのパスはJSONの文字列で指定します。ジョブ作成後に設定を変えた場合は、変更後の内容を改めて監査してください。

生成された`check.json`には、書き出した`execution.json`のSHA256が入ります。管理ノードでの準備・監査・ジョブファイル作成は、計算や投入を開始しません。入力とLibxcの確認は、施設環境・保存GSの整合性・物理的な収束の保証とは区別します。
