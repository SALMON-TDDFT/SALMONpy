# ASE Calculator：全エネルギーと本体の力

`salmonpy.ase_calculator.SalmonCalculator` は独立した任意モジュールです。
このモジュールのimportにはASEが必要ですが、SALMONpyの通常のimportやLDなどには不要です。
対応する物理量は `energy`（eV）と `forces`（eV/Å）。応力・free_energyは公開しません。
対応範囲は3次元周期・中性・固定イオンSCF・非スピン分極、PZ／Libxc-PZ／Libxc-PBEとスカラーKY／NC-UPF擬ポテンシャルです。
Libxcには対応した計算プログラムが必要です。擬ポテンシャルの生成汎関数・元素との整合を確認してください。TB-mBJの力は対象外です。

SALMONの力は診断値として扱い、構造最適化やフォノン生成の信頼できる入力として採用しません。構造緩和・力の定数にはQEなど別の計算手段を使い、得た構造をSALMONpyのGS／光応答へ渡します。NLCCなどの実装検証記録があっても、力の物理精度を保証するものではありません。

## NLCC付きUPFの力

**既存・未検証計算プログラムのLibxc-PBE＋NLCC付きUPFの力は拒否します。**
通常の`SalmonExecutable(path, sha256)`だけではNLCC力は有効になりません。
PZ＋KYへ変更しても、構造最適化に十分な力の精度が保証されるわけではありません。

実装検証を終えた計算プログラムは、次の入口で読み込みます。

```python
from salmonpy.runtime import load_runtime, load_validated_build

engine = load_runtime('my-runtime', required=['nlcc-forces'])
# または、自分で監査・検証したビルドと、その検証記録を指定する。
# engine = load_validated_build('work/build.json', 'checks/validation.json')
print(engine.nlcc_force_xc)  # ('pz', 'libxc_pz', 'libxc_pbe')
```

この`engine`をCalculatorへ渡すと、対応範囲のNLCC力を取得できます。
実行ファイルのSHA256・修正パッチ・XC/コア力の微分検査・固定Si8の実行検査が
結び付いた記録を要求します。別の場所へ同梱するときも実行検査をやり直します。
対象はCPU・非スピン分極・スカラーNC-UPFです。記録は信頼できるビルドと検証の
コマンドで生成したものを使い、手で有効化フラグを付けません。

**これは実装の回帰検証であり、利用する物質の力の収束を保証しません。**
支持表の線形補間・切断境界、格子・k点・SCFの収束は別途確認してください。
検証記録は、核密度の寄与を含むXCと力の実装を対象とします。対応するソースと実行ファイルの組を使い、別の実行ファイルへ記録のラベルだけを移さないでください。

検証記録がない場合、UPFの有効または不明な`core_correction`指定、もしくは
`PP_NLCC`要素を検出すると、力要求は計算開始前に`PropertyNotImplementedError`となります。
エネルギーのみ利用でき、力はキャッシュしません。エネルギー取得可能と物理的な検証済みを
混同しないでください。低水準の`GroundStateResult.forces_hartree_per_bohr`も、
計算プログラムの妥当性を自動認定する入口ではありません。

```python
from ase.build import bulk
from salmonpy.ase_calculator import SalmonCalculator
from salmonpy.dft import Pseudopotential, SCFSettings
from salmonpy.fdtd import SalmonExecutable

atoms = bulk('Si', 'diamond', a=5.43, cubic=True)
atoms.calc = SalmonCalculator(
    executable=SalmonExecutable(executable_path, validated_sha256),
    directory='ase-calculations',
    pseudopotentials=[Pseudopotential.from_file('Si_rps.dat', atomic_number=14, local_channel=2)],
    electrons=32, states=32, grid=(32, 32, 32), kmesh=(2, 2, 2),
    scf=SCFSettings(max_iterations=500, tolerance=1e-12), threads=2,
)
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
# forcesは診断用。構造最適化やフォノンの入力へ転用しない。
gs = atoms.calc.last_ground_state
```

`electrons` は省略可能です。各構造の擬ポテンシャル価電子数の合計から決定し、明示値が異なれば計算開始前に拒否します。`states`・`grid`・`kmesh` は明示指定です。

上の格子はSiの例であり、任意の系や目標精度への推奨値ではありません。
実行ファイルにはGS収束報告と `gs_forces.dat` の `SALMONPY_FORCES_V1` 報告を含めます。
監査と実行環境の準備はDFT.md、追加依存はASE.mdを参照してください。

## 状態・保存・失敗

同じ構造へのenergy/forces問い合わせはASEのキャッシュを使います。位置・セル・元素・
周期境界・初期電荷/磁気設定が変われば、新しいGS計算を行います。初期電荷・磁気設定に
非ゼロ値があれば現在の非スピン分極入口では拒否します。既定では前のGSを流用しません。`warm_start=True` の場合は下記の条件で波動関数を再利用します。

各計算は指定ディレクトリ内の新規 `gs-...` に保存し、以前の結果を上書きしません。
このため長い最適化では保存量が増えます。結果の保持・削除は利用者が管理します。
同じCalculatorインスタンスを複数スレッドから同時使用することは想定しません。

モデル設定は構築時に固定し、`set(...)` による変更は拒否します。格子などを変更する場合は
新しいCalculatorを作って `atoms.calc` に設定します。SCF未収束時は警告と `SCFReviewRequired` で構造最適化などの自動継続を止めます。保存結果は例外の `result` に残り、残差履歴は `report_directory` から確認できます。未収束の力はCalculator結果に登録しません。残差と入力条件を確認してから再計算します。実行失敗・破損出力・非有限値の場合は結果と `last_ground_state` を消去し、古い力を返しません。失敗ログは計算ディレクトリに残ります。

`GroundStateResult.forces_hartree_per_bohr` で本体の力を原子単位で読み出せます。
このプロパティには新しい力報告ファイルが必要です。過去の報告なしGSを読み直せても、
そこからこのプロパティを取得できるとは限りません。

## egg-box効果と力の検証

実空間格子では、原子と格子の相対位置によって全エネルギーが揺れることがあります。
そのエネルギーを有限差分した力にも揺れが含まれます。本体の軌道微分による力を
有限差分値に置き換える実装にはしていません。

検証では次の三つを分けます。

1. 本体の力を正しい原子順・符号・単位で渡しているか。
2. 全原子の剛体並進に対するエネルギーの揺れが、格子間隔とともに小さくなるか。
3. 本体の力とエネルギー微分が、SCF精度・格子・変位幅に対してどう収束するか。

今回の変位Siでは16³の半格子並進で約0.27 eV、24³で約0.044 eVのエネルギー差があり、
1格子並進では元のエネルギーに戻りました。粗い格子の数値微分だけで本体の力の良否を
判定しないでください。実際の数値と条件は検証記録を参照してください。

ソース中の `tools/check_force_grid.py` で同じSi診断を再実行できます。
`tools/test_ase_calculator.py` は24³格子・固定セル・一部原子固定のBFGSを1ステップ実行し、
エネルギー低下と接続動作を確認するテストです。構造最適化の収束や物性精度の保証ではありません。

参考： https://pubs.rsc.org/en/content/articlehtml/2015/cp/c5cp00351b

## warm start（明示的に有効化）

`SalmonCalculator(..., warm_start=True)` を指定すると、直前の成功したGSと計算条件が一致する場合、波動関数を新しい原子位置のSCF初期値にします。セル・格子・k点・元素順・擬ポテンシャル・電子数・軌道数・XCが異なる場合は新規SCFです。元ファイルの破損はエラーとして扱い、黙って新規SCFへ切り替えません。失敗後は古いエネルギー・力・初期値候補を返しません。

混合履歴・旧原子位置は引き継がず、反復数をリセットします。状態と出力先は各計算で独立です。`warm_start` は既定Falseです。SCFの同一許容誤差で新規計算とのエネルギー・力を比較してから、最適化に使ってください。高速化は系によって変わります。

結晶TDDFTの基本は **transverse**（`trans_longi='tr'`）。Longitudinalは誘起場を扱う別の明示的な選択で、Calculatorの既定ではありません。ASEの固定セル最適化／Born–Oppenheimer MDと、電子・イオンを同時伝播するEhrenfestは別です。初版の目標には孤立系・non-collinear・Ehrenfestを残し、今回の対応済み範囲と区別します。

## 計算済みの結果を研究記録へまとめる

```python
from salmonpy.outputs import save_research_record
# calcは、計算を完了したSalmonCalculatorです。
data = calc.research_record_data(report_directory="new-scf-diagnostics")
save_research_record("new-ase-research.json", material={"id": "my-material"}, **data)
```

この操作はASEの計算要求を出しません。最後に成功した計算の保存GSと、独立して保持したASE結果を使います。Atomsを編集しただけでは記録は更新されません。まだ成功した計算がない場合や、次の計算が失敗した場合は、古い結果を新しい構造の結果として出力しません。SCF確認待ちの保存結果は例外の`result`から既存のGS記録入口で確認してください。

保存GSのエネルギーはHartree、ASEで計算済みの`ase_energy`はeV、`ase_forces`はeV/Åとして区別します。力は既に許可され計算された場合だけ含み、NLCC等の利用条件は変えません。公開キャッシュ`calc.results`を編集しても、記録用に保持した値は変更されません。図・SCF条件・費用の扱いは[研究結果記録](OUTPUTS.md)と同じです。
