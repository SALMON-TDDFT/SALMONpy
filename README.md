# SALMONpy

[3 OSの導入手順](salmonpy/WHEEL.md) / [Installation](salmonpy/WHEEL.en.md)

SALMONpy models light propagation and material response in Python. Assign a
dispersive dielectric to one region of an FDTD grid and a real-time TDDFT
model to another, or use the materials, electronic structure and analysis
tools independently.

SALMONpyは光伝播と物質応答を扱うPythonパッケージです。FDTD格子の領域ごとに
分散誘電体や実時間TDDFTなどの物質モデルを割り当てられます。
物質応答、電子状態計算、解析の各機能は単独でも利用できます。

## v0.1.0a13 · Alpha

[Package description · パッケージ説明](PYPI.md)

[Release notes · 更新内容](RELEASE_NOTES.md) · [Thin film](tutorials/thin-film/README.en.md) · [薄膜の検証](tutorials/thin-film/README.md)

CPython 3.10–3.14 wheels cover Linux x86_64, Windows x64 and Apple Silicon. The installation examples use Python 3.12. Quickstart requires NumPy and the wheel. Si and the slab tutorial also need the matching runtime ZIP.

CPython 3.10〜3.14用wheelはLinux x86_64、Windows x64、Apple Siliconに対応します。導入例にはPython 3.12を使います。quickstartにはNumPyとwheelが必要です。Siと薄膜例には同じOSのランタイムZIPも使います。

SALMONpy includes a partially modified version of FFTE. See the
[acknowledgements and changes](NOTICE) and [third-party terms](LICENSE.THIRD-PARTY).
Choose the Linux, Windows or Apple Silicon ZIP in the installation guide above. See the [Si guide](salmonpy/SI_INTRO.en.md).

SALMONpyはFFTEを一部改変して使用しています。
[謝辞と変更内容](NOTICE)および[第三者ライセンス](LICENSE.THIRD-PARTY)をご覧ください。
上記の導入手順でLinux、Windows、Apple Silicon用のZIPを選択します。[Si入門](salmonpy/SI_INTRO.md)をご覧ください。

## Getting started · はじめに

- [English: start here](salmonpy/README.en.md) · [日本語：はじめに](salmonpy/README.md)
- [Research workflows](salmonpy/RESEARCH_WORKFLOWS.en.md) · [研究の手順](salmonpy/RESEARCH_WORKFLOWS.md)
- [Python examples](salmonpy/examples/README.en.md) · [サンプル集](salmonpy/examples/README.md)
- [Installing the calculation programs](salmonpy/RUNTIME.en.md) · [計算プログラムの準備](salmonpy/RUNTIME.md)
- [Research Skill and session Hooks](salmonpy/README.en.md#supply-research-instructions-at-session-start) · [研究SkillとHook](salmonpy/README.md#会話開始時に研究手順を渡すhook)
- [Task discovery for AI assistants](salmonpy/AI_USAGE.md)

Already using SALMONpy? Choose [a feature to add](salmonpy/examples/README.en.md#add-to-existing) / [既存計算への追加](salmonpy/examples/README.md#add-to-existing).

For an explicit source build on Ubuntu/Debian, use a fresh Python 3.10+ virtual environment.
The earlier a10 Git install was tested on Ubuntu 24.04 with Python 3.13 and gfortran 13.3.
Run from the extracted a13 source directory. This version retains the corrected Si current reference. This quickstart checks LD/SBE only.

Ubuntu/Debianでソースから導入する場合は、Python 3.10以上の新しい仮想環境で実行します。
旧版a10のGitからの導入はUbuntu 24.04、Python 3.13、gfortran 13.3で確認済みです。
展開したa13ソースのルートで実行してください。Siの修正済み電流参照値は維持しています。ここでの導入確認はLD/SBEのみです。

```sh
sudo apt install gfortran libopenblas-dev pkg-config git
python -m pip install .
python -m salmonpy.quickstart
```

[Questions and bug reports · お問い合わせ](https://github.com/SALMON-TDDFT/SALMONpy/issues)

Use Python 3.10 or later. Check the distribution channel for the exact version. For a local build,
follow the [build and audit instructions](salmonpy/PACKAGING.md). Install
the verified wheel in a fresh virtual environment. Run the following
commands outside the source directory, substituting your wheel path.

Python 3.10以上を使用してください。[構築・監査手順](salmonpy/PACKAGING.md)に従い、
検査済みwheelを新しい仮想環境に導入します。以下はソースディレクトリの外で実行し、
wheelのパスは実際のファイル名に置き換えてください。

```sh
python -m pip install "<verified-wheel-path>"
python -m salmonpy.manual
```

With that wheel installed, finish the first short LD/SBE calculations with:

```sh
python -m salmonpy.quickstart
```

The command needs no additional input and prints `SALMONpy first calculations: PASS`
with the results directory. See the language guides above for wheel installation.
For AI assistants: `python -m salmonpy.manual` prints a capability summary and first-test instructions;
search a task afterward instead of reading the entire JSON catalog.

The installation wheel (a Python distribution package) includes the compiled LD/SBE
libraries. Install a matching wheel to try these calculations without a Fortran compiler.
Serial FDTD on explicit cell coordinates, with LD/tensors and vacuum PML, also
uses the matching wheel; see [coordinate-grid FDTD](salmonpy/FDTD_MATERIALS.en.md#run-an-fdtd-state-on-explicit-cell-coordinates).
DFT, TDDFT, bands and the separate uniform-grid FDTD executable/MPI interfaces
additionally need a compatible SALMON executable or shared library: use a prebuilt distribution when available, or explicitly build the bundled sources.
Importing SALMONpy never downloads or compiles software.

For coupled calculations, Python can call FDTD and electronic calculations one step
at a time in the same processes, using MPI groups to share the work. Start with the
basic examples before the [coupling guide](salmonpy/COUPLED.en.md).

This is the independent SALMONpy repository. It includes the solver sources used by
its Python interfaces; an upstream SALMON checkout is not required.

For building distributions, source layout and implementation notes, see the
[developer guide](docs/development/README.md).

SALMONpy is derived from SALMON (Apache-2.0). See [LICENSE](LICENSE),
[NOTICE](NOTICE) and [third-party notices](LICENSE.THIRD-PARTY).

[Research Skill setup and example](salmonpy/README.en.md#optical-science-research-with-an-ai-assistant) · [研究用Skillの配置と依頼例](salmonpy/README.md#aiと光科学研究を進める)


## Support and citation · 対応範囲と引用

- macOS builds target Apple Silicon. Intel Macs are unsupported.
- Molecular SOC hybrids including VV10 are disabled. MPI solver coupling
  and iterated molecular feedback are experimental.
- [exciting sodium](docs/exciting-live-connection.md) is a separate optional worker.

macOSはApple Siliconに対応します。分子SOC混成は対象外です。
MPI結合と分子の反復フィードバックは実験機能です。excitingは別途導入します。

For the published v0.1.0a13, cite Tomohito Otobe, SALMONpy, v0.1.0a13 (2027), using the version DOI below.
[CITATION.cff](CITATION.cff) lists the software and the accompanying manuscript separately.

v0.1.0a13の引用には、Tomohito Otobe、SALMONpy、v0.1.0a13（2027年）と下記の版別DOIを記載してください。[CITATION.cff](CITATION.cff)ではソフトウェアと関連論文を分けて記載しています。

- SALMONpy [v0.1.0a13](https://github.com/SALMON-TDDFT/SALMONpy/releases/tag/v0.1.0a13) · 版別 DOI [10.5281/zenodo.25892351](https://doi.org/10.5281/zenodo.25892351)
- SALMONpy [v0.1.0a12](https://github.com/SALMON-TDDFT/SALMONpy/releases/tag/v0.1.0a12) · 版別 DOI [10.5281/zenodo.25738015](https://doi.org/10.5281/zenodo.25738015)
- SALMONpy [v0.1.0a11](https://github.com/SALMON-TDDFT/SALMONpy/releases/tag/v0.1.0a11) · 版別 DOI [10.5281/zenodo.25709930](https://doi.org/10.5281/zenodo.25709930)
- SALMONpy v0.1.0a10 · 版別 DOI [10.5281/zenodo.25683957](https://doi.org/10.5281/zenodo.25683957)
- SALMONpy v0.1.0a9 · 版別 DOI [10.5281/zenodo.25681048](https://doi.org/10.5281/zenodo.25681048)
- SALMONpy v0.1.0a8 · 版別 DOI [10.5281/zenodo.25676189](https://doi.org/10.5281/zenodo.25676189)
- SALMONpy (all versions) · 全版共通 DOI [10.5281/zenodo.25676188](https://doi.org/10.5281/zenodo.25676188)
