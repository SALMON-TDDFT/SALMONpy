# v0.1.0a13の導入

[English](WHEEL.en.md)

[wheel・ランタイムZIP・SHA256SUMSの入手先](https://github.com/SALMON-TDDFT/SALMONpy/releases)

64ビット版CPython 3.12を使用します。a13 wheelと同じOSのa10ランタイムZIPを組み合わせます。a10 wheelにはLinux・Windows用ZIPの登録がありません。ソース外の空のディレクトリに対象のwheelと外側ZIPを各1本置き、信頼できる配布元のSHA256SUMSと両方のハッシュを照合してください。不一致なら停止します。依存関係の取得にはネット接続が必要です。コンパイラは不要です。

## macOS 26 Apple Silicon

```sh
shasum -a 256 *.whl *.zip
python3.12 -m venv env
. env/bin/activate
python -m pip install --only-binary=:all: ./salmonpy-0.1.0a13-cp312-cp312-macosx_15_0_arm64.whl
python -m pip check
python -I -m salmonpy.quickstart
python -m pip install --only-binary=:all: ase==3.29.0 f90nml
python -m pip check
python -I -m salmonpy.examples.si_intro prepare intro --runtime-artifact salmonpy-runtime-macos-arm64-0.1.0a10.zip
```

## Ubuntu 22.04 x86_64 (glibc 2.35)

```sh
sha256sum *.whl *.zip
python3.12 -m venv env
. env/bin/activate
python -m pip install --only-binary=:all: ./salmonpy-0.1.0a13-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
python -m pip check
python -I -m salmonpy.quickstart
python -m pip install --only-binary=:all: ase==3.29.0 f90nml
python -m pip check
python -I -m salmonpy.examples.si_intro prepare intro --runtime-artifact salmonpy-runtime-linux-x86_64-0.1.0a10.zip
```

## Windows Server 2022 x86_64 (PowerShell)

```powershell
Get-FileHash -Algorithm SHA256 -Path *.whl,*.zip
py -3.12 -m venv env
.\env\Scripts\Activate.ps1
python -m pip install --only-binary=:all: ./salmonpy-0.1.0a13-cp312-cp312-win_amd64.whl
python -m pip check
python -I -m salmonpy.quickstart
python -m pip install --only-binary=:all: ase==3.29.0 f90nml
python -m pip check
python -I -m salmonpy.examples.si_intro prepare intro --runtime-artifact salmonpy-runtime-windows-x86_64-0.1.0a10.zip
```

## 準備成功後に実行

1ランク・1スレッドで実行し、各コマンドの正常終了を確認してから進みます。

```sh
python -I -m salmonpy.examples.si_intro run intro --threads 1 --memory-budget-gib 4
python -I -m salmonpy.examples.configured_si intro/runtime configured_si
python -I -m salmonpy.examples.ase_tddft intro/runtime ase_tddft
```

quickstartのPASSと、intro/result・configured_si・ase_tddft内のreport.jsonのpassed=trueを確認します。GSエネルギー（Ha）と電流21時刻（原子単位）の回帰許容差 — 1e-7 Ha, atol=1e-9, rtol=1e-5.
