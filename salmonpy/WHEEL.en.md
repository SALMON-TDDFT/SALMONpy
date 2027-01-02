# v0.1.0a13 installation

[日本語](WHEEL.md)

[Download wheels, runtime ZIPs and SHA256SUMS](https://github.com/SALMON-TDDFT/SALMONpy/releases)

Use CPython 3.12, 64-bit. Use the a13 wheel with the matching a10 runtime ZIP. The a10 wheel lacks the Linux and Windows registrations. Use an empty directory outside the source tree with exactly one matching wheel and its outer ZIP. Obtain SHA256SUMS from the trusted distributor and compare both hashes before installing. Stop on any mismatch. Dependencies require network access. No compiler is needed.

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

## Run after successful preparation

Use one rank and one thread. Check each exit status before continuing.

```sh
python -I -m salmonpy.examples.si_intro run intro --threads 1 --memory-budget-gib 4
python -I -m salmonpy.examples.configured_si intro/runtime configured_si
python -I -m salmonpy.examples.ase_tddft intro/runtime ase_tddft
```

Check quickstart PASS and passed=true in report.json under intro/result, configured_si and ase_tddft. Regression limits for GS energy (Ha) and 21 current samples (a.u.) — 1e-7 Ha, atol=1e-9, rtol=1e-5.
