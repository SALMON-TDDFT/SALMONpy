# SALMONpy

SALMONpy models how materials respond to light. Start with a Lorentz–Drude
response or semiconductor Bloch equations. A separate solver runtime supports
the silicon RT-TDDFT example and the FDTD thin-film tutorial.

## Install and verify

Use a fresh CPython 3.12 environment. Place one matching [release wheel](https://github.com/SALMON-TDDFT/SALMONpy/releases) in an empty directory. On Windows replace the wildcard with the exact filename.
The binary-only option stops if a matching wheel is unavailable.

```sh
python -m pip install --only-binary=:all: ./salmonpy-0.1.0a13-*.whl
python -m salmonpy.quickstart
```

The quickstart runs two short regression checks using NumPy and the bundled
native library. For the Si and film examples, download the matching runtime ZIP
and verify its SHA256 before use. Keep the ZIP intact.

- [Installation and runtime selection](https://github.com/SALMON-TDDFT/SALMONpy/blob/v0.1.0a13/salmonpy/WHEEL.en.md)
- [Thin-film validation and replay](https://github.com/SALMON-TDDFT/SALMONpy/blob/v0.1.0a13/tutorials/thin-film/README.en.md)
- [Runtime downloads and corresponding sources](https://github.com/SALMON-TDDFT/SALMONpy/releases)
- [Third-party notices](https://github.com/SALMON-TDDFT/SALMONpy/blob/v0.1.0a13/LICENSE.THIRD-PARTY)

## 日本語

SALMONpyは光に対する物質の応答を計算します。空のディレクトリに対応するwheelを1つ置き、Windowsでは実ファイル名を指定します。上記の手順でLD・SBEの動作を確認できます。
Siの電子状態計算と薄膜のFDTD計算には、別途OSに合ったランタイムZIPが必要です。

[導入手順](https://github.com/SALMON-TDDFT/SALMONpy/blob/v0.1.0a13/salmonpy/WHEEL.md) ·
[薄膜の検証と再現](https://github.com/SALMON-TDDFT/SALMONpy/blob/v0.1.0a13/tutorials/thin-film/README.md)
