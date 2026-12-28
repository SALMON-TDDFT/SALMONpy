# Windows x64 validation only

Do not merge this fixture branch into main. These are candidate files, not a release.
The CPython 3.12 wheel uses the existing a10 runtime format. Each suite creates a
new Python environment and a fresh result directory. Run cases and slab in separate
clean copies. Check SHA256SUMS before installation. No research inputs are required.

See the repository NOTICE and LICENSE.THIRD-PARTY for SALMON and FFTE. The wheel
includes solver source and component notices. The runtime includes separate notices.
The MSYS2 UCRT64 compiler libraries use the following source packages. Verify the
archives against SOURCE-SHA256 and the official MSYS2 signatures. Build with the
packaged PKGBUILDs using makepkg-mingw in a clean UCRT64 environment. The runtime
uses libgcc, libgfortran, libquadmath, libwinpthread and libgomp. The wheel omits
libgomp and uses delvewheel to relocate the other DLLs.

- https://repo.msys2.org/mingw/sources/mingw-w64-gcc-16.2.0-7.src.tar.zst
- https://repo.msys2.org/mingw/sources/mingw-w64-winpthreads-14.0.0.r777.g38da246f8-2.src.tar.zst

Run python -I test.py replay in a third clean copy. This uses the installed
tutorial to recover the synthetic 160 nm film (700 nm, 10 fs) from a macOS
record, checks the Windows preflight and new run record, then compares five
spectra including transfer-matrix results (absolute tolerance 1e-11).
