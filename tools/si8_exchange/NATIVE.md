# Synthetic scalar Si8 exchange comparison

Use a POSIX host with 16 available physical cores, MPI Fortran, FFTW3, LP64
OpenBLAS and NumPy. Set CHECKER to the absolute path of the approved
check_forbidden_eigensolvers.py and FFTW_ROOT and BLAS_ROOT to their
installation prefixes. Leave SALMON_EXX_ORBIT_COLUMN_GROUPS unset.
From the repository root run

```sh
set -e
d=$(mktemp -d)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bash tools/si8_exchange/build_native.sh "$d/build"
python3 tools/si8_exchange/native_fixture.py "$d"
for case in cubic polar broken; do
  for route in kfft native; do
    (cd "$d/build" && shasum -a 256 -c checksum)
    (cd "$d/$case" && mpirun -np 16 ../build/compare "$route" > "$route.log")
  done
done
```

Both jobs call apply_k_orbits directly. The second requests crystal_pair,
checks the selected branch and compares its action, energy and ACE fit with
the first. The broken fixture changes one representative on one rank and
requires collective fallback. Empty ranks participate. No physical SCF or RT
job is launched. The default fixtures have 12³ grid points, 4³ k points
and 16 occupied bands. Use native_fixture.prepare(path,n,m,polar,nb)
with a new path to produce other sizes.

Use the median of rank maxima for iterations 1–3 after warmup 0. RSS is the
largest process high-water mark including test data. Traffic counts logical
remote complex payloads, excluding control messages. FFT counts are analytical
per direction. Calibration uses both symmetry groups at (Nr,Nk,bands)
(12,4,8/16/32), (16,4,16), (20,4,16), (12,6,16). The four checks at
(16,4,8/32) are held out. The legacy validate_estimate.py concerns groups=3.
