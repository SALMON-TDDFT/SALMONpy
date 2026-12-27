# Scalar Si8 exchange tools

Use [NATIVE.md](NATIVE.md) for production performance comparisons of
`apply_k_orbits` and `crystal_pair`, including symmetry fallback. The
default is one column group. Use `learned_compare.sh` for learned ACE.

## Before a run

From the repository root, estimate both routes without starting MPI.

```sh
python3 tools/si8_exchange/estimate.py --nr 12 --nk 4 --occupied 16 --symmetry cubic --ranks 16
```

The packaged estimator owns the calibration and selection policy. If the
larger time is at most 1.10 times the smaller, the CLI requests a choice
and exits nonzero. Use the requested `--method kfft` or `--method pair`.
The historical three-group fits in `validate_estimate.py` require archived
CSV inputs. Do not use those fits to time the current default.

## Independent numerical checks

* `python3 tools/si8_exchange/check_band_fixture.py` checks the first
  representative's eight-band subspace under all 24 little-group operations
  at the 20³ cutoff. It generates its own temporary fixture and fails at a
  maximum absolute defect of 1e-11 or greater.
* `reference_mpi.py` shares the orbital generator with the native benchmark
  and implements exchange and ACE independently in NumPy. It checks the
  full 64-point mesh in the original gauges. Its replicated data, timings
  and logical payloads describe only this reference implementation.

Run from the repository root on a POSIX host with NumPy, mpi4py and 16
available physical cores. Use a new directory for each four-method series.
The first job creates one reference array per rank. The others read them.

```sh
set -e
d=$(mktemp -d)
for method in full hermitian crystal kfft; do
  python3 -m salmonpy.local_mpi -n 16 --cores 16 --threads 1 -- python3 tools/si8_exchange/reference_mpi.py "$method" "$d" --repeat 1
done
```

At 12³ real-space points and 4³ k points, the first three routes enumerate
4096 ordered k pairs, 2080 unordered pairs and 74 symmetry classes. The
k-point FFT route partitions 22 representative real-space rows. These are
work units. The JSON output separately reports individual FFT counts,
action and energy differences, ACE fit and symmetry defects.
