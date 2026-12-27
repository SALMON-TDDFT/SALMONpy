# Explicit pseudopotential downloads

[日本語](PSEUDOPOTENTIALS.md)

Download with the user's authorization on a connected preparation machine, then transfer files with the inputs to compute nodes. Calculations and imports never trigger this operation.

Fetch the pinned Apache-2.0 Si file used by the bundled example:

```sh
python -m salmonpy.pseudopotentials NEW_DIRECTORY --silicon-example --allow-download
```

Or use Python; create the parent directory beforehand:

```python
from salmonpy.pseudopotentials import download, silicon_reference
path = download(silicon_reference(), 'NEW_DIRECTORY', allow_download=True)
```

The new directory contains the file and `download.json` recording provenance, license, URLs and SHA256. Existing destinations are rejected. HTTPS is required, including redirects; downloads are limited to 64 MiB and must match the pinned SHA256. A mismatch does not publish a calculation file or update the reference.

For other files, construct `PseudopotentialReference(filename, atomic_number, url, sha256, license, source)`. A local JSON with these fields is accepted by `--reference FILE.json`. Obtain the expected hash from a trusted source; do not automatically trust a hash computed from an unknown download. License metadata records the publisher's declared terms and does not grant redistribution rights for arbitrary URLs. The caller must check permission.

Acquisition verifies file identity. References explicitly declaring `file_format="UPF2"` additionally check NC data and declared element/XC/valence/SOC/NLCC/semicore metadata against the header or shell records. This is not full numerical-data or calculation-compatibility validation; local-channel suitability and grid convergence remain separate. Supply those conditions through `Pseudopotential.from_file(path, ...)`. GS/2 continues to store references without triggering downloads.

## Selecting PseudoDojo data and SOC

The current catalog pins PBE v0.4: scalar-relativistic H, C, N, O, Al, Si, Ti, Se and W; fully relativistic W and Se for WSe₂, plus Ni with 3s/3p semicore (18 valence electrons) for the [short SOC test](NICKEL_SOC.en.md). Catalog entries record file identity/header metadata, not successful physical calculations for every element.

```sh
python -m salmonpy.pseudopotentials --list --element W --xc PBE --relativity fully-relativistic
python -m salmonpy.pseudopotentials NEW_W_DIRECTORY --catalog-id pseudodojo-pbe-0.4-fr-standard-w --allow-download
```

```python
from salmonpy.pseudopotentials import catalog_reference, download
from salmonpy.dft import Pseudopotential
reference = catalog_reference('pseudodojo-pbe-0.4-fr-standard-w')
path = download(reference, 'NEW_W_DIRECTORY', allow_download=True)
potential = Pseudopotential.from_file(path, atomic_number=74, local_channel=3,
                                     reference=reference)
```

Version, XC, relativity, valence count, NLCC, SOC flag and upstream commit are recorded. Header metadata and hash are checked during download and Python loading. No element-only choice silently substitutes a different version. Grid convergence and local-channel suitability require separate checks.

PseudoDojo data are CC-BY-4.0: credit PseudoDojo and ONCVPSP and cite their work. See the [official project](https://github.com/PseudoDojo/pseudodojo) and [PseudoDojo paper](https://doi.org/10.1016/j.cpc.2018.01.012). The wheel includes references, not a bulk copy of these UPFs.

**End-to-end SOC support is in progress.** FR acquisition/loading and explicit SOC DFT inputs are implemented. [Ni validation](NICKEL_SOC.en.md) covers independent SCF states and fresh-process SCF restart, plus independent TDDFT states and direct restoration within the same process or after process exit with unchanged MPI layout. Changed-layout SOC RT restart remains unvalidated. A SOC request never falls back to scalar-relativistic propagation. Monolayer WSe₂ is the first verification target.

## Radius candidates for choosing a real-space grid

Inspect explicit projector attributes and ONCVPSP channel-radius candidates in a local UPF2 file without network access, calculation or file modification:

```python
from salmonpy.pseudopotentials import cutoff_radius_candidates
report = cutoff_radius_candidates('material.upf')
print(report)
```

Each candidate includes `radius_bohr`, its original text, tag, attribute and channel. `pp_sha256` identifies the inspected bytes. `selected_candidate` is always `None`: confirm the generation definition and select a radius explicitly, even when only one candidate exists. This inspection does not validate a potential's format suitability or physical accuracy.

`PP_NONLOCAL/PP_BETA.*@cutoff_radius` describes a projector radius. When the generator is identified as ONCVPSP and `PP_INFO/PP_INPUTFILE` contains labelled `lmax` and `l, rc, ep, ncon, nbas, qcut` entries, the reader also extracts each channel's `rc`. This is the pseudization matching radius, which need not equal the projector attribute. Candidates retain the original row and its one-based line number within the embedded input.

An unrecognised label, incomplete/out-of-order channels, or a nonpositive/nonfinite radius makes that table unavailable. If no usable candidates remain, the report has `status="unknown"`. KY, PSP8 and arbitrary prose are not guessed: request a documented radius instead. Malformed XML raises an input error.

ONCVPSP definitions: [official annotated input](https://github.com/oncvpsp/oncvpsp/blob/master/doc/32_Ge_annotated.dat), [PseudoDojo UPF example](https://github.com/PseudoDojo/ONCVPSP-PBE-SR/blob/master/B/B_std.upf).

PSP8 `rchrg` is a **model core-charge radius**, not a projector radius. Never substitute it or the radial mesh endpoint for a grid-planning radius. For `plan_grid_scan`, convert the selected value to angstrom and supply `radius_angstrom`, `definition` and `pp_sha256`. No minimum candidate is selected automatically.

Format references: [Quantum ESPRESSO UPF specification](https://pseudopotentials.quantum-espresso.org/home/unified-pseudopotential-format), [UPF writer](https://github.com/QEF/q-e/blob/develop/upflib/write_upf_new.f90), [ABINIT PSP8 specification](https://docs.abinit.org/developers/psp8_info/).

candidates_for_elements(elements, xc=..., relativity=...) reports local candidates and missing elements without selecting/downloading. See [source preparation](PREPARATION.en.md#acquire-structure-and-potential-sources) for structure/selection provenance and explicit acquisition.

## Catalogs, candidates and acquisition records

`list_references` and `candidates_for_elements` inspect installed references without networking, automatic choice or downloads. Catalog schema and reference filenames/hashes/URLs/declarations are checked. Unknown or duplicate selected IDs are rejected; no other XC or relativity is substituted. A missing catalog candidate does not mean the provider has no such file.

Acquisition is a separate operation using the selected reference and explicit `allow_download=True`. Its `download.json` is acquisition evidence, not an import format that triggers another download or GS restart. Recorded license terms are not permission themselves. Download in the connected preparation environment under the user's established permission, then transfer to compute nodes.
