# CC0 optical numerical subset

Twelve scalar n,k tables and the original CC0 license. The Beliaev SiN table is tracked by its catalog SHA256.
The oxide film datasets are SiO2, Al2O3, TiO2, Ta2O5 and HfO2.

Read the current adopted models in ../OPTICAL_DATA.md or ../OPTICAL_DATA.en.md.
The model() defaults include CP8 for Ag, CP5 for Si, and CL-derived CP
approximations for four oxides. The adopted ITO CP9 model is available for
coordinate-grid FDTD. Retained LD trials and material_list.csv describe the LD
alternatives.

Tensors use an explicitly assumed isotropic diagonal model with one independent
component when directional data are absent. This does not establish anisotropy.
Inspect the source sample conditions, calibration band and local residuals before
using the coefficients for a different sample or frequency range.
