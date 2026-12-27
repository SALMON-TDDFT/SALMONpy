# Comparison plans and evidence examples

Use the relevant example, not a mandatory template or a new results schema. Keep
short plans in the existing conversation/run record. Reuse known conditions and explicit confirmation for the same unchanged stage.
Before each important research stage, present concrete parameters, comparisons,
figures, cost and the stopping point, then wait for human confirmation. Do not
reapprove routine actions within that scope, or infer approval for a new stage.
Every newly computed GS stops with saved data and residual plots even if converged.
See [the five research workflows](research-workflows.md).

## A compact comparison plan

State the scientific question and target observable; the reference or control;
what changes and what stays fixed; outputs and sample times needed for comparison;
the figures and error definitions; applicable existing convergence evidence;
and the resource/job scope. Separate a user's criterion from a suggested screening
value. State what a pilot can test and what remains untested at production scale.
Use actual supported API/route details from the catalog, not these prose examples
as executable parameter defaults. Prefer the documented public Python interface
and a short configuration/example over rebuilding its ctypes ABI, checkpoint
format or MPI protocol. A management-node ban on executing/copying GS now does
not itself ban the documented compute-node preparation later. State a genuine
API gap before proposing a low-level adapter. If only planning was requested,
stop at preparation; leave unknown physical settings explicit instead of turning
an arbitrary preview into the proposed production pulse.

## LD fitting: reproduce measured optical constants

Question: which saved or fitted model describes the supplied data over the intended
pulse band? Use source n,k or complex epsilon as reference. Preserve sample conditions,
units, complex-sign convention and provenance. Change requested pole counts/seeds or
fit bands while holding reference data, frequency grid and error definition fixed.
Reuse a stored candidate where that answers the question; do not refit by default.


For model selection, use optical_fit_selection: its plan-only output lists both proposed families and the actual material/cases, Drude choices, initial values, budgets and windows. Changing plan does not rewrite cases. Confirm the actual case list before --run; alternatives remain allowed.

Before fitting, use the applicable [Python input audits](validation.md#run-python-input-audits-before-submission-or-execution)
and any documented input-only data/catalog checker. Do not manually repeat their
checks or invoke a fitter as a pretend dry run. For uncovered conditions, retain
the documented argument requirements. Plan the fit/evaluation/pulse bands and
residual figures; optimizer behavior and physical suitability need actual results.

Prepare real/imaginary epsilon overlays with reference points and model curves,
plus component residuals or local zooms where needed. Show fit/evaluation bands and
pulse support. Distinguish whole-band complex RMS from local or small-absorption
errors, and optimizer termination from residual acceptance. A low total RMS must
not hide a narrow spurious pole or a relative error dominated by near-zero data.
Compare a simpler alternative if relevant; do not automatically choose the most poles.

Example handoff: 'In this band, model A has the following measured absolute and
relative differences. The real/imaginary overlays and residual zoom show where
it disagrees. Optimizer status and out-of-band behavior are reported separately.
Here are the source conditions and model/data files. For your target wavelength,
this is the tradeoff between candidates; the physical suitability is your judgment.'
Use actual numbers/figures, never fill this example with invented measurements.

## Crystal response: compare waveforms from the same GS

Question: how does a selected observable change with pulse strength/polarization?
Reuse one compatible GS and create fresh independent states. For a strength scan,
hold pulse shape, polarization, duration, cell/grid/k/XC and analysis settings fixed.
For polarization studies, state the component or projection being compared.
Use A/c and physical charge-current signs, not E substituted as A. Shared-model
states can occupy several points in one MPI group when the selected runtime/profile
supports them; group width is not state count. Different-input registration is a
separate explicit choice. Follow collective order; do not spawn nested MPI launchers.

Before starting, run the applicable [Python input audits](validation.md#run-python-input-audits-before-submission-or-execution).
Read uncovered conditions from the report and selected initial-state/observation
contract, rather than repeating checked file/runtime comparisons by hand. A later
tensor needs independent directions and compatible histories. Match the selected
same-step or multirate adapter; do not impose equal dt on supported subcycling.
Checks available only after initialization belong to an authorized compute-node
connection test, not a state launched on the management node.

Retain background current by default. Do not detrend or subtract the initial
current merely to improve a diagnostic or obtain agreement; subtraction requires
an explicit user choice.

Arrange A, correctly timed E, j and measured electron-number output before running;
include the exchanged J dot E work for a coupled study. Request other observables
only when they answer the question. Do not confuse input electron count with a
measured norm. Express the 1e-5 electron-loss guide as [N(0)-N(t)]/N(0),
not as an absolute number of electrons. Preserve optical/electronic step numbers
and their clock origin.

Present current overlays and differences at common physical times, pulse-normalized
response when testing linearity, electron-number drift, and absorption or spectral
comparisons if available. State restart/independence comparisons separately from
physical convergence. Mark absent diagnostics and uncertain memory rather than
claiming a resource ceiling or inventing a finite result. A short trial is not
proof of the full grid/duration, memory budget or requested observable's accuracy.

Example handoff: 'These runs share the stated GS and fixed settings. This figure
shows the changed pulse and current, this one the normalized difference and norm
history. Here is the J dot E definition/clock and the available convergence evidence.
The deviation and remaining uncertainty are quantified; whether it changes your
physical conclusion is your decision.'

## Molecular near field: keep the spatial driving and reference explicit

Question: how does a nanostructure's spatial field change molecular response?
Use the user's one-way or feedback route explicitly. Reuse compatible saved molecular
GS and field data. State molecular position/orientation, integration center R,
field component locations, units, both time grids, and matching current step/frame
contract. The molecule need not sit on a Yee point. R is the chosen path/expansion
origin; r is an electronic-grid position. Resolve the field across the electronic
domain, not only at its center. Interpolation cannot recreate unresolved field scales.

Before driving the molecule, run the applicable [Python input audits](validation.md#run-python-input-audits-before-submission-or-execution).
Keep the scientific coverage/origin and E/H step-sequence choices explicit; a
file/structure audit does not validate the near-field transfer. Use documented
input-only field descriptors for additional covered conditions. Plan the needed
observations and restart/readback without initializing states or MPI merely for
inspection. Interpolation residuals, source/work consistency and molecular response
still require field/result data and the corresponding later diagnostics.

A structure-free reference must share molecular geometry, illumination, response
sampling and analysis when testing enhancement. Keep vacuum/self-field references
used for feedback distinct from that physical control; do not silently substitute
one for the other. If reference data are absent, present the existing result and
identify what comparison is still missing. Do not start a new GS just to complete a plot.

Plan field slices/components over the molecular domain and the molecule's position;
density-change or polarization/current traces with overlays/differences where
available; and interpolation/expansion residuals and grid/refined-region sensitivity
when relevant. Label data-derived figures versus synthetic interface fixtures.
For feedback, also show transferred-source/work consistency under that route's
self-field/Hartree treatment. One-way response does not establish feedback accuracy.

Example handoff: 'The first figure shows the spatial drive and R relative to the
molecule. These response figures use the stated clock and reference. Here are
absolute/relative differences and source/work checks when available. Missing
response/reference data and untested near-field resolution remain explicit.
The figures support your interpretation, not an automatic excitation-success verdict.'

## Review the figures before handoff

Open generated plots. Check labels/units, actual sample times, baselines, masks,
reference alignment, shared color scales and meaningful local discrepancies.
Include data/settings paths so the user can reproduce or change the view. Keep
numerical summaries alongside plots. Plotting failure alone does not invalidate
completed physics or authorize a new calculation. Never draw illustrative curves
as evidence for a missing trajectory. Recommend the next useful comparison without
starting an unrequested campaign or deciding physical success/failure for the user.

An approved series never overrides post-SCF review. Save each new/changed GS,
show residual figures and stop before starting the next not-yet-started
calculation. Split automatic GS batches/helpers into GS-only execution and a
separate reviewed next stage; do not wait for interactive input inside a batch
job. Already-running independent work is not to be cancelled without permission.
ASE research uses dft_from_atoms → GS save/report → human review → selected
saved-GS response, not tddft_from_atoms or its combined connection-test sample.

Before estimating or proposing longer/larger runs, follow the accuracy/cost alternatives table in the selected-language RESEARCH_WORKFLOWS guide. For relevant options report accuracy benefits/risks, resource benefits/costs, applicability, comparison figures and measured versus estimated cost. Human selection precedes new cases; preserve the post-SCF stop.
