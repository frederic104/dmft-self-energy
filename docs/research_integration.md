# Integrating representation learning with spectral postprocessing

## Go-no-go closeout — 2026-12-05

This is the current decision for the existing data, models and property pipeline.
It supersedes the historical next-step proposals below. **GO** means retain the
stated, bounded result or use the existing diagnostic within its scope; it does
not reopen model selection. **NO-GO** means the specified scientific claim or
extension is unsupported now, not that self-energy surrogates are impossible.

| Claim / use | Decision | Evidence and boundary |
| --- | --- | --- |
| Verified material DFT-derived G0 → converged Sigma surrogate | **NO-GO** | G0-1 producer assignment, basis/conditions and target convergence are unresolved; the two inspected CVO tails oppose stable fixed-point convergence. |
| Existing Track A stored-input → archive-final baseline comparison | **GO: exploratory record only** | Saved-target errors remain descriptive. Nine provisional material–beta groups are not 62 independent physical states; BVO is an already inspected exploratory test. No renewed hyperparameter search. |
| Existing material Sigma → Matsubara G error propagation | **GO: conditional diagnostic** | Matched source/hash/grid/map, fixed H/P/mu/DC and explicitly assumed conventions; reference reconstruction residual is kept separate from model propagation. This is already implemented, not a new physical validation. |
| Validated material occupation, orbital polarization, Z or scattering rate prediction | **NO-GO** | No independent correlated occupation/statistical reference or established low-energy regime and complete per-run conventions. Computing a number is possible under assumptions; validating its accuracy is not presently supported. |
| Validated material interacting DOS or A(k,w) | **NO-GO** | No validated real-axis Sigma/continuation or matched material spectral reference; subspace/DC conventions and BZ/path convergence are unverified. Matsubara normalization does not remove these requirements. |
| Track B finite-bath AIM G and occupation results | **GO: closed controlled benchmark** | Known Hamiltonian and ED G/thermal occupations; retain PCA8 versus grid+G comparisons and their mixed property outcomes. No material or lattice-DMFT inference. |
| Track B impurity spectra / synthetic lattice error propagation | **GO: scoped diagnostics** | Direct complex-z causal candidate and ED reference, matched eta/window. PCA/grid real-axis performance remains unsupported. Synthetic embedding has no DMFT self-consistency loop. |
| Promote the present causal model as the preferred surrogate, or claim a demonstrated speed advantage | **NO-GO** | Existing comparisons do not establish superiority over the simple baselines; wall-time/memory benefit has not been measured. G0 → Sigma and causality alone are not novelty claims. |

### Frozen evidence and what was actually checked

[validation_closeout.json](../reports/material_reference/validation_closeout.json)
preserves four user-exported scalar reports, their original file hashes,
canonical content hashes and compact numerical summaries. SVO implementation
and config hashes were matched to the historical PR #60/#61 commits. The CVO
analysis script hash is recorded but was not independently matched. No raw HDF5,
WSL computation, model inference/training or continuation was executed for this
closeout; imported report values were reviewed and aggregated. This snapshot is
evidence for the human decision, not another eligibility registry or run gate.

- **SVO sign/pairing:** G0-1, G_iw and Sigma_iw each have six stored 1x1 blocks,
  1025 positive and 1025 negative points per block. All reported sign/pair counts
  are zero violations, with no missing pairs/read errors. Maximum adjoint
  residuals are 5.55e-16, 2.39e-15 and 4.09e-15 respectively. These tests do not
  establish spin symmetry or unrecorded inter-block matrix elements. Mesh beta
  agreement is partly construction consistency because meshes are reconstructed
  from metadata; it does not independently establish temperature/energy units.
  The expanded diagnostic mesh did not retrain or extend the 64-point ML models.
- **Conditional SVO normalization:** the projector-derived diagonal M0 is
  0.9999998642211541. Across all six G_iw blocks, maximum fitted-coefficient
  differences are 5.78e-6, 5.96e-7 and 1.46e-7 in positive-index windows 257–512,
  513–768 and 769–1025. This supports approach to the conditional leading
  coefficient; it is not a statistical confidence bound or an exact sum-rule
  certificate. G0-1 reaches fitted M0 about 0.9999998578 in the last window,
  without identifying DFT G0 versus Weiss. Finite-frequency zG itself still has
  subleading terms; its pointwise difference is not the fitted-M0 error.
- **Order limitation:** real-coefficient fits of zG at degrees 2 and 3 have the
  same even-power real-part basis (0,2). Their nearly equal M0 values are not an
  independent check of even-order truncation bias. Only the observed window
  dependence supports the current normalization statement. The code now labels
  M0 order sensitivity `not_assessed`; a unit-residue pole test demonstrates
  equal intercepts despite finite-window bias. Numeric estimates are unchanged;
  no additional raw-data fit is required for this closeout.
- **Independent moments/occupation:** the name-based scan found only
  `/dft_input/density_required`, not a measured correlated occupation. It did not
  establish independent Sigma_Hartree, Sigma_moments or density-matrix evidence.
  Unknown aliases remain possible; do not convert this search into proof of
  global absence. Close independent moment comparison as unavailable from this
  inspection, rather than treating a fitted constant as a verified Hartree term.
- **CVO convergence counterevidence:** for the nominated warmup labels 100000
  and 350000, Sigma iterations 11–15 have growing adjacent complex RMS sequences
  0.0961→0.1278→0.1583→0.1838 and 0.0568→0.0805→0.1105→0.1430. Final Sigma matches
  iteration 15 and the prepared target in the report. The two inspected tails
  do not support a stable fixed point; causes, complete history and other runs
  are not established. Their selection followed prior channel inspection, not
  random sampling. No spin/iteration averaging can certify the group target.
  Group means containing these targets cannot be treated as verified converged
  labels. This does not classify every SVO/BVO/CVO run or the paper as a whole.

The [CVO baseline record](cvo_reference_and_group.md) remains valid as an
archive-target comparison: nearest-neighbor validation complex RMSE is about
0.052945 versus mean 0.11750. Channel-wise constant real errors dominate that
diagnostic; oracle centering is neither a predictor improvement nor a Hartree/DC
identification. Neither this ranking nor the SVO tests repair the CVO target.
The [Track B closeout](track_b_closeout.md) remains the source for its frozen
scores: PCA8 is the Sigma baseline, grid+G has conditional property benefits,
and the causal candidate has substantial spectral-shape errors despite valid
sign/weight behavior. Those candidate searches stay closed.

### Property pipeline audit and missing evidence

Existing `material_prediction_view` checks source/prepared identity, layout and
split roles; reserved tests are protected and exported predictions are labeled
exploratory. `material_pilot.align_prediction` checks target, grid, blocks and
prepared-versus-archive Sigma. `material_pilot.compare` distinguishes
`G_pred-G_reference_calculated` from `G_reference_calculated-G_stored`. Their
complex differences add to the total difference; their RMS values do not add.
Oracle real/imag substitutions remain diagnostics. `ed_properties` uses the
known AIM bath and ED occupation reference; its scalar occupation/moment formulas
must not be transplanted into an unreviewed multi-orbital material convention.
These operations and existing mismatch/oracle tests were inspected. A further
regression verifies that even exact identity predictions with reviewed synthetic
conventions do not promote the material pilot to convergence/generalization.

Before a material property-accuracy claim, all relevant dependencies must be
satisfied, not merely one more numerical check:

1. **Task and physical state:** traceable G0/Sigma producer assignments, units,
   basis/projectors/block mapping, interaction U/J/tensor, beta, mu/DC convention,
   symmetry and same-stage lineage. If U/J/beta vary, condition the model on the
   needed parameters; DFT G0 alone does not encode a freely varied interaction.
2. **Reference quality:** run-specific convergence and solver-uncertainty evidence,
   plus an independent reference for the property being scored. Reconstruct
   reference G/occupation before attributing errors to ML. Keep fixed-mu and
   fixed-filling tasks distinct; an electron-count solve is not currently added.
3. **Real-axis and lattice inputs, where required:** validated continuation or
   direct real-z Sigma, consistently defined reference broadening, basis/DC/mu,
   represented-band/spin conventions, and independent frequency/window/eta and
   BZ convergence. The SVO archive has ten stored weighted k points; that is not
   a k-convergence test or a high-symmetry-path dataset. A(k,w) is an interacting
   spectral function, not a replacement list of DFT band eigenvalues.
4. **Evaluation design:** prespecified property-specific tolerances informed by
   reference uncertainty, physically independent held-out conditions and matched
   baselines. Reusing inspected BVO scores cannot supply a fresh final test.
   Measure cost before claiming a useful surrogate accuracy/cost tradeoff.

The bounded literature check on 2026-12-05 supports these dependencies:
[CTHYB moments](https://triqs.github.io/cthyb/latest/guide/high_freq_moments.html)
relates self-energy moments to interaction/density information and describes
their possible use in tail processing;
[DFTTools analysis](https://triqs.github.io/dft_tools/latest/guide/analysis.html)
requires real-frequency self-energy for interacting DOS/path spectra and does
not supply automatic continuation;
[DFTTools formulation](https://triqs.github.io/dft_tools/latest/basicnotions/dft_dmft.html)
distinguishes lattice projection, Weiss updates and charge feedback;
[Huang, Gull and Lin](https://arxiv.org/abs/2210.04187) treats continuation as an
ill-posed problem even when causal structure is useful. These are requirements,
not evidence that this archive or our outputs satisfy them. No TRIQS runtime or
version compatibility was tested. The essential Mitra–Banerjee DOI remains prior
work; its article page was inaccessible in this follow-up, so no new article-level
verification or novelty claim is made.

### Stop and reopen conditions

Freeze the current conclusions above. Do not add a model, continuation, density
estimate, bath/grid expansion or more whole-data scans to bypass missing evidence.
No new real-data run is required by the reporting/test changes in this closeout.
External database candidates remain [deferred](physics_validation_protocol.md#deferred-external-data-discovery).

Reopen Track A only on **new, scoped evidence**: an authoritative producer record
for a nominated source, or a separately verified compatible reference. Audit that
one condition against the existing per-run review format; one successful condition
validates a pipeline, not an ML corpus. If reference accuracy and conditions are
established, first assess the desired Matsubara property. Reopen material spectra
only after the additional real-axis/lattice requirements above are met. A new
calculation defines new evidence and cannot retrospectively certify old archives.
Track B remains closed unless a separately specified question and fresh evaluation
protocol justify a new experiment. This is the current go/no-go result, not a
promise that further architecture work will cure the data limitation.

## New-laptop handoff and reference pilot — 2026-12-06

This is a prospective plan, not a new physical result or a reopening of the
closed candidate search. The user reports a Galaxy Book5 Pro with Core Ultra 7
258V, 32 GB RAM, 1 TB SSD, Arc 140V graphics (displayed as 16 GB) and AI Boost.
Drivers, WSL allocation, free disk space and measured throughput are unknown.
No target-laptop access, installation, file migration or scientific calculation
was performed for this plan.

The [Intel 258V specification](https://www.intel.com/content/www/us/en/products/sku/240957/intel-core-ultra-7-processor-258v-12m-cache-up-to-4-80-ghz/specifications.html)
lists 4 performance plus 4 low-power efficient CPU cores, 8 threads, LPDDR5X
memory support, Arc 140V and a separate AI Boost NPU. The GPU's reported 16 GB
is interpreted as shared-system-memory capacity, not an additional 16 GB of
dedicated VRAM; confirm the displayed field on the target laptop. Integrated
graphics [uses system RAM](https://www.intel.com/content/www/us/en/support/articles/000020962/graphics.html).
Do not budget 48 GB total or assume 16 GB is permanently reserved. Start with a
CPU baseline and compare a small set such as 2/4/8 MPI ranks with controlled
thread counts; 8 heterogeneous cores do not imply eightfold speedup. AI Boost
has no verified role in this selected QE/CT-HYB workflow and receives no speedup
credit. SSD capacity is not available scratch space; record free space first.

### Transfer the conclusions; retain the evidence separately

Use the existing Markdown closeouts as the working handoff. The source files are
not all "deprecated": a superseded interpretation is different from an obsolete
file format or invalid measurement. CSV/JSON used to establish the closeout stay
historical evidence, even when their data are ineligible as converged targets.

| Material | New-laptop policy |
| --- | --- |
| Repository at a recorded commit, README, AGENTS.md and research/project instructions | Required working context; record any uncommitted changes separately. |
| This closeout, Track B closeout, validation protocol, material/lattice reference docs | Primary handoff; no duplicate narrative report is needed. |
| Tracked validation_closeout.json and public_data/discovery_20261203.json | Arrive with Git; preserve evidence and the existing database leads. Leads are not verified targets; do not repeat discovery automatically. |
| Local scalar reports, frozen NPZ predictions, original data, checkpoints and logs | Retain an old-machine/external backup for audit or reproduction. Not a prerequisite for starting the new SVO pilot. Restore selected files only when needed. |
| Duplicate exports, intermediate plots, caches | Candidates for excluding from the working transfer after confirming their replacement; no deletion is authorized by this plan. |

The old WSL numerical files have not been inventoried here. Do not claim that
all Downloads reports are redundant or that Markdown can regenerate arrays.
The four reports embedded in validation_closeout.json cover only that named
inspection. Keep source hashes, configuration and numerical evidence associated
with any result that may need rechecking. A fresh Git clone omits ignored local
data/results. Raw HDF5 remains outside tracked/shared artifacts and follows the
repository's local-data policy.

### Environment separation and portable records

- **physai:** restore the existing analysis/report environment from the actual
  Ubuntu package records; compare with the historical versions. Recreating an
  environment with that name alone is not reproduction. pyproject.toml contains
  version ranges, not an exact lock. Keep the frozen results and split roles.
- **dmft-ref (proposed name):** a separate Linux environment for the reference
  workflow, with a compatible, pinned TRIQS/DFTTools/CTHYB/solid_dmft set. Python
  is chosen from that supported set, not forced to the old Python 3.13 version.
  QE/Wannier90 may use a separately versioned installation prefix; they need not
  all be Conda packages. Select one consistent MPI/runtime stack per executable
  and Python extension set, and verify which mpirun/libraries are loaded.
- **Optional GPU build:** separate QE build/prefix (and disposable environment
  if required). Do not replace the working CPU binary or alter physai to test it.
  Conda does not isolate Windows drivers, WSL kernels or system-wide runtimes.

On the old Ubuntu system, preserve Conda's full environment export, explicit
package/build listing and pip package listing, plus the repository commit and
commands used. On the new system, record the resolved environment again, OS/WSL,
CPU/GPU identifiers, driver, compiler, BLAS/FFT/MPI libraries and executable paths.
Keep credentials out of shared exports. Do not copy an environment directory and
assume it is portable. No exact new package lock or installation recipe has yet
been tested; freeze one only after import/MPI and small reference tests succeed.
The [CTHYB installation guide](https://triqs.github.io/cthyb/latest/install.html)
requires matching TRIQS major/minor versions and recommends stable releases.

### Intel GPU: a bounded optional experiment

The reviewed [QE 7.5 build source](https://github.com/QEF/q-e/blob/qe-7.5/CMakeLists.txt)
has OpenMP offload controls. The
[development build source](https://github.com/QEF/q-e/blob/develop/CMakeLists.txt)
contains a oneAPI/oneMKL offload path and changes the public GPU options. These
sources establish a code path, not a tested Galaxy Book configuration. Do not
mix flags from different QE versions or use an NVIDIA CUDA recipe for Intel.
The [Intel 2026 requirements](https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-toolkit/2026.html)
describe client GPU runtimes and WSL usage, but do not certify this QE/laptop
combination. Pin the selected source release/commit before any build trial.

The reviewed [CTHYB build](https://github.com/TRIQS/cthyb/blob/3.3.x/CMakeLists.txt)
and [solver FAQ](https://triqs.github.io/cthyb/latest/faqs.html) do not provide a
verified Intel-iGPU execution recipe. Budget the impurity calculation as CPU/MPI;
installing oneAPI, using MKL or accelerating QE does not automatically accelerate
CT-HYB. MPI ranks need distinct random streams; avoid thread oversubscription.
Wannier/postprocessing likewise remain CPU work unless separately demonstrated.

GPU adoption requires all of the following, in order:

1. Identify the actual GPU and its Windows-driver/WSL/runtime combination. Test
   compute access, not just display rendering or a device name. Check FP64 and
   complex arithmetic support and the needed FFT/linear-algebra operations;
   gaming/AI TOPS are not a QE performance estimate. No blanket claim of absent
   or sufficient FP64 throughput is made for Arc 140V without runtime checks.
2. Build the chosen QE version and demonstrate actual device offload (including
   checks against silent CPU fallback). Preserve compiler flags and test output.
3. Compare CPU/GPU on identical structure, pseudopotentials, cutoffs, k mesh,
   precision and stopping criteria. Check energy, target-window eigenvalues and
   any relevant forces/charge before accepting timings; set tolerances from the
   CPU accuracy budget before viewing the GPU differences.
4. Time the whole representative job, including setup/transfers. Separate cold
   start from repeated runs; record sustained power/thermal behavior, total host
   memory and swap, not only one MPI rank's peak RSS. Shared iGPU memory is not
   additional RAM. Accept acceleration only if the repeatable benefit exceeds
   timing variability and correctness is retained.

Proposed effort limit: one documented setup route and up to two hours of active
GPU troubleshooting (not a performance estimate). If unsupported, incorrect or
not usefully faster, stop that branch and continue CPU. Any OS change, custom
solver port or further tuning is a separate decision. Even a large DFT speedup
may have little total benefit when CT-HYB dominates; measure stage times first.

### Execution order and go/no-go gates

| Stage | Proceed when | Stop or defer when |
| --- | --- | --- |
| Handoff / physai | Commit and required docs are present; environment imports and relevant tests pass. Selected restored artifacts match hashes. | Required artifacts are missing for a requested historical reproduction; do not regenerate training to hide their absence. This does not block the new pilot. |
| CPU reference setup | A pinned compatible stack passes upstream small tests and a short prepared-SVO smoke run. Record time/memory; this is not a converged result. | Package/ABI errors, memory exhaustion or sustained swapping; fix this bounded issue before scientific interpretation. |
| ICSD to QE/Wannier | One identified stoichiometric SVO structure, structure/source hashes, reviewed pseudopotentials/XC, cutoff/k-mesh convergence and target-band interpolation. | Ambiguous occupancy/structure or poor band reproduction; no DMFT batch launch. |
| One physical DMFT condition | Fixed documented basis/U/J/beta/mu/DC/symmetry; iteration history and sampling uncertainty support a stable solution and impurity/lattice consistency. | A run merely reaches its iteration/time limit, drifts/oscillates, or its statistical quality exceeds the feasible cost budget. Preserve the failure. |
| Property / dataset extension | Matched property references and accuracy budgets exist; measured per-condition cost permits a small prespecified grid. | No independent accuracy evidence or affordable sampling; one successful condition is not an ML corpus. |

The workflow is QE -> Wannier90 -> DFTTools -> solid_dmft/CTHYB. First use a
prepared official SVO input for setup/cost checks, then the identified ICSD
structure for the new calculation. One-shot means fixed DFT charge density with
an internally converged DMFT loop, not one impurity solve. Full charge feedback,
multi-material generation and low-temperature expansion are deferred. Save
DFT-derived noninteracting Green functions separately from iteration-dependent
Weiss fields, with explicit formulas, basis, energy zero, mu and units. Save all
iterations, solver seeds/statistics, density/moment provenance and restarts.
Do not average unstable iterations into a target. A time budget is a stop rule,
not a physical convergence criterion. If U/J/beta vary later, condition the
surrogate appropriately. Real-axis DOS/A(k,w) needs the additional continuation
and lattice validation stated in the closeout above.

Handoff instruction: read this section and the existing closeouts first; retain
the old no-go boundaries and deferred database catalog. The next authorized
research direction is one new SVO reference, with CPU as the baseline and GPU
as optional. The user runs heavy Ubuntu calculations and supplies reports.
Do not infer new-laptop capabilities from this old machine or claim any planned
installation/benchmark has already passed. No new adapter or model is requested.

## Historical integration review — 2026-11-28

Review date: 2026-11-28. This is a literature-informed implementation decision,
not a new experimental result. The [closed AIM comparison](track_b_closeout.md)
and [upstream data contract](upstream_data_contract.md) remain authoritative for
what this repository has actually demonstrated.

## Decision and corrections to the proposed plan

Integrate complex self-energy learning, observable-aware evaluation and an
explicit lattice postprocessing boundary. Keep continuation and material
reconstruction conditional on evidence. Do not restart the closed candidate
search or recreate the existing HDF5 audit, scalar causal decoder and Sigma+G
objective under new names.

The essential prior work already learns self-energy from noninteracting Green
functions. Its abstract names **CaVO3**, not CrVO3, among the transfer materials.
The upstream repository README instead expands CVO as CrVO3. Preserve the raw
CVO label until archive or author evidence resolves that discrepancy; do not
silently rename files or assert a CrVO3 d1 example.
[Mitra and Banerjee (2026)](https://doi.org/10.1038/s41524-026-02277-6),
[Deep-DMFT repository](https://github.com/hrishitbanerjee/Deep-DMFT).

The upstream learning example emphasizes imaginary components on a reduced
frequency window. That is not a statement that its raw HDF5 archives lack
complex data. The nominated SVO file has already been inspected and contains
complex quantities and DFT/DC payloads. Presence, basis alignment and physical
convergence are separate questions. Neither every intermediate iteration nor
every low-warmup run can be declared unconverged solely from its identifier.
They remain auxiliary/exploratory until their role is supported. Warmup length
is not a measured noise variance. Keep all replicas of the same candidate
material/temperature group together under the existing split policy.

The proposed Zenodo identifier is
[10.5281/zenodo.17215588](https://doi.org/10.5281/zenodo.17215588). Its record and
reuse terms could not be independently retrieved during this review. Before
redistribution, record the actual archive version DOI, file checksum and
applicable data/code terms. A public repository and the paper's open-access
status do not establish identical reuse terms for every artifact. No archive
is redistributed by this change. Open-source DFT still has licenses and
computational costs; the practical constraint is no commercial-license fee.

## Physical and numerical boundaries

### Dyson consistency is conditional on which G0 is supplied

For an AIM, the Weiss field obeys

`Gimp^-1 = Gweiss^-1 - Sigma`,
`Gweiss^-1 = z + mu - epsilon_d - Delta(z)`.

A projected noninteracting lattice Green function is generally not the
interacting DMFT Weiss field. In the lattice, embed Sigma in each k-space
Hamiltonian, invert there, then project and average. Averaging and inversion
do not commute. DMFT additionally imposes `Gimp = Gloc` and updates the bath;
postprocessing a supplied Sigma does not perform that cycle. See the
[DFTTools formulation](https://triqs.github.io/dft_tools/latest/basicnotions/dft_dmft.html).

Consequently, a successful Track B OOD experiment cannot identify the meaning
of Track A `/dmft_output/G0-1`. The existing same-stage Dyson test and generator
evidence in [the validation protocol](physics_validation_protocol.md) address
that question. Even an algebraic match alone cannot establish how the source
quantity was generated or whether DMFT converged.

There is also an identifiability condition on the learning problem: the same
noninteracting AIM G0 can occur at different U and yield different Sigma.
If a future study varies interactions, condition the predictor on U/J and the
relevant temperature/mesh and subspace conventions, or explicitly restrict
those quantities. G0 alone cannot define a universal impurity solver across
unspecified interactions. The current fixed-U/fixed-beta experiment avoids
this particular ambiguity. Transferring its numerical methods to a material
pipeline is reasonable; transferring learned single-orbital finite-bath physics
to a multi-orbital, Hund-coupled self-consistent lattice problem is a separate
hypothesis that the present experiment has not tested.

With the same verified bath, the exact resolvent identity is
`Gpred - Gref = Gpred (Sigma_pred - Sigma_ref) Gref`.
It explains why a small Sigma error can produce a large G error near a sensitive
denominator. The existing Sigma+G objective is therefore a justified comparison,
but its weights and frequency scaling must be selected on validation data.
It guarantees neither correct occupation nor real-axis spectra. Occupation
also requires adequate frequency tails, normalization and a defined filling
protocol. The new lattice kernel keeps mu fixed; fixed-filling comparisons
would require a separately tested chemical-potential solve.

Call this **Dyson-coupled training**, not Delta learning. Delta-ML conventionally
learns the difference between a baseline and a target model; AIM hybridization
Delta is a third, distinct quantity.
[Ramakrishnan et al. (2015)](https://doi.org/10.1021/acs.jctc.5b00099).
The [real-offset counterfactual](aim_error_propagation.md) uses reference targets
and is not a deployable residual predictor. A future residual model would need
to predict its correction from inputs alone; the difference of two causal
self-energies need not itself have positive spectral weights.

### Causal representation is useful but insufficient

The current scalar `PoleBaseline` already represents a real constant plus
positive residues on real poles and can evaluate that rational function at
complex z. Its real-axis use is direct function evaluation, not a second
analytic-continuation algorithm applied to sampled predictions. The closed
comparison does not support adopting it as the primary predictor.

DLR supplies an efficient basis controlled by temperature, cutoff and numerical
tolerance. It is a compression option, not an automatic positivity constraint
or a unique spectral reconstruction.
[Kaye, Chen and Parcollet (2022)](https://doi.org/10.1103/PhysRevB.105.235115).
For a matrix causal decoder, residues must be positive semidefinite Hermitian
matrices, for example `R = L L^dagger`; elementwise positivity is insufficient.
The static term must be Hermitian. Support truncation and too few poles can
bias low-energy peaks while preserving causality. Pole locations in a compact
fit should not automatically be interpreted as physical excitations.

Nevanlinna continuation constrains an admissible family of analytic functions;
it does not make the noisy inverse problem unique.
[Fei, Yeh and Gull](https://arxiv.org/abs/2010.04572).
The TRIQS solver distinguishes diagonal NEVANLINNA and matrix CARATHEODORY
kernels and exposes Pick-matrix diagnostics.
[Solver reference](https://triqs.github.io/Nevanlinna/latest/_ref/triqs_Nevanlinna.solver.Solver.html).
Treat the static self-energy separately and supply the dynamic function in
the convention and normalization required by the selected solver. More
arithmetic precision does not replace error bars or cure incompatible noisy
data. An imaginary-axis fit error alone is not a continuation uncertainty.

A minimal future denoising experiment should use fresh ED states with known
real-axis references: compare the same continuation method on clean, perturbed
and compressed Matsubara data, with identical meshes, budgets and broadenings.
Include two nearby peaks below the available resolution and a pole near the
representation cutoff as counterexamples. Compare integrated weight, spectral
error and peak displacement across prespecified eta values. Synthetic noise
tests establish robustness to the injected noise model, not QMC robustness;
use repeated runs or a covariance estimate before making the latter claim.

### Interpretable probes do not establish disentanglement

Reuse existing bottleneck extraction before adding an encoder. Compare
train-fitted linear and modest nonlinear probes on input-side learned latents,
PCA, raw G0 features and a shuffled-label control under identical physical
group splits. Target-Sigma PCA is a descriptive compression control, not an
input-only predictor. Score probes on independent states, not six spin/orbital
blocks or three initialization seeds as independent samples.

The frozen AIM study holds U and beta fixed; it cannot demonstrate encoding of
their variation. An occupation probe is meaningful there. A low-frequency
Matsubara slope is only a proxy for Z when a Fermi-liquid regime and extrapolation
are justified; finite-bath ED does not supply a generic material quasiparticle
weight. Likewise, `-Im Sigma(iw0)` is not a measured real-axis zero-frequency
scattering rate. Iteration and warmup cannot be used as physical coordinates.

Latent rotations can change coordinate interpretations without changing the
decoder. Predictability, visual clusters and orthogonal coordinates therefore
do not establish independent physical factors. Controlled interventions or
repeated calculations at matched physical parameters are needed to separate
physics from solver artifacts. This follows the general identifiability
warning in [Locatello et al. (2019)](https://proceedings.mlr.press/v97/locatello19a.html).
With only a few material families, position the work as a controlled feasibility
and error-propagation study, not a universal materials manifold or foundation
model. The local catalog is not simply two independent oxide samples; its
candidate groups and repeated runs must be described separately.

## Basis, energy and double-counting alignment protocol

Prefer the original compatible DFT archive when its meaning can be established.
A new QE/Wannier90 or Elk Hamiltonian is not a drop-in replacement for an
unknown original correlated subspace. The following is a protocol to establish
compatibility, not a certification currently implemented by the new kernel.

1. **Define the physical calculation.** Match structure, lattice constants,
   XC functional, pseudopotential/all-electron treatment, spin/SOC convention,
   correlated atoms and orbitals, interaction U/J and temperature. Record whether
   the calculation is charge self-consistent and which charge density produced H.
2. **Establish the subspace.** Record projector/Wannier construction, local axes,
   orbital order, outer/frozen windows and normalization. Compare noninteracting
   bands, projected G0 and local crystal-field matrices in a common energy window.
   Matching eigenvalues alone does not establish matching eigenvectors.
3. **Demonstrate a basis map.** Use orbital/projector overlaps where available.
   Rotate H, projectors, Sigma, DC and any interaction tensor consistently. Test
   unitary covariance of the resulting observables. If windows/subspaces differ,
   a single local unitary may not exist; treat that case as a new model requiring
   its own calibration, not a reproduction of the public calculation.
4. **Align energy and DC.** Match units and energy origin for H, mu and Sigma.
   Record whether Sigma is before or after DC subtraction. Subtract the DC
   potential matrix once during embedding; `dc_energ` is an energy functional
   contribution and cannot replace that potential. Do not tune DC against the
   test spectrum. Compare fixed-mu errors separately from fixed-filling errors.
5. **Verify the lattice reconstruction.** Check the noninteracting limit, matrix
   causality, high-frequency normalization, finite-window weight and mesh/eta
   sensitivity; compare local G and filling to the original reference when
   available. A trace-positive spectrum alone does not prove matrix causality.
6. **Separate BZ and path products.** Use a converged weighted BZ mesh for DOS;
   a high-symmetry path gives A(k,w), not a DOS quadrature. Label the retained band
   window and spin multiplicity. A(k,w) has broadened spectral features and is
   not simply a new set of Kohn-Sham band eigenvalues.

These controls are practical: current solid_dmft documentation explicitly warns
about correlated-orbital embedding, crystal-field mismatch and using a
disentangled Wannier model with the chemical potential of a larger DMFT window.
[solid_dmft changelog](https://triqs.github.io/solid_dmft/4.0.x/ChangeLog.html).

For an aligned converted archive, use `SumkDFTTools` DOS/band postprocessing with
properly supplied real-frequency Sigma, mu and DC.
[DFTTools analysis](https://triqs.github.io/dft_tools/latest/guide/analysis.html).
For a new open-source calculation, budget an SCF/NSCF calculation, convergence
checks and Wannier construction before the dense mesh and k path. Elk task 820
also depends on a prepared ground state and Wannier-projector/path definitions;
it does not recover the original gauge from a Sigma file.
[QE interface](https://triqs.github.io/solid_dmft/4.0.x/input_output/DMFT_input/dft.html),
[Elk converter](https://triqs.github.io/dft_tools/3.1.x/guide/conv_elk.html).
Pin a mutually compatible TRIQS/converter/solver stack when executing that
phase; do not combine examples from different versions blindly.

## Incremental architecture and priorities

| Priority / decision | Reuse | Increment and boundary |
| --- | --- | --- |
| Now: can the lattice resolvent and projection be evaluated correctly? | `provenance.py`, NumPy, existing config/report layout | Implemented `lattice.py`, explicit NPZ/YAML contract, analytic tests, synthetic demonstration. No HDF5 guesses or new models. |
| Track A evidence: can a selected archive support a material reconstruction? | `hdf.py`, `triqs_inspection.py`, `validation_protocol.py`, `physics_review.example.yaml` | Fill only unresolved quantity/basis/DC/lineage evidence for a selected run; request generator metadata if needed. No repeated whole-data audit. |
| Fresh Track B generalization: does the conditional Sigma+G benefit survive a genuinely new parameter block? | `ed_workflow.py`, `ed_external_test.py`, `learning/dyson_objective.py`, `ed_report.py` | Prespecify new physical states and one holdout beyond the training support; keep validation/final test separate. Vary U/beta only in a separately declared study. Existing reserved scales lie within training range. |
| Representation interpretation | `ed_baselines._network_diagnostics`, existing trained scalers and checkpoints | Add a reusable latent extractor/probe evaluator only for a dataset with the required variable variation; no new encoder by default. |
| Continuation robustness | `PoleBaseline.predict_z`, `ed_spectra.py`, exact ED reference | Direct pole evaluation is the first reference. Add an optional external continuation adapter only after a matched ED noise/eta protocol is frozen. |
| Real-material DOS/A(k,w) | Existing selected-run audit plus verified converter | Add one versioned adapter to the normalized contract or call DFTTools directly; compare one aligned reference before expanding materials. No auto-conversion based on array dimensions alone. |

`src/` owns numerical operations; `scripts/` only composes an example;
`configs/` declares conventions; `tests/` checks independently known limits;
`reports/local/` holds generated arrays, figures and provenance without being
committed. The current addition needs no TRIQS, DFT or continuation installation.
See [the executable reference workflow](lattice_reference.md).

The subsequent [matched error-propagation experiment](lattice_error_propagation.md)
now connects full complex ED/frozen-pole exports to this kernel. Its six-state
exploratory subset exposes spectral errors despite nonnegative spectra and
near-matching window weights; it does not establish lattice self-consistency or
a real-axis ranking against Matsubara-only PCA/grid models.

## Alternatives and their appropriate role

| Approach | Benefit | Limitation / best next use |
| --- | --- | --- |
| PCA/Ridge and current grid+G | Cheap, already compared; separates Sigma accuracy from property utility | No structural real-axis causal guarantee; retain as baselines, not direct DOS providers |
| Fixed real poles with positive residues | Direct complex-z evaluation; cheap scalar causal model | Pole support/resolution bias; current causal candidate underperformed; use as controlled spectral reference |
| DLR/IR compression | Compact temperature-aware imaginary-axis basis | Compression is not positivity or unique continuation; consider only if representation cost/conditioning is the question |
| Joint Sigma+G plus separately scaled tail/moment penalties | Targets resolvent sensitivity and known asymptotics | Requires verified bath and reliable moments; select weights on validation, not test; do not confuse loss terms with independent evidence |
| Nevanlinna/Caratheodory (or Padé control) | Connects admissible Matsubara data to real-frequency families | Noise sensitivity and nonuniqueness remain; benchmark on ED before a material claim |
| Direct broadened ED spectrum comparison | Known reference, avoids adding another inverse problem to the first test | Finite-bath impurity scope only; compare all states and eta dependence rather than one attractive curve |
| Original compatible DFT archive | Best opportunity for faithful lattice reproduction without a new DFT run | Depends on projector/DC provenance and a compatible runtime |
| New QE/Wannier90 or Elk model | No commercial DFT fee; independent, reproducible Hamiltonian | Additional convergence/subspace work; without demonstrated alignment it is a new exploratory model |

The research contribution to test is whether a compact representation preserves
observables under specified shifts with a favorable accuracy/cost tradeoff.
It is not the already established G0-to-Sigma mapping, causality by itself, or
an unvalidated plot of a material DOS.
