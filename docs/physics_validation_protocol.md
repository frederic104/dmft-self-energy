# Physics validation protocol and figure conventions

The [2026-12-05 go/no-go closeout](research_integration.md#go-no-go-closeout--2026-12-05)
is the current decision. The nominated SVO sign/pairing and conditional
normalization runs are complete; independent moment comparison is unavailable
from the inspected evidence. Commands below are retained for reproduction, not
a request to repeat or expand the diagnostics.

The remaining general checklist originated before the closeout; its entries are
not uniformly executed. The user's local exploratory run reported 62 runs
in 9 candidate groups, with final BVO arrays equal to stored iteration 5 and
large later stored-array changes. Those observations motivate reference review.
The selected 64-frequency window, unreviewed energy/basis conventions and unknown
solver uncertainty currently limit physical interpretation.

## Order of work and evidence to retain

| Order | Question | Work and retained evidence | Interpretation limit |
|---|---|---|---|
| 1 | What are the inputs and targets? | Match code/input/publication definitions to each raw path; record DFT projected G0 versus Weiss, basis, U/J, filling, mu and DC conventions. | Names or scalar metadata alone do not establish physical meaning. |
| 2 | What happened near the large stored change? | Compare all numbered arrays, signed changes per block, and original log/code stages around iterations 5–9; record restart/mixing/mu/DC provenance. | Adjacent numeric labels may not mean identical pre/post-solver stages. |
| 3 | How uncertain is the reference? | Request independent seeds and solver bin/autocorrelation information at fixed reviewed physical conditions. Check up/down and orbital differences only against justified symmetries. | Warmup/iteration variations are correlated records, not independent error bars. |
| 4 | Are same-stage impurity quantities consistent? | Use reviewed Weiss, G_imp and uncorrected solver Sigma; save matrix Dyson residuals and inversion-conditioning sensitivity. | Small algebraic residuals do not establish lattice self-consistency. |
| 5 | Are static and dynamic terms reliable? | Compare stored density/interaction moments with wider-frequency tails. Declare several fitting windows/orders before fitting and retain residuals and variation. | Do not call the first-window mean Sigma-infinity or silently shift target energies. |
| 6 | Did DMFT reach a physical fixed point? | With H0/projectors available, compare G_imp and G_loc in the same basis, filling, mu and relevant energies across complete cycles; record noise and mixing alongside residuals. | Fixed iteration counts, final equality and one declining norm do not certify convergence. |
| 7 | Does prediction preserve the intended observables? | Freeze validation criteria, then compare reference versus predicted filling, orbital polarization and eligible metallic Z estimates. Independently validate continuation before lattice spectra/DOS. | A global Matsubara error or necessary sign check does not certify spectral accuracy. |

The diagnostic command writes `validation_plan.json` and a compact status table
in `summary.md`. `observed` means a descriptive calculation was performed;
`researcher_attested` refers to supplied evidence; neither means independently
verified physics. The plan does not block exploratory execution.

## Energy and frequency checks

### Completed bounded check: normalization and moment inventory

The user-returned SVO reports from PR #60 found no sign/pairing violations in
G0-1, G_iw or Sigma_iw: six scalar blocks each, 1025 positive and 1025 negative
points, no missing pairs/read errors. Reported source and implementation hashes
matched the nomination and PR code. That check is closed; no all-run expansion.

This completed check asked whether G_iw's leading 1/z coefficient is consistent with
the existing conditional projector representation, and whether the same archive
contains identifiable information for an independent Sigma-moment comparison.
This still covers one nominated run, not additional independent physical states.

The command below is retained for reproduction, not as a new execution request.
The `--tail-config` mode inventories names/shapes/attribute names containing
moment, Hartree, density, occupation, interaction, U/J, basis or tail indicators;
it does not read candidate payloads, assign their stage, or certify their meaning.
No matching names is not proof of absence under other names. A stored moment may
already have been imposed in tail postprocessing; matching it is then not an
independent validation. `density_required` is not a correlated occupation.

For each explicitly selected scalar Green block, fit `zG = M0 + c1/z + ...`
with real diagonal coefficients, using scaled inverse frequencies, degrees 2 and
3, and **all three** one-based inclusive positive-mesh windows below. Retain M0,
fit residuals, design conditioning and window/order spread; do not select the
best fit or turn a small residual into a physical pass. The existing `atol/rtol`
options are not tail-fit acceptance thresholds. Missing window points cause an
error rather than clipping. No Sigma-infinity or occupation is fitted.

The G_iw expectation is the active-band weighted sum of P P-dagger, followed by
the existing symmetry/local rotation. Only its mapped diagonal is compared to
stored scalar blocks; missing off-diagonals are not measured zeros. The existing
YAML assumptions remain assumptions. G0-1 receives **no assigned expectation**:
its fitted M0 does not distinguish a DFT input from Weiss. Identity is not forced,
and there is no renormalization. Consistent reciprocal energy/G units leave zG
unchanged; the calculation does not verify eV or the producer's basis.

```bash
cd ~/projects/dmft-self-energy
conda activate physai
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m dmft_data.matsubara_checks \
  --source data/raw/hdf5/SVO/svo_beta40_nwarmup100000.h5 \
  --source-sha256 4cfff84764d8f13b9fafd8f4aeef6fcd771c87e8f4eb43e347befa050b2e6526 \
  --quantity /dmft_output/G_iw --quantity /dmft_output/G0-1 \
  --tail-config configs/svo_reference.example.yaml \
  --tail-window 257:512 --tail-window 513:768 --tail-window 769:1025 \
  --atol 1e-10 --rtol 1e-8 \
  --output reports/local/svo_normalization_moments.json
```

On unsupported reference conventions the inventory and
available tail fits are retained, the projector comparison is unavailable, and
the command exits with an error. Do not relax the contract or fix source data.
The returned inventory did not establish independent Sigma-moment evidence;
that comparison is closed as unavailable from this inspection. The original
interpretation rules remain relevant for reproduction: if fits drift or disagree
with the conditional expectation,
retain that discrepancy and stop automatic normalization/occupation use. Stable
agreement closes this conditional normalization check; it does not establish
convergence, global causality, spectral accuracy or the missing producer record.
The user executed this run on Ubuntu and returned its scalar report. The
[evidence snapshot](../reports/material_reference/validation_closeout.json)
preserves it unchanged in content with provenance hashes. The current review
did not rerun the raw calculation. Degree 2 and 3 fits share real-part powers
0 and 2: equal M0 values do not independently validate truncation order. The
current command explicitly reports that limitation without changing the fits.

### Completed bounded check: stored Matsubara matrix consistency

The v0.1.0 follow-up has already inspected input hypotheses and CVO iteration
behavior. Do not repeat candidate searches, fit offsets, average spin/iterations,
or reinterpret the last stored value as converged. The two user-reported CVO
late-iteration sequences provide evidence against stable fixed-point convergence
in those inspected segments; this does not classify every other run.

This completed check asked: **does the already nominated SVO reference violate
necessary matrix conditions anywhere on its stored Matsubara mesh, including
outside the 64-point ML window?** This audit covers one nominated run of one
physical condition; runs, frequencies and blocks do not add independent physical
states. The baseline is
the existing selected-window sign check. A clean result only removes these
specific objections; a discrepancy changes whether the reference is usable
under the assumed conventions. It cannot establish DFT-input semantics.

`python -m dmft_data.matsubara_checks` reuses the complex HDF5 decoder and mesh
association, with an explicit full-mesh reader mode. No TRIQS installation,
training, ED calculation, new adapter, or DMFT loop is needed. It checks:

- `sign(omega) * (F - F.conj().T)/(2i)` is negative semidefinite at each stored
  nonzero imaginary frequency, within the declared numerical tolerance. This
  uses matrix eigenvalues, not the signs of individual off-diagonal entries or
  just the trace. Under the conventional fermionic Green/self-energy definition
  it is a necessary pointwise condition, not a causal-interpolation certificate.
- `F(-iw) = F(iw).conj().T` on actual stored pairs. Positive-only storage is
  `not_assessed`; partial coverage is reported explicitly. The producer may have
  imposed this symmetry, so agreement is not independent solver validation.
- Optional consistency with `omega_n=(2n+1)*pi/beta`, preserving missing points
  rather than filling them. When meshes are reconstructed from beta metadata,
  this is a construction consistency check, not independent verification of beta.

The matrix sign test follows the spectral representation and positive
semidefinite matrix measure; see the [TRIQS MaxEnt mathematical conventions](https://triqs.github.io/maxent/unstable/basicnotions/mathematics.html)
and [Huang, Gull and Lin, matrix Green-function continuation](https://arxiv.org/abs/2210.04187).
The Hermitian constant term of a conventional self-energy drops out of its
anti-Hermitian part. A finite-window mean is not used to estimate that constant.

The reader retains block labels and matrix elements. It requires common meshes
and equal square block sizes; unsupported schemas and ambiguous frequency axes
are explicit errors, not silently skipped data. The present six scalar blocks
remain six labels: this does not verify a six-orbital basis, missing inter-block
elements, paramagnetism, or orbital degeneracy. No symmetrization is performed.

#### Reproduction commands: one nominated SVO file

These commands document the completed run; no repeat execution is requested.
The source hash is
the existing SVO pilot nomination, not a newly chosen favorable run. If the hash
differs, stop and resolve file identity; do not simply replace the expected hash.

```bash
cd ~/projects/dmft-self-energy
conda activate physai
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
source_file=data/raw/hdf5/SVO/svo_beta40_nwarmup100000.h5
source_hash=4cfff84764d8f13b9fafd8f4aeef6fcd771c87e8f4eb43e347befa050b2e6526

python -m dmft_data.matsubara_checks \
  --source "$source_file" --source-sha256 "$source_hash" \
  --quantity /dmft_output/G0-1 --quantity /dmft_output/G_iw \
  --beta 40 --atol 1e-10 --rtol 1e-8 \
  --output reports/local/svo_matsubara_green.json

python -m dmft_data.matsubara_checks \
  --source "$source_file" --source-sha256 "$source_hash" \
  --quantity /dmft_output/Sigma_iw \
  --beta 40 --atol 1e-10 --rtol 1e-8 \
  --output reports/local/svo_matsubara_sigma.json
```

These absolute tolerances are numerical screening choices in each quantity's
native units (Green and Sigma have different dimensions), not accepted QMC noise
levels or DMFT convergence criteria. No eV conversion is assumed. Sign thresholds
are `atol + rtol * max(abs(eigenvalues))` at each frequency; symmetry uses the
Frobenius residual with `atol + rtol * max(norm(F+), norm(F-))`. Mesh tolerances
are recorded separately. Maxima, violation counts and worst-excess frequencies
are retained for interpretation without changing thresholds to hide discrepancies.

Reports contain source basename/hash, internal HDF5 paths, software versions,
mesh reconstruction metadata, coverage and per-block results, without raw arrays
or absolute source paths. Read errors are saved and give CLI exit code 2. Exit
code 0 means the diagnostics were produced, **not** that the physical conditions
passed. Existing reports cannot be overwritten. Inspect both JSON files before
sharing. The user-returned sign/pairing results are summarized above; they do not
promote the unverified physical definitions.

The completed audit used these stopping rules for the nominated file and quantities:

- On a read/mesh error, resolve the specific extraction mismatch before scoring
  physical conditions. Do not scan for another file that happens to pass.
- On a condition violation, distinguish format/convention problems from numerical
  or solver uncertainty; the tolerance is not a statistical error model. Preserve
  the observation, without repairing the source or diagnosing a mixing cause.
- On `within_tolerance`, close this bounded check. Keep input semantics, basis,
  moments, statistical uncertainty, convergence and real-axis spectra unresolved
  where their required evidence is absent. Do not automatically audit all runs.

High-frequency moment tests remain separate: normalization needs the correct
basis/metric, and Sigma moments require reviewed interaction/density information.
The existing conditional Dyson/material-reference code remains available but
does not acquire stronger physical status from these new checks. Track B's
closed candidate comparison and synthetic lattice scope are unchanged.

### Deferred external data discovery

External database/adapter work is paused. The
[2026-12-03 discovery catalog](../reports/public_data/discovery_20261203.json)
preserves 20 source leads, publication links, inspected metadata and remaining
questions from the earlier source search; it is not a validated dataset or an
eligibility registry. Its `priority_*` values are discovery priorities only.
No HDF5 numerical payload or fixed-point validation is implied by these entries.

If resumed, begin with related vanadate/perovskite references: ADGA SrVO3 has
one-particle DMFT input plus a lattice Hamiltonian candidate; ana_cont SrVO3
offers a self-energy/error/moment reference but a matched lattice input is not
established; the Rutgers SVO example uses different interaction/DC settings;
the CaVO3/LuNiO3 archive contains several structures/workflows requiring explicit
condition matching. Later material families are retained in the catalog only.
Materials Project/OQMD DFT entries do not supply matched converged DMFT targets
and cannot repair the current source's input semantics by chemical formula alone.

Any future adapter must preserve source conventions and complex blocks, verify
units/basis/U/J/beta/mu/DC and the available convergence evidence, and keep
different conditions separate. One compatible reference is pipeline validation,
not a training corpus. No external adapter is implemented in this change.

Confirm native units before converting Sigma or omega to meV. Define the error
budget for an observable, not by copying DFT SCF total-energy tolerances. For a
proposed sensitivity study, perturb static and frequency-dependent Sigma terms
separately at several declared scales (for example 1, 5 and 10 meV after unit
review), recompute the chosen observable using identical H0/DC conventions,
and compare to reference uncertainty. These are exploratory perturbation scales,
not community acceptance thresholds. Preserve fixed filling or explicitly record
when mu is held fixed; these are different experiments.

For beta=40 in reciprocal-eV units, the first positive Matsubara point is about
0.0785 eV and the 64th is about 9.975 eV. The global norm mixes low and high
energy behavior. Compare the same physical windows across temperature studies,
record endpoints, avoid interpolation unless independently tested, and do not
interpret a finite-temperature first-point estimate as a zero-temperature
derivative. Orbital shifts relative to other bands are not automatically removed
by a chemical-potential adjustment.

For moment tests, request stored Sigma_Hartree/Sigma_moments and the interaction
and density-matrix conventions used to generate them. A tail fit without moments
is an estimate requiring window/order stability checks, not an independent
certificate. None of these quantities is fabricated when absent.

## Figure specification

Plots use local Matplotlib settings (no global style mutation), physical omega
axes, explicit units, consistent fonts, panel labels and separate draft captions.
Preview PNGs use 300 dpi; companion PDFs retain vector lines/text. An accessible
palette is paired with dashed lines or marker shapes where appropriate. Confirm
grayscale readability and labels at intended column width before submission.
These are journal-style starting points, not a guarantee of a journal's current
submission compliance.

- Prediction overview: original Re/Im curves and signed errors, with no oracle
  centering. A block-resolved companion separates blocks that overlap in the
  overview; metrics still include all matrix elements.
- Iteration trajectories: one block per row, Re/Im columns, numeric iteration
  colorbar and black dashed final array. No spin/orbital averaging. For matrix
  blocks all diagonal elements are displayed; off-diagonal numerical errors are
  not represented by these diagonal plots.
- Adjacent changes: separate constant-real, varying-real and imaginary curves;
  block-wise complex changes alongside them. Linear axes preserve zero changes.
  Numbers refer to previous **stored** iterations; missing iterations are never
  filled. A future log view must disclose handling of zeros explicitly.

Draft `.caption.md` files describe the panel meaning, window/units where
available, and descriptive scope. Use them with the source config, data hashes,
block CSV and diagnostic JSON. Do not add standard-error shading based on the
three deterministic nearest-neighbor seeds or correlated channel replicas.
Do not tune on the previously inspected BVO test group and present that group
again as untouched final validation.

## Source references

- [APS guidance on color and grayscale figures](https://journals.aps.org/authors/guide-acceptable-color-online-figures-h24): distinguish curves beyond color alone.
- [APS author style guide](https://res.cloudinary.com/apsphysics/image/upload/APS_Journals_Style_Guide_Authors022326_guzwhx.pdf): panel labels, captions and accessible figure design.
- [solid_dmft output observables](https://triqs.github.io/solid_dmft/3.3.x/input_output/DMFT_output/results.html): an example of occupancy, mu, energy and iteration-change records. This is a separate application; its `DMFT_results` schema is not established for the source files.
- [CTHYB moments](https://triqs.github.io/cthyb/latest/guide/high_freq_moments.html): density/interactions and stored self-energy moments.
- [VASP EDIFF](https://vasp.at/wiki/index.php/EDIFF): SCF energy stopping criterion, distinct from self-energy approximation error.
