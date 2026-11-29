# Self-energy error propagation through a synthetic lattice

Question: how does a complex Sigma error affect DOS and A(k,w) under the same
embedding? The reference is the lattice resolvent evaluated with ED Sigma, not
an exact interacting lattice solution. The comparison unit is a complete AIM
parameter tuple. This exploratory postprocessing can reveal spectral failure
modes of the existing causal candidate; it does not reopen model selection or
establish a compact representation's advantage over PCA/grid baselines.

## Calculation and energy conventions

Reuse `ed.green_z` (full complex Lehmann Green function), analytic
`noninteracting_green_z`, `ed_properties.dyson_green`, `PoleBaseline.predict_z`,
the existing trapezoid integration helper, and `lattice.process`.
`ed.self_energy_z` extends the existing Matsubara Dyson interface to complex z.
`ed_spectra` now saves `z`, `g0_z`, `reference_green_z`, `reference_sigma_z`, and
each successful `seed_*_sigma_z` array together with parameters and source row
indices. It computes Sigma=1/G0-1/G using complex G, never from spectrum alone.
Old spectra-only NPZ exports are rejected with instructions to rerun ED and
checkpoint inference. No fitting or new analytic continuation is performed.

For every reference/prediction pair use H(k)=-2cos(k), hopping=1 model unit,
P=1, mu=0, DC=0, and the same energy grid and positive eta. The BZ uses uniform
weights on [-pi,pi), whereas the declared path has 121 points on [-pi,pi].
One spin block is reported; there is no implicit factor of two. The AIM uses
U*n_up*n_down (not a particle-hole shifted interaction), and its supplied Sigma
includes the static term. There is no DFT double counting in this construction,
so no Hartree subtraction or borrowed DC=0.4. AIM epsilon_d is part of the
reference state, not added to H(k). Both energy axes are relative to mu=0;
nonzero AIM mu is rejected by this deliberately narrow adapter.

This inserts a finite-bath AIM Sigma into an arbitrarily chosen chain. It does
not impose Gimp=Gloc, update a bath, or find the chain's self-consistent DMFT
solution. The inverse is taken at each k before BZ averaging, consistent with
the [DFTTools formulation](https://triqs.github.io/dft_tools/latest/basicnotions/dft_dmft.html).
The [DFTTools analysis documentation](https://triqs.github.io/dft_tools/latest/guide/analysis.html)
requires real-frequency Sigma for interacting DOS/path spectra. Therefore the
PCA/grid candidates remain explicitly unsupported on this axis, rather than
being continued without validation. These official pages were checked on
2026-11-29; no TRIQS installation or adapter is used here. The broader literature
and novelty boundaries remain in [research_integration.md](research_integration.md).

## Prespecified small experiment

The analytic controls have Sigma(z)=c+a/(z-e), with (c,a,e) equal to
(0.2,0.2,-0.8), (0.4,0.3,0.2), (0.6,0.5,1.5). All three states receive each
treatment: identity, a +0.05 static shift, a 10% residue increase, or a +0.05
pole shift. These are prescribed perturbations, not learned predictions or
asserted AIM solutions. Use [-6,6], 1921/961 energy points, eta=0.05/0.1 and
128/256 BZ points. Each eta is evaluated from the rational function anew;
energy subsampling retains both endpoints and at least four intervals per eta.

For the saved model demonstration, select source rows **0,19,39 before scoring**
from each existing reserved-scale dataset, keep all model seeds 31/32/33, and
use [-8,8], 2561/1281 energy points with the same eta/BZ/path settings. This is
three states per axis, six physical AIM tuples total. The source datasets each
contain 40 rows. The saved indices and full tuple hashes identify the subset;
`states.csv` state_index is its local position. The first selected state is
always plotted, not the most favorable state. The frozen uniform-16-pole
causal Sigma-only model is the only currently supported learned real-axis
candidate. Its existing fixed-budget fits are not asserted to be converged.

The reserved scale 1.15 is inside the training range [0.7,1.3]. These previously
inspected states are exploratory, not fresh generalization tests. Model seeds,
eta values and mesh refinements do not increase the physical sample count.

## Ubuntu reproduction

From the updated feature branch in the existing repository:

```bash
conda activate physai
cd ~/projects/dmft-self-energy
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg

# Self-contained controls; no saved dataset or checkpoint needed.
python -m dmft_data.lattice_errors \
  --output reports/local/lattice_error_fixture_v2

# Recompute only the six prescribed ED states and infer from existing models.
# Do NOT rerun ed_frozen prepare-final: that would train models.
python -m dmft_data.ed_spectra \
  --panel reports/local/final_panel_v1 \
  --output reports/local/lattice_sigma_reserved_subset_v1 \
  --state-indices 0 19 39 --points 2561 --etas 0.05 0.1

# Reuse exported full complex Sigma; no ED or checkpoint loading in this step.
python -m dmft_data.lattice_errors \
  --spectra reports/local/lattice_sigma_reserved_subset_v1 \
  --output reports/local/lattice_reserved_subset_v1
```

Choose new output directories when repeating; existing results are never
overwritten. The only needed existing inputs are `protocol.json`, `panel.joblib`,
`coupling/reserved.npz`, and `energy/reserved.npz` inside `final_panel_v1`.
Use the original trusted checkpoint environment. No original HDF5 is needed.
Omit `--state-indices` to deliberately evaluate all reserved states. A subset
cannot attach an all-state Matsubara summary via `--matsubara-result`.

`--etas`/`--points` configure only the analytic fixture; `--spectra` takes its
actual complex meshes from the exports. Use the ed_spectra options to change
eta or its dense energy grid. `--nk 128 256` and `--strides 1 2` control
postprocessing sensitivity; no silent interpolation or energy truncation occurs.
`--path-points` can separately change the path sampling; default 121 is fixed
throughout this study, not claimed to be path-converged.

## Outputs and metric definitions

- `states.csv`: every selected state/candidate/seed/eta/resolution, complex
  Sigma RMSE, low-energy RMSE for |omega|<=0.5, DOS RMSE and integral of absolute
  DOS difference, path RMSE, spectral window weights, negative counts and the
  residual of delta_G=Gpred*delta_Sigma*Gref on the scalar path.
- `aggregate.csv`: arithmetic means and maxima of those **per-state metrics**,
  separate for each seed and mesh. Mean state RMSE is not pooled RMSE or an
  ensemble prediction. State counts exclude seed and resolution repeats.
- `bundle_*.npz`: full reference/predicted Sigma, DOS, path spectra, differences,
  actual meshes and physical parameter tuples for every selected state.
- `bundle_*.png`: first-state Sigma, DOS overlays/difference, reference/predicted
  A(k,w) on the same color scale and a signed difference map, for each eta and
  model seed at the finest requested BZ resolution and first energy stride.
- `summary.json`: embedding, selection, upstream failed/unsupported statuses,
  source/data/model/protocol/output hashes, software versions and all summaries.

All occupations/filling adjustments are outside this experiment: mu is fixed
and no fixed-filling result is implied. Finite-window weights are reported as
calculated without clipping or renormalization. Positive spectral values alone
do not establish small spectral error. A clean identity residual checks the
shared embedding and algebra, not the accuracy of predicted Sigma.

Numerical tests cover the U=0 ED limit (including nonzero mu), the atomic
Sigma=1+1/z limit, zero error, an independently evaluated scalar denominator,
the nonlinear resolvent identity, window-weight loss, artifact tampering,
unsupported old exports, and the ED-export-to-lattice workflow without training.

## Executed results

Executed on 2026-11-29. The existing WSL panel was found at the documented
repository-relative path; its source files were read without modification.
ED and checkpoint inference ran in physai (Python 3.13.16, NumPy 2.5.2).
Array-only lattice evaluation ran on Windows Python 3.12.0, NumPy 2.5.5.
No training, selection, continuation or DFT calculation ran. Source hashes and
both environments are in the [committed result manifests](../reports/lattice_error_propagation/).
The source panel bundle SHA-256 is
`ded6bbce149ad0960793c49192a64f6d372bbedc17e762293854d08b8cf84979`.

Analytic controls, eta=0.05, 1921 energy points, 256 BZ points; each entry is
the mean of the three state-level RMSEs:

| Perturbation | Complex Sigma RMSE | DOS RMSE | Path A RMSE |
| --- | ---: | ---: | ---: |
| Identity | 0 | 0 | 0 |
| Static +0.05 | 0.050000 | 0.027162 | 0.246238 |
| Residue +10% | 0.076044 | 0.010038 | 0.114537 |
| Pole +0.05 | 0.482275 | 0.008968 | 0.070879 |

The ordering reverses: a larger Sigma norm need not mean a larger observable
error. This is a counterexample under the declared perturbations, not a general
ranking of learned representations. Near a Sigma pole, the reference Green
function can suppress its effect; the exact product Gpred*delta_Sigma*Gref,
rather than Sigma error alone, determines propagation.

![Prespecified analytic pole shift](../reports/lattice_error_propagation/analytic_pole_shift.png)

Frozen causal model, 2561 energy points, 256 BZ points and 121 path points.
Each row first averages three state-level RMSEs within each seed and then
averages seeds 31/32/33. Seeds describe the same states, not nine samples:

| Axis | eta | Complex Sigma RMSE | Low-energy Sigma RMSE | DOS RMSE | Path A RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| coupling | 0.05 | 1.077987 | 0.727644 | 0.079832 | 0.314248 |
| energy | 0.05 | 1.241297 | 1.117750 | 0.075046 | 0.295325 |
| coupling | 0.10 | 0.682383 | 0.408036 | 0.054206 | 0.172473 |
| energy | 0.10 | 0.761798 | 0.574761 | 0.050358 | 0.159431 |

All reference/predicted negative DOS and path counts are zero at tolerance
1e-10. Reference mean window weights are about 0.99577 (eta=0.05) and 0.99154
(eta=0.1); predicted weights are close but not forced to agree. Nevertheless,
the representative spectrum has misplaced/missing peaks and path features.
Scalar causality and approximately correct integrated weight are insufficient
for spectral accuracy in this candidate. Larger eta smooths away structure
and reduces these errors; it does not demonstrate a more accurate predictor.

![First selected coupling state, seed 31, eta 0.05](../reports/lattice_error_propagation/causal_coupling.png)

At fixed eta and seed, changing 128 to 256 BZ points changes the mean DOS RMSE
by at most 2.76e-6 for the learned candidate. Changing 1281 to 2561 energy points
changes mean DOS/path RMSE by at most 1.56e-5/6.20e-5. These two-resolution
checks are much smaller than the reported errors; they are not a proof of
continuum convergence. The analytic controls' corresponding maximum DOS
changes are 2.00e-4 (BZ) and 7.07e-6 (energy); path change is 6.41e-5 (energy).
Path results do not depend on the separate BZ quadrature. The maximum scalar
Dyson identity residual is 7.59e-15 for the learned experiment (9.81e-15 for
the analytic controls).

Artifacts contain 32 analytic aggregate rows/96 state-treatment rows and
48 learned aggregate rows/144 state-seed-mesh rows. They represent three
analytic states and six AIM states, respectively. The complex export has
12 successful causal comparisons and 24 explicitly unsupported PCA/grid rows,
with no failed causal inference. Shared CSV/JSON/representative figures contain
no personal source roots, raw HDF5, checkpoint binaries or large spectral NPZs.
Full arrays and all representative figures remain in the local run directories.

Validation: 125 repository tests passed before the subset option; all six
affected export/lattice tests passed after adding subset/provenance guards.
Ruff and `git diff --check` passed. The original lattice kernel tests already
cover matrix projection, gauge covariance and a Schur-complement reference.

Decision: retain the current causal model as a diagnostic control, consistent
with the closed Track B assessment. This run establishes executable matched
error propagation and identifies spectral shortcomings; it does not compare
causal against PCA/grid on the real axis, demonstrate latent superiority,
establish fresh generalization, or validate any real-material DOS. A future
continuation comparison needs its own matched ED protocol; Track A basis,
G0 meaning and DMFT convergence remain unresolved.
