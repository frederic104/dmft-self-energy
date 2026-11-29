# Current-data material pilot: prediction interface and controlled comparisons

Question: for an existing material run, how much of the local Matsubara G
disagreement is introduced by the saved Sigma predictor, above the reference
reconstruction residual? Compare existing mean/nearest/PCA+Ridge/MLP checkpoints
on identical inputs and lattice conventions. The next decision is whether the
current representation warrants more matched DMFT data in a defined domain.
Acquiring PBE data, training a broad surrogate and reopening the AIM architecture
search are outside this pilot.

## Domain and independent units

The operational domain is the existing prepared Track A collection and its
recorded candidate material/beta groups, restricted to compatible scalar solver
blocks and the one-shell, non-SOC reference adapter. This is a **schema-matched
pilot domain**, not yet a verified chemical family. Common block labels do not
establish a common orbital gauge. Preserve original material labels, including
the unresolved CVO identity; do not silently identify CVO as CaVO3.

The first integrated case is the nominated SVO beta40, nwarmup100000 archive
from PR55. It is a training-group single-run diagnostic. The existing experiment
has nine provisional material/beta groups (seven training, CVO validation and
BVO test); these are not nine independently verified converged physical states.
Its group-averaged training features differ from single-run inference inputs.
Warmup replicas, orbitals, spins and seeds must never increase the state count.
The existing inspected test remains exploratory.

Other existing material runs can use the same prediction exporter. Lattice
comparison additionally requires their own source-specific reference config,
matching H/P, mu/DC, basis and exact target. Do not reuse the SVO source hash or
assumed orbital map for another material. Until those adapters are checked,
their saved Sigma comparisons are available but their lattice propagation is
unsupported, not zero-error. No missing lattice result is silently pooled.

## Interface

1. `material_prediction_view.visualize(..., candidate=None)` reuses one trusted
   checkpoint without fitting; the default remains the original validation
   winner. `--candidate` selects another existing candidate by recorded index.
   It now exports `prediction.npz`: complex `predicted` and prepared `reference`
   with shape `(block, 1, 1, frequency)`, exact `mesh` and `target_blocks`.
   `summary.json` records source/target, prepared/checkpoint hashes, original
   split, candidate, seed, actual latent dimension and training-group count.
   Checkpoint/layout hashes observed now are not authenticated training hashes.
2. `material_pilot.align_prediction` checks hashes, source and target identity,
   exact grid, complete named block map and equality of prepared/reference Sigma.
   It applies only the explicit reference config's unit factors and block map.
   No interpolation, truncation, fitted shift or spin averaging is allowed.
3. `material_pilot.run` uses `material_reference.reconstruct` with fixed H/P,
   mu/DC, local rotations and symmetry. It checks the saved reference G against
   the current kernel and compares all candidates from the same experiment,
   prepared data, run and split. Duplicate candidate/seed inputs are rejected.

Keep raw HDF5, prepared arrays, complex exports and checkpoints on WSL. Share
only reviewed CSV/JSON/PNG summaries. All output directories must be new.

## Comparisons and ablations

The CSV contains separate per-spin/orbital RMS and first-eight-frequency RMS:

| Metric prefix | Difference | Interpretation |
|---|---|---|
| `sigma` | predicted Sigma - stored Sigma | Prediction error under declared target convention |
| `propagated_g` | G(predicted Sigma) - G(stored Sigma) | Prediction propagation in the same fixed lattice |
| `reference_residual_g` | G(stored Sigma) - stored G | Reference reconstruction residual, independent of candidate |
| `total_g` | G(predicted Sigma) - stored G | Total disagreement; not solely model error |

Only stored diagonal channels are scored. The plot shows frequency-resolved
RMS across those channels; these channels are not statistical replicates.
The first-eight metric is a finite low-frequency window, not an extracted
quasiparticle weight or Fermi-liquid certification. Absolute units inherit the
reference's declared eV convention and its unresolved status.

Compare the original six candidates with seed 0 for the first diagnostic;
additional existing seeds 1 and 2 can describe optimizer variation if needed.
Do not select or retune a model on SVO's training-group diagnostic. Mean and
nearest are baselines, not architecture ablations. PCA dimension comparisons
only count as distinct representation capacities when **actual** dimensions
differ. With seven training groups, requested PCA8 and PCA16 are both capped
at six, so they cannot demonstrate an 8-versus-16 capacity effect. There is no
new causal-decoder training ablation in this change.

`--oracle-ablation` additionally computes:

- `real_error_only`: predicted real Sigma + reference imaginary Sigma.
- `imag_error_only`: reference real Sigma + predicted imaginary Sigma.

These substitutions diagnose sensitivity and use unavailable-at-inference truth;
they are not deployable corrections or causal-decoder ablations. They need not
define a consistent analytic causal function. The scalar positive-imaginary
count is only a necessary Matsubara sign diagnostic. The saved
`nonadditive_delta_g = G(full) - G(real-only) - G(imag-only) + G(reference)`
retains nonlinear interaction; RMS magnitudes must not be added as an error
budget. The complex array identity is additive, the RMS values are not.

## Ubuntu execution after merge

Use the existing environment and previously generated PR55 reference directory.
The commands below use its documented `svo_reference_conditional_v1` name;
set `reference` to your actual output directory if different. Do not rerun
training. A missing source/checkpoint, incompatible layout or mismatch must be
resolved explicitly, never substituted with another warmup run.

```bash
conda activate physai
cd ~/projects/dmft-self-energy
git switch main
git pull --ff-only
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg

reference=reports/local/svo_reference_conditional_v1
pilot=reports/local/svo_pilot_v1
predictions=()
for candidate in 0 1 2 3 4 5; do
  output="$pilot/candidate_${candidate}_seed_0"
  python -m dmft_data.material_prediction_view \
    --prepared data/processed/learning/exploratory_v1 \
    --experiment reports/local/experiments/exploratory_v1 \
    --source SVO/svo_beta40_nwarmup100000.h5 \
    --raw-file data/raw/hdf5/SVO/svo_beta40_nwarmup100000.h5 \
    --candidate "$candidate" --seed 0 --output "$output" || break
  predictions+=("$output")
done
# Require every prespecified candidate; never silently compare a partial list.
if [ "${#predictions[@]}" -eq 6 ]; then
  python -m dmft_data.material_pilot \
    --reference "$reference" --predictions "${predictions[@]}" \
    --oracle-ablation --output "$pilot/comparison"
fi
```

Read `comparison/comparison.csv`, `comparison.png`, and `summary.json`.
No `xdg-open` is needed; use the editor's image preview for the PNG. Existing
prediction-view directories predating the complex export need a new export
directory; their PNGs alone are insufficient. Check that the six candidate
specifications in the local `metrics.json` match the declared comparison.

The implementation was tested locally on synthetic archives and saved synthetic
baseline checkpoints. The actual Ubuntu SVO checkpoint inference has **not**
been executed in that implementation session. The user subsequently ran it on
Ubuntu; see [material_validation.md](material_validation.md) for the reported
results and next validation protocol.

## Decision after the pilot

- If exact source/grid/target matching fails, resolve the interface discrepancy
  before interpreting any model score.
- If reference residual dominates total G disagreement, investigate the
  reference contract before attributing it to the predictor. Inspect propagated
  G independently because cancellation can make total error look smaller.
- If a complex model offers no consistent benefit over simple baselines on
  existing validation groups, do not expand architecture complexity. A good SVO
  training-run result alone cannot establish that benefit.
- If held-out-group Sigma results and compatible lattice diagnostics support
  proceeding, define the next DMFT collection around the observed failure axis:
  material chemistry, beta, filling, U/J or bandwidth. Require matched DFT
  subspace/projectors, recorded interactions, mu/DC, solver and convergence
  evidence; choose fresh independent states before final evaluation.

No universal pass threshold is invented here: normalize errors to each target's
scale and choose property tolerances for the intended research question before
a fresh evaluation. PBE availability can be addressed at that collection stage;
PBE data alone do not supply paired DMFT labels or a matching correlated basis.
The current fixed-mu diagnostic has no density adjustment or DMFT feedback and
does not validate material real-frequency DOS or universal surrogate accuracy.
