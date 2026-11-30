# Existing validation run: freeze the comparison before model improvement

The user has now completed this probe and Sigma export. Follow
[the CVO reference/group diagnostic](cvo_reference_and_group.md) for the next
conditional reconstruction and the original run/group discrepancy analysis.

Question: does the Sigma-to-G behavior seen on SVO persist on the existing
validation material? Keep the existing models and preprocessing fixed. The
next decision is whether a representation advantage survives outside the
training groups, and which additional matched DMFT states would resolve the
remaining uncertainty. No swarm search or hyperparameter optimization is part
of this step.

## SVO result received from the user

On 2026-11-30 the user reported successful PR56 execution on
`SVO/svo_beta40_nwarmup100000.h5`, seed 0, 64 positive frequencies. These numbers
are transcribed from the terminal output, not independently recomputed from
the user's arrays. The source remains a training-group single-run diagnostic.

| Candidate | Actual dimension | Sigma RMS | Propagated G RMS | Total G RMS |
|---|---|---|---|---|
| Mean | none | 0.124663 | 0.139630 | 0.139378 |
| Nearest | none | 0.00396122 | 0.000693731 | 0.00106913 |
| PCA requested 4 | 4 | 0.00390025 | 0.000964710 | 0.000676471 |
| PCA requested 8 | 6 | 0.00389819 | 0.000888062 | 0.000603525 |
| PCA requested 16 | 6 | 0.00389819 | 0.000888062 | 0.000603525 |
| MLP | none | 0.00568256 | 0.00158859 | 0.00189103 |

The reference residual G RMS was 0.000424435 for every row. PCA has a smaller
total disagreement with stored G but a larger propagated error than nearest;
partial cancellation with the reference residual affects that ranking. The
real-component diagnostic perturbed G more than the imaginary-component
diagnostic for nearest and PCA. These are sensitivities at fixed H/P, mu/DC,
not evidence for a particular Hartree correction or a transferable model gain.

## Prespecified next case

Use `CVO/CVO_beta40_nwarmup100000.h5`, the first nominated CVO run in the
existing inventory, before inspecting its new single-run predictions. The
committed inventory records SHA256
`a925cbd02e05180f46a08d0e21580f9271bf32823aceb2c9367d2028553b3001`.
Its old inspection contains no quantity or lattice details. The local prepared
manifest must match the actual file; a mismatch stops the probe.

Preserve the raw CVO label: CaVO3 versus CrVO3 remains unresolved. The existing
CVO/beta40 group is validation, not a fresh independent final test. The probe
checks that all its recorded replicas stay outside train and test. A single
warmup run is a diagnostic; the previously recorded group-mean validation
metrics remain the baseline for group-level comparisons.

Freeze candidates 0, 1, 2, 3 (mean, nearest, PCA4, requested PCA8), seed 0.
Candidate 4 duplicated actual PCA6 on SVO; candidate 5 is deferred to keep this
first propagation comparison small. Neither omission is a validation-set
selection result. Retain all original group-level candidate scores in the
probe report. Do not retune, fit preprocessing, select a different warmup run
because it scores better, or use BVO to make development decisions.

## Ubuntu: inspect the nominated run and export validation Sigma

After merging this change, use the existing `physai` environment:

```bash
conda activate physai
cd ~/projects/dmft-self-energy
git switch main
git pull --ff-only
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg

python -m dmft_data.material_validation_probe \
  --prepared data/processed/learning/exploratory_v1 \
  --experiment reports/local/experiments/exploratory_v1 \
  --source CVO/CVO_beta40_nwarmup100000.h5 \
  --raw-file data/raw/hdf5/CVO/CVO_beta40_nwarmup100000.h5 \
  --output reports/local/cvo_validation_v1/probe.json
```

Inspect `probe.json`: the `fields`, `quantities`, and `errors` sections show
what actually exists at the proposed paths. `inspection_only` means the
inspection completed; it is not a validation pass. Missing G_iw is retained as
an error and missing proposed DFT/DC fields as `present: false`. Missing
rotation/symmetry paths can be legitimate if those operations are disabled.
Presence alone does not establish adapter compatibility. The probe neither
copies the SVO contract nor guesses units, orbital mapping or convergence.

Once source membership and target compatibility are confirmed, existing Sigma
predictions can be exported independently of the lattice inspection:

```bash
(
  set -e
  for candidate in 0 1 2 3; do
    python -m dmft_data.material_prediction_view \
      --prepared data/processed/learning/exploratory_v1 \
      --experiment reports/local/experiments/exploratory_v1 \
      --source CVO/CVO_beta40_nwarmup100000.h5 \
      --raw-file data/raw/hdf5/CVO/CVO_beta40_nwarmup100000.h5 \
      --require-split validation --candidate "$candidate" --seed 0 \
      --output "reports/local/cvo_validation_v1/candidate_${candidate}_seed_0"
  done
)
```

The exporter rejects a source in train/test before loading a checkpoint when
`--require-split validation` is used. Compare each summary's native Sigma RMS,
original role, actual dimension and model specification. Keep group-mean
validation metrics and these single-run metrics distinct.

The next lattice step requires a CVO-specific explicit reference config based
on this inspection. Run the existing `material_reference` adapter to establish
its reference residual, then `material_pilot` on these four exports with the
same full/first-eight and oracle component metrics as SVO. Do not change only
the hash in the SVO YAML and treat that as a verified CVO adapter. If fields or
layout are unsupported, retain Sigma diagnostics and report lattice comparison
as unavailable; do not turn an absent result into a zero or silently skip it.

Only reviewed JSON/CSV/PNG reports need to be shared; raw/processed HDF5,
complex arrays and checkpoints stay on WSL. Actual CVO inspection/inference
has not been executed in this Windows implementation session. Existing WSL
access was previously declined and has not been retried.
