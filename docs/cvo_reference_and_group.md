# CVO reference propagation and run/group discrepancy

## Saved Ubuntu results checked on 2026-12-02

Actual `reports/local/cvo_validation_v2` outputs were found on WSL. This updates
the PR58 implementation-time statement below. Reference artifact hashes and group
NPZ/CSV hashes were checked. The reference lattice reconstruction and group error
identities were recomputed from saved arrays and agreed with saved outputs.
No training, checkpoint inference, raw-array transfer or model selection occurred.
The scalar record is [saved_result_check.json](../reports/input_provenance/saved_result_check.json).

The nominated input differs from its six-run mean by only 3.8969e-17 RMS.
Prediction shifts are zero for mean/nearest and below 7.65e-17 for PCA4/PCA6.
The run target differs from its group mean by 0.127793744 RMS. Thus this specific
run/group discrepancy is explained by the target shift and its signed cross
term with the group error, with negligible input-induced prediction shift.
For nearest, `0.107255002^2 = 0.052945028^2 + 0.127793744^2 - 0.007630782`
up to rounding. The unrounded MSE identity residual is 8.67e-19. This does not
identify the target spread as solver noise, nonconvergence or a physical change.

The conditional reference G RMS is **0.035040249**, and its first-eight RMS is
**0.097223429** across six diagonal channels. The eight physical conventions
remain assumed. This residual is substantial relative to model propagation
errors; it cannot certify the archive conventions or support a material-DOS claim.

| Candidate | Single-run Sigma RMS | Propagated G RMS | Total G RMS |
|---|---:|---:|---:|
| Mean | 0.140096430 | 0.113873550 | 0.114215035 |
| Nearest | 0.107255002 | 0.042611473 | 0.049553721 |
| PCA4 | 0.107245422 | 0.024759866 | 0.047263474 |
| PCA6 | 0.107249802 | 0.024663729 | 0.047179956 |

These are native-unit values. Propagation columns were aggregated from the
checksum-verified existing CSV using root-mean-square across equally sized
channels; the model lattice predictions were not regenerated in this check.
PCA propagates less G error than nearest under this conditional CVO embedding,
unlike the SVO training-run example. Neither pattern establishes generalization.

## Original protocol and user-reported results

Question: does the nominated validation run's Sigma error propagate strongly
to G, and why does its Sigma error differ from the original group-mean score?
Keep mean, nearest, PCA4 and requested PCA8 (actual six in this experiment),
seed 0, the original training/preprocessing and split. No fitting or selection.

The user reported PR57 inspection and inference on 2026-11-30:

| Candidate | Single-run Sigma RMS | Original group-mean Sigma RMS |
|---|---|---|
| Mean | 0.14009643 | 0.11749972 |
| Nearest | 0.10725500 | 0.05294503 |
| PCA4 | 0.10724542 | 0.06541393 |
| PCA6 | 0.10724980 | 0.06540085 |

These are user-reported results, not independently recomputed here. Nearest
outperforms PCA on the original group-level task; nearly equal single-run RMS
does not establish equal predicted curves. Neither result establishes broad
material generalization. CVO identity and convergence remain unresolved.

## Explicit conditional reference

`configs/cvo_reference.example.yaml` is scoped to
`CVO/CVO_beta40_nwarmup100000.h5` and its inventory SHA256. User-reported fields
show SP=SO=0, one three-orbital shell, ten k points, padded five-band hopping,
matching projectors, enabled rotations/symmetry, scalar solver blocks, and
matching finite 64-point Sigma/G meshes. The stored mu is 0.05657570492737531;
the adapter reads it and the stored DC matrices directly, without fitting.

This supports an attempted reconstruction, not verified physical conventions.
The suffix-to-orbital map and already-eV scale factors are explicit hypotheses;
`energy_unit=13.605698` alone does not determine archive conversions. All eight
contract entries remain assumed. `--exploratory` is required. Active bands,
weights, rotation unitarity/time reversal and symmetry orbit details are checked
by the existing adapter at execution. Unsupported layouts fail rather than
being repaired. Do not optimize mu, DC, units or orbital permutations to reduce
the reference residual. The reference figure now uses a material-neutral title.

## Group diagnostic

`material_prediction_view --group-diagnostic` requires validation membership for
every member of the nominated group. It uses the existing arithmetic mean of
prepared features and targets (including the nominated run), consistent with
the original experiment. Each member's grid and task metadata must agree.
Only the checkpoint's trained preprocessing is used. The code computes
`f(mean input)`, which generally differs from `mean(f(each input))`.
Group means are used only in this Sigma diagnostic. Lattice reconstruction
continues to use the nominated run's own H/P, Sigma, mu and DC.

With run input/target x,y and group means xbar,ybar:

```
f(x) - y = [f(xbar) - ybar] + [f(x) - f(xbar)] - [y - ybar]
           group_error       prediction_shift  negative_target_shift
```

The diagnostic saves these complex terms and full/first-eight RMS values.
It also records the three signed cross terms `2 Re mean(conj(a) b)` so their
sum with the three squared RMS values reproduces single-run MSE. RMS values
alone are not additive. A near-zero `mse_identity_residual` checks this algebra,
not physical validity. The recomputed group RMSE must match that candidate's
saved seed/group validation score; otherwise execution stops.

The summary records native input deviation, input-feature deviation measured
using the training scaler, and within-group target spread. They are descriptive
quantities, not evidence of solver noise, convergence or independent states.
Input and Sigma units differ. The comparison does not attribute spread to any
particular physical or numerical cause. Extra group-member raw archives are
not reread; their source hashes come from the verified prepared manifest.

## Ubuntu after merge

Use new output directories; the previous `cvo_validation_v1` remains available.
These commands do not retrain. Sigma/group outputs are produced before attempting
the lattice reconstruction, so they remain useful if its layout is unsupported.

```bash
conda activate physai
cd ~/projects/dmft-self-energy
git switch main
git pull --ff-only
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export CVO_PILOT=reports/local/cvo_validation_v2

(
  set -e
  predictions=()
  for candidate in 0 1 2 3; do
    output="$CVO_PILOT/candidate_${candidate}_seed_0"
    python -m dmft_data.material_prediction_view \
      --prepared data/processed/learning/exploratory_v1 \
      --experiment reports/local/experiments/exploratory_v1 \
      --source CVO/CVO_beta40_nwarmup100000.h5 \
      --raw-file data/raw/hdf5/CVO/CVO_beta40_nwarmup100000.h5 \
      --require-split validation --candidate "$candidate" --seed 0 \
      --group-diagnostic --output "$output"
    predictions+=("$output")
  done
  python -m dmft_data.material_reference \
    --source data/raw/hdf5/CVO/CVO_beta40_nwarmup100000.h5 \
    --config configs/cvo_reference.example.yaml \
    --exploratory --output "$CVO_PILOT/reference"
  python -m dmft_data.material_pilot \
    --reference "$CVO_PILOT/reference" --predictions "${predictions[@]}" \
    --oracle-ablation --output "$CVO_PILOT/comparison"
)
```

Print compact results (no image viewer required):

```bash
python - <<'PY'
import json, os
from pathlib import Path
import numpy as np
import pandas as pd
root = Path(os.environ['CVO_PILOT'])
for c in (0, 1, 2, 3):
    folder = root / f'candidate_{c}_seed_0'
    s = json.loads((folder / 'summary.json').read_text())
    print('\nCandidate', c, s['model'], 'group diagnostic:')
    print(pd.read_csv(folder / 'group_diagnostic.csv').to_string(index=False))
    d = s['group_diagnostic']
    for key in ('run_count', 'recorded_group_rmse',
                'selected_input_minus_group_rms_native',
                'selected_feature_minus_group_rms_training_scaled',
                'within_group_target_spread_rms_native'):
        print(key, d[key])
print('\nReference reconstruction:')
print(pd.read_csv(root / 'reference/comparison.csv').to_string(index=False))
df = pd.read_csv(root / 'comparison/comparison.csv')
cols = ['sigma_rms', 'propagated_g_rms', 'propagated_g_first_8_rms',
        'reference_residual_g_rms', 'total_g_rms']
print('\nLattice propagation (channel RMS, not independent samples):')
print(df.groupby(['candidate', 'case'])[cols].agg(
    lambda x: np.sqrt(np.mean(np.square(x)))).to_string())
PY
```

Interpret the reference residual first, then propagated G and its low-frequency
window. Use signed diagnostic cross terms to explain amplification/cancellation
of Sigma errors. A large target deviation with small prediction shift suggests
the single-run target differs substantially from the group task; it does not
identify noise. A large prediction shift points to input sensitivity worth
investigating. Neither finding licenses changing the group definition or tuning
on the inspected validation data without a separately declared new study.

At the PR58 implementation session the actual WSL outputs had not been reviewed.
The 2026-12-02 saved-result check above supersedes that execution-status gap.
Synthetic tests still do not validate the material assumptions.
