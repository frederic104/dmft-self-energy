# One-run SVO Matsubara reference reconstruction

Question: under explicitly declared archive conventions, does the existing
lattice kernel reproduce the selected stored impurity Green function using the
same archive's reference Sigma, H, P, mu and DC? This establishes a material
postprocessing boundary before any learned correction or spectral continuation.
The independent physical unit is ONE nominated run/state, not six spin/orbital
channels. A small residual is consistency evidence, not convergence certification.

## Scope and implementation

`material_reference.read_archive` reads only the declared HDF5 quantities and
the required DFTTools fields. It reuses `hdf.read_quantity` and
`read_complex_dataset` for complex decoding and actual positive Matsubara meshes.
The nominated archive has 10 weighted k points, active band counts
[5,4,4,4,4,3,3,3,3,3], one three-orbital shell, SP=SO=0, enabled local rotations,
and 48 symmetry operations. Padded bands must be excluded. The code rejects
SOC, spin-polarized DFT, multiple correlated shells, inconsistent meshes,
incomplete block maps, unsupported rotations and source hash mismatches.

`reconstruct` uses the existing `lattice_green` separately for the active bands
at each k. Sigma and DC are rotated from the declared local frame to the
projector frame: R Sigma R-dagger and R DC R-dagger. The projected G is BZ
averaged, then symmetrized, then rotated back with R-dagger G R. For a flagged
antiunitary symmetry of a Green function, the operation uses its matrix
transpose, not conjugation of its Matsubara frequency values. Atom permutations
must leave the single correlated atom in place. Stored nearly unitary matrices
are retained with tolerance 1e-6; no orthogonalization or weight normalization
is performed. The observed local-rotation unitarity residual is 6.85e-8.

These conventions were checked against the official DFTTools
[local rotation and extraction formulation](https://triqs.github.io/dft_tools/latest/_modules/triqs_dft_tools/sumk_dft.html)
and [symmetry formulation](https://triqs.github.io/dft_tools/latest/_modules/triqs_dft_tools/symmetry.html)
on 2026-11-29 (documentation identifies the 4.0.x series). This is a small
independent NumPy implementation of the selected operations, not a TRIQS
execution or independent certification of the archive's producer version.

`evaluate` compares only explicitly stored diagonal solver entries, preserving
both spins. The full reconstructed matrix is saved, but unavailable reference
off-diagonals are not scored as measured zeros. The example explicitly maps
up_0/up_1/up_2 and down_0/down_1/down_2 to local orbitals 0/1/2; it does NOT
infer this map from sorted names or verify an unknown solver basis transformation.

The exported normalized arrays plus `reconstruct` form the reusable boundary:
later supplied compatible Sigma arrays can use the same H/P, mu, DC, symmetry
and basis. No architecture, training pipeline, fitting or model selection is
introduced here. The present adapter is deliberately narrow rather than a
generic converter for arbitrary DFT archives.

## Evidence and assumptions

The example YAML is scoped to the previously inspected
`SVO/svo_beta40_nwarmup100000.h5`, hash
`4cfff84764d8f13b9fafd8f4aeef6fcd771c87e8f4eb43e347befa050b2e6526`.
It selects `/dmft_output/Sigma_iw` and `/dmft_output/G_iw`, the stored user_data
mu and DC matrices, and 64 positive Matsubara points. It assumes a common eV
scale with all numerical conversion factors equal to one. In particular the
stored `energy_unit=13.605698` is NOT automatically applied to hopping. The
stored mu is 0.024190458378013074 and diagonal DC is 1.3514590512895583.
Neither mu nor DC is fitted to reduce the residual.

The YAML `definitions` use the existing physics-review value/status/evidence
format and `physics.reviewed` predicate, not a new convergence registry. All
eight example definitions remain `assumed` with no evidence. Without
`--exploratory`, execution refuses those unverified entries. That flag means
"evaluate these explicit hypotheses", not "mark them reviewed". If producer
evidence becomes available, reconcile it with the existing per-run physics
review and cite it in a local config. Never promote status based only on the
small numerical residual; the code always leaves material/convergence validation
as `not_assessed`.

No G0-i quantity is read. A noninteracting projected G is constructed with
Sigma=DC=0 at the same mu as an algebraic control; it is not compared to an
unidentified stored G0 and is not a Weiss function. This preserves the unresolved
DFT-G0/Weiss distinction. There is no filling adjustment, density estimate,
continuation, real-frequency DOS or k-path calculation.

## Ubuntu reproduction

Use the existing physai environment and an updated feature branch. The raw
archive stays on WSL; do not copy it or normalized arrays into shared reports.

```bash
conda activate physai
cd ~/projects/dmft-self-energy
git fetch origin
git switch feature/svo-matsubara-reference
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg

python -m dmft_data.material_reference \
  --source data/raw/hdf5/SVO/svo_beta40_nwarmup100000.h5 \
  --config configs/svo_reference.example.yaml \
  --output reports/local/svo_reference_repeat \
  --exploratory
```

Choose another output name if it already exists. The initial executed output
was `reports/local/svo_reference_conditional_v1` on WSL. Outputs are:

- `normalized_input.npz`: original padded H/P with active counts, selected complex
  Sigma/G, exact selected mesh, DC/mu, rotations and symmetry arrays.
- `reference_comparison.npz`: full complex G_local, projected G before symmetry,
  constructed noninteracting G_local, stored diagonal reference and mesh.
- `comparison.csv`: per-spin/orbital complex RMS, first-eight RMS, maximum and
  mean absolute differences, and reference RMS for scale context.
- `comparison.png`: real/imaginary overlays; `summary.json`: source/config/code
  and output hashes, field paths, conversion factors, mapping and assumptions.

`conditional .../comparison.csv` is the expected terminal message for the
example. For WSL's Windows viewer use:

```bash
explorer.exe "$(wslpath -w "$PWD/reports/local/svo_reference_repeat/comparison.png")"
```

## Executed result and next decision

Executed on the actual nominated archive, Python 3.13.16 and NumPy 2.5.2, with
its source hash unchanged. No original HDF5 or normalized numeric arrays were
transferred; only the reviewed JSON/CSV/figure are
[shared here](../reports/material_reference/). Results use the declared common
unit; their native-array correspondence does not independently verify eV.

| Block | Complex G RMS difference (64 points) | First-eight RMS difference |
| --- | ---: | ---: |
| up_0 | 0.000389666 | 0.001033678 |
| up_1 | 0.000409534 | 0.001107503 |
| up_2 | 0.000367013 | 0.000959314 |
| down_0 | 0.000219518 | 0.000494826 |
| down_1 | 0.000696957 | 0.001911734 |
| down_2 | 0.000304434 | 0.000791232 |

Reference RMS is about 0.3943 across these blocks. Curves nearly overlap, while
the small differences are retained. Their origin is unresolved: solver noise,
iteration/mixing stage, block conversion and other convention details need
producer evidence. No tolerance derived from that noise is available, so there
is no statistical "pass" or convergence claim. Cubic near-degeneracy can also
hide an incorrect orbital permutation; agreement does not uniquely identify
the mapping or units. Ten k points do not establish BZ convergence.

Validation: 135 repository tests passed on Windows Python 3.12, including ten
new adapter tests for active-band truncation, complex decoding, symmetry-list
storage, nontrivial rotations and antiunitary transpose order, evidence gates,
mesh/hash/block errors and unsupported schemas. Ruff and git diff --check
passed. Executed code and shared report hashes were checked against the manifest.

![Conditional reference comparison](../reports/material_reference/comparison.png)

This is a useful advance from payload presence: the declared interpretation
now yields a numerically close lattice/impurity G comparison. Next resolve the
producer write assignments, orbital conversion and convergence/noise record
for this same run. Do not tune mu/DC or units to fit this plot. If a compatible
real-axis reference is available, reproduce it with the same conventions;
otherwise continuation remains a separately validated step.

For a later large-DFT surrogate, retain this boundary but condition the predictor
on compatible DFT features and interactions/temperature. Independent converged
DMFT states and parameter/material holdouts are still required. A single SVO
reconstruction is not a training dataset; six channels are not six samples.
A learned correction must specify its baseline and double counting explicitly;
it cannot be assumed that subtracting arbitrary DFT and DMFT quantities defines
a meaningful Delta-learning target. This PR prepares the evaluator, not that
future model or its generalization claim.
