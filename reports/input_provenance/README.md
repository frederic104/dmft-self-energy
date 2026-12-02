# Focused input and saved-result review, 2026-12-02

These are reviewed scalar JSON and ZIP-directory metadata, not raw/prepared
HDF5, numerical prediction arrays or checkpoints. See the existing
[source evidence](../../docs/upstream_data_contract.md) and
[CVO result interpretation](../../docs/cvo_reference_and_group.md).

- `review.json`: scope, source release, access limitations, executed checks and
  hashes of the exact analysis scripts.
- `svo_candidates.json`: six predeclared numerical input hypotheses. No candidate
  is adopted as a physically verified DFT-only input.
- `saved_result_check.json`: recomputed CVO reference/group errors, checksum
  checks and aggregates of the saved propagation CSV. The latter are not a
  rerun of predicted-Sigma lattice propagation.
- `zenodo_directory.json`: names/sizes from bounded HTTP byte-range requests;
  standalone scripts/logs are absent. No statement is made about all possible
  embedded HDF5 metadata or unpublished producer files.

The scripts in `reproduction/` preserve the executed Python syntax trees;
one import-spacing blank line was added during final review on 2026-12-03.
Executed and packaged file hashes are recorded separately in `review.json`.
The two WSL scripts use the existing `~/projects/dmft-self-energy`
checkout and `physai` environment; they print scalar JSON only, without loading
checkpoints or fitting models. They require the original local artifacts and
do not regenerate them. The ZIP script performs bounded network reads and saves
directory metadata next to itself; copy it to a new local output directory
before repeating, to preserve the reviewed snapshot.

The reviewed raw SVO hash is checked by the existing adapter. CVO reference and
group artifacts are checked against their saved hashes; these are change-detection
checks, not authenticated producer signatures. Source code, units, energy zero,
initial DC, convergence and material identity remain separately scoped questions.

The local run directory `reports/local/input_provenance_20261202/` also retains
access responses and synthetic test artifacts. Material calculations were read
in place on WSL. No material model was trained or retuned.
