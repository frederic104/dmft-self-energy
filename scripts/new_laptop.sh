#!/usr/bin/env bash
# Explicit setup stages only. No DFT, impurity solve, training or GPU setup.
set -euo pipefail

stage=${1:-help}
case "$stage" in
  analysis-install|analysis-check|reference-plan|reference-install|reference-check) ;;
  help)
    printf '%s\n' 'Usage: bash scripts/new_laptop.sh STAGE' \
      'Stages: analysis-install analysis-check reference-plan reference-install reference-check'
    exit 0 ;;
  *) printf 'Unknown stage: %s\n' "$stage" >&2; exit 2 ;;
esac
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
  printf '%s\n' 'Run in the new laptop Ubuntu x86_64 terminal, not Windows/Git Bash.' >&2
  exit 2
fi
if [[ $(id -u) == 0 ]]; then
  printf '%s\n' 'Run as the ordinary Ubuntu user, not root.' >&2
  exit 2
fi
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$repo"
command -v conda >/dev/null || { printf '%s\n' 'Initialize Linux Conda first.' >&2; exit 2; }
conda_root=$(conda info --base)
source "$conda_root/etc/profile.d/conda.sh"

mkdir -p reports/local/migration
out=$(mktemp -d "$repo/reports/local/migration/${stage}.XXXXXXXX")
exec > >(tee "$out/run.log") 2>&1
trap 'status=$?; printf "EXIT_STATUS=%s\nREPORT_DIR=%s\n" "$status" "$out"' EXIT
printf 'STAGE=%s\nREPORT_DIR=%s\n' "$stage" "$out"
git rev-parse HEAD | tee "$out/repository-commit.txt"
git status --short
uname -a
cat /etc/os-release
nproc
free -h
df -h .
conda --version

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
unset PYTHONPATH PYTHONHOME

# Version constraints are a candidate solve, NOT a tested target-machine lock.
# One channel and one MPI implementation; fail rather than silently relax pins.
reference=(python=3.12 'triqs=3.3.*' 'triqs_dft_tools=3.3.*'
  'triqs_cthyb=3.3.*' solid-dmft=3.3.5 qe=7.5 wannier90=3.1.0
  openmpi mpi4py pip)
channel=(--override-channels -c conda-forge --strict-channel-priority)

assert_absent() {
  conda env list --json | python3 -c '
import json, pathlib, sys
name = sys.argv[1]
if any(pathlib.Path(p).name == name for p in json.load(sys.stdin)["envs"]):
    raise SystemExit(f"Environment {name} already exists. Use its check stage; do not overwrite it.")
' "$1"
}

snapshot() {
  conda list --explicit > "$out/conda-explicit.txt"
  conda env export > "$out/environment.yml"
  python -m pip freeze > "$out/pip-freeze.txt"
  python -m pip check
  printf '%s\n' 'Package records saved locally; inspect paths/URLs before sharing.'
}

analysis_check() {
  conda activate physai
  python -c 'import sys, dmft_data; print(sys.executable); print(dmft_data.__file__)'
  # Analytic/tiny synthetic fixtures; no historical inputs or model fitting.
  python -m pytest -q tests/test_matsubara_checks.py tests/test_material_reference.py
  snapshot
}

case "$stage" in
  analysis-install)
    assert_absent physai
    conda create -y -n physai "${channel[@]}" python=3.12 pip setuptools wheel \
      'numpy>=1.26' 'h5py>=3.10' 'pandas>=2.1' 'pyyaml>=6.0' 'pyarrow>=14' \
      'scipy>=1.10' 'matplotlib>=3.8' 'scikit-learn>=1.4,<2' 'joblib>=1.3' \
      'pytest>=8' 'ruff>=0.4'
    conda activate physai
    python -m pip install --no-deps --no-build-isolation -e .
    analysis_check
    ;;
  analysis-check)
    analysis_check
    ;;
  reference-plan)
    assert_absent dmft-ref
    conda create --dry-run -n dmft-ref "${channel[@]}" "${reference[@]}"
    printf '%s\n' 'Dependency plan only; no reference environment was installed.'
    ;;
  reference-install)
    assert_absent dmft-ref
    conda create -y -n dmft-ref "${channel[@]}" "${reference[@]}"
    printf '%s\n' 'Installation finished. Run reference-check next; installation is not validation.'
    ;;
  reference-check)
    conda activate dmft-ref
    for exe in python mpirun pw.x pw2wannier90.x wannier90.x solid_dmft; do
      path=$(command -v "$exe")
      case "$path" in
        "$CONDA_PREFIX"/*) printf '%s=%s\n' "$exe" "$path" ;;
        *) printf 'Unexpected executable outside dmft-ref: %s\n' "$path" >&2; exit 2 ;;
      esac
    done
    mpirun --version
    for exe in pw.x pw2wannier90.x wannier90.x; do
      ldd "$(command -v "$exe")" > "$out/$exe.libraries.txt"
      if grep -q 'not found' "$out/$exe.libraries.txt"; then
        cat "$out/$exe.libraries.txt"
        exit 2
      fi
    done
    python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import importlib
import numpy as np
from h5 import HDFArchive
from triqs.gf import GfImFreq, iOmega_n, inverse
from triqs_cthyb import Solver

for package in ("triqs", "triqs_dft_tools", "triqs_cthyb", "solid_dmft"):
    module = importlib.import_module(package)
    print(package, module.__file__)
g = GfImFreq(indices=[0], beta=10, n_points=16)
g << inverse(iOmega_n + 1)
with TemporaryDirectory() as directory:
    path = str(Path(directory) / "roundtrip.h5")
    with HDFArchive(path, "w") as archive:
        archive["g"] = g
    with HDFArchive(path, "r") as archive:
        np.testing.assert_array_equal(archive["g"].data, g.data)
Solver(beta=10, gf_struct=[("up", 1), ("down", 1)], n_iw=16, n_tau=101)
print("Imports, Green/HDF5 roundtrip and solver construction passed; no solve executed.")
PY
    mpirun -np 2 python -c 'from triqs.utility import mpi; assert mpi.size == 2; print("MPI rank", mpi.rank, "of", mpi.size)'
    snapshot
    printf '%s\n' 'Software smoke checks only; QE/Wannier scientific runs and DMFT convergence remain untested.'
    ;;
esac
