# New laptop: start here

Updated 2026-12-06. Objective: obtain one traceable SVO DFT+DMFT reference on the
user's Core Ultra 7 258V / 32 GB / 1 TB / Arc 140V laptop. The user runs Ubuntu
commands. No target-machine installation or scientific run has been verified.

## Context policy

Use a clean GitHub checkout at a recorded commit, not the old machine's Downloads
or the whole conversation. Read this file, AGENTS.md and the short repository
instructions first. Do not ingest every MD/JSON or restart old audits/models.
The earlier project is closed: Track A G0 meaning/converged targets remain
unverified; two inspected CVO tails oppose stable convergence; BVO is exploratory.
Track B validates the specified finite-bath AIM only. One new successful material
condition validates a pipeline, not a surrogate dataset or material generalization.

| Only when needed | Open |
| --- | --- |
| Why the old study stopped | research_integration.md, **Go-no-go closeout** section |
| Detailed hardware/GPU/pilot policy | research_integration.md, **New-laptop handoff** section |
| A specific historical numerical claim | Its linked report; never load reports wholesale |
| Reopening external data discovery | physics_validation_protocol.md, **Deferred external data discovery** section |
| Reusing adapter code | material_reference.md or lattice_reference.md and the relevant module/tests |

Existing summaries and tracked evidence arrive with Git. Old local CSV/JSON/NPZ,
HDF5/checkpoints remain optional historical backups; do not delete them or copy
everything into the new active context. No migration of raw data is required now.
Do not copy the old .codex cache, credentials, Conda directories or absolute paths.

## 1. Windows / WSL

In **Windows PowerShell**, inspect the existing WSL installation:

```powershell
wsl --version
wsl --list --verbose
Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors
Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion
```

If no Ubuntu distribution exists, install `wsl --install -d Ubuntu-24.04`, follow
Windows' reboot instructions, launch Ubuntu and create an ordinary Linux user.
Do not replace an existing distribution. WSL2 is required. Start with its default
memory allocation and inspect `free -h`; change allocation only if needed, leaving
RAM for Windows and the shared iGPU. Arc's displayed 16 GB is not extra VRAM.

## 2. Ubuntu prerequisites, Git and Conda

The following commands run in **Ubuntu Bash**, not PowerShell. Stop at any error.

```bash
sudo apt-get update
sudo apt-get install -y git curl ca-certificates python3 time
mkdir -p ~/projects
cd ~/projects
git clone https://github.com/frederic104/dmft-self-energy.git
cd dmft-self-energy
git switch main
git pull --ff-only
git rev-parse HEAD
```

Use main **after the migration PR is merged**, or check out the reviewed migration
commit explicitly with `git switch --detach FULL_COMMIT_SHA`. Keep that SHA in the
setup report and do not pull again during the pilot. If the destination exists,
inspect it instead of cloning over it. A matching tag `v0.1.0` is insufficient:
the later closeout/migration changes must be present.

Open a fresh Codex chat connected to a local checkout and use the prompt below;
do not paste the full old conversation or attach all reports. If the desktop app
uses a separate Windows checkout, clone the same repository there and match its
commit to the Ubuntu checkout. Ubuntu remains the execution copy. Transfer code
changes through reviewed Git commits, not by copying environments or numerical
results between the two trees. App login alone does not establish filesystem
access; select the intended project folder explicitly.

If `conda --version` already works **in Ubuntu**, retain that Linux installation.
Otherwise, install [Miniforge](https://github.com/conda-forge/miniforge#install):

```bash
set -euo pipefail
bootstrap_dir=$(mktemp -d)
cd "$bootstrap_dir"
curl -fLO https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
curl -fLO https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh.sha256
sha256sum -c Miniforge3-Linux-x86_64.sh.sha256
bash Miniforge3-Linux-x86_64.sh -b -p "$HOME/miniforge3"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda init bash
cd ~/projects/dmft-self-energy
```

This bootstraps Conda, not the scientific environment. Keep the installer/checksum
locally. Do not overwrite an existing Miniforge directory. In a new terminal,
Conda must be initialized before invoking the setup script below.

## 3. Analysis environment (physai)

```bash
cd ~/projects/dmft-self-energy
bash scripts/new_laptop.sh analysis-install
```

This creates a **new analysis baseline**, Python 3.12 plus the dependencies in
pyproject.toml, and runs only small analytic/synthetic tests. It does not exactly
restore the old Python 3.13 environment, reproduce training or consume old data.
If physai already exists, the installer refuses to change it. Use
`bash scripts/new_laptop.sh analysis-check`; diagnose missing dependencies rather
than upgrading an existing environment silently. If only the local project is
missing, activate physai and install this checkout with
`python -m pip install --no-deps --no-build-isolation -e .`, then repeat the check.
Exact historical reproduction,
if ever needed, uses the old package/build records as a separate task.

## 4. CPU reference environment (dmft-ref)

Run each stage separately and inspect its result before the next:

```bash
bash scripts/new_laptop.sh reference-plan
bash scripts/new_laptop.sh reference-install
bash scripts/new_laptop.sh reference-check
```

The proposed solve is conda-forge only: Python 3.12, TRIQS/DFTTools/CTHYB 3.3.x,
solid-dmft 3.3.5, QE 7.5, Wannier90 3.1.0, OpenMPI and mpi4py. This intentionally
avoids mixing the TRIQS 4 API with 3.x scripts. Package availability was inspected;
**the joint solve and binaries on this laptop are not yet validated**. Package
name `solid-dmft` differs from Python module/command `solid_dmft`.

`reference-plan` fetches metadata and prints the proposed install without creating
an environment. If unsatisfiable, stop and share that log; do not drop version/MPI
constraints or add channels ad hoc. Do not install a second system MPI alongside
this environment. `reference-check` checks imports, executable locations/missing
libraries, a tiny Green/HDF5 roundtrip, solver construction and two-rank Python
MPI. It **does not run QE, Wannierization or the impurity solver**. Inspect recorded
library paths too; a smoke pass is not a complete ABI or scientific validation.

## 5. What to keep and return

Every invocation creates a fresh ignored `reports/local/migration/STAGE.*` folder.
Return only **run.log** from a failed stage or from each completed check; it includes
the commit and exit status. Review paths before sharing. The successful checks also
save conda-explicit.txt, environment.yml and pip-freeze.txt. Keep these locally as
the resolved package record; do not upload them into every new chat. The explicit
Conda file fixes builds for the same platform, while the editable project still
requires its recorded Git commit. This is the new baseline, not an old-run lock.

Stop after setup. The next task is a short prepared-SVO CPU cost/smoke calculation
using a reviewed, version-matched upstream input. Do not run the full MIT scan.
Then nominate one ICSD structure and validate QE cutoffs/k mesh, Wannier bands,
and one-shot DMFT convergence/statistics. No U/J/beta or pseudopotential is guessed
here. Record DFT G0 separately from Weiss fields and preserve all iteration logs.
Real-axis DOS/A(k,w) validation is a later stage.

GPU is optional: no CUDA, oneAPI or GPU-driver changes in these setup commands.
First establish the CPU reference. Arc 140V requires confirmed runtime/FP64,
actual QE offload, CPU agreement and repeatable whole-job benefit. CT-HYB remains
budgeted as CPU/MPI; AI Boost supplies no assumed speedup. The bounded GPU trial
and stopping criteria are in the detailed policy, not a prerequisite for migration.

## New-chat prompt

> Read AGENTS.md, .github/copilot-instructions.md and docs/new_laptop.md only first.
> Work from the recorded GitHub commit. Do not scan all docs/reports or restart
> Track A/B model selection or database discovery. We are migrating to a 258V,
> 32 GB, Arc 140V laptop. First complete the staged CPU environment checks; I run
> Ubuntu commands and return run.log. Existing analysis and new DMFT reference
> environments remain separate. Open further sources only for the current stage.

Sources: [TRIQS install](https://triqs.github.io/triqs/3.3.x/install.html),
[DFTTools install](https://triqs.github.io/dft_tools/3.3.x/install.html),
[CTHYB install](https://triqs.github.io/cthyb/3.3.x/install.html),
[solid-dmft package](https://anaconda.org/conda-forge/solid-dmft),
[QE package](https://anaconda.org/conda-forge/qe),
[Wannier90 files](https://anaconda.org/channels/conda-forge/packages/wannier90/files).
