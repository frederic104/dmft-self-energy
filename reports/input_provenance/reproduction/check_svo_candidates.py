"""Six declared numerical hypotheses for one SVO input; not producer evidence."""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml
from scipy.optimize import brentq
from scipy.special import expit

root = Path.home() / "projects/dmft-self-energy"
sys.path.insert(0, str(root / "src"))
from dmft_data.hdf import read_quantity
from dmft_data.material_reference import read_archive, reconstruct

source = root / "data/raw/hdf5/SVO/svo_beta40_nwarmup100000.h5"
config_path = root / "configs/svo_reference.example.yaml"
cfg = yaml.safe_load(config_path.read_text())
arrays, info = read_archive(source, cfg)
with h5py.File(source, "r") as h:
    q = read_quantity(h, "/dmft_output/G0-1", 64)
    beta = float(h["dmft_output/G0-1/up_0/mesh/domain/beta"][()])
    density = float(h["dft_input/density_required"][()])
    below = float(h["dft_input/charge_below"][()])
    stored_iterations = int(h["dmft_output/iterations"][()])
    g0_indices = sorted(int(k.split("-")[1]) for k in h["dmft_output"] if k.startswith("G0-") and k.split("-")[1].isdigit())
np.testing.assert_array_equal(q.mesh, arrays["z"])
levels = [np.linalg.eigvalsh(a[:nb, :nb]) for a, nb in zip(arrays["hopping"], arrays["n_orbitals"], strict=True)]
target = density - below

def count(mu):
    return float(2 * sum(w * expit(beta * (mu-e)).sum() for w, e in zip(arrays["weights"], levels, strict=True)))

lo = min(e.min() for e in levels) - 100 / beta
hi = max(e.max() for e in levels) + 100 / beta
mu_count = brentq(lambda mu: count(mu)-target, lo, hi, xtol=1e-13)
mus = {"zero_in_stored_energy_reference": 0.0,
       "archive_final_mu": float(arrays["mu"]),
       "noninteracting_count_constraint": mu_count}
rows = []
for label, mu in mus.items():
    a = {**arrays, "mu": np.asarray(mu)}
    free = [reconstruct(a, np.zeros_like(a["sigma"][i]), np.zeros_like(a["dc"][i]))[0] for i in range(2)]
    for kind in ("projected_noninteracting", "initial_weiss_if_sigma_init_equals_stored_dc"):
        predicted = []
        for i, spin in enumerate(("up", "down")):
            g = free[i]
            if kind.startswith("initial_weiss"):
                g = np.linalg.inv(np.linalg.inv(g) + a["dc"][i])
            predicted.extend([(block, g[:, j, j]) for j, block in enumerate(cfg["blocks"][spin])])
        p = dict(predicted)
        delta = np.stack([p[block] - q.values[i, 0, 0] for i, block in enumerate(q.blocks)])
        rows.append({"mu_hypothesis": label, "mu": mu, "input_hypothesis": kind,
                     "rms": float(np.sqrt(np.mean(abs(delta)**2))),
                     "first_8_rms": float(np.sqrt(np.mean(abs(delta[:, :8])**2))),
                     "max_abs": float(abs(delta).max())})
report = {"source": "SVO/svo_beta40_nwarmup100000.h5",
          "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
          "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
          "beta_native": beta, "density_required": density, "charge_below": below,
          "assumed_window_electron_count": target,
          "count_equation_residual": count(mu_count)-target,
          "stored_iteration_counter": stored_iterations, "stored_G0_indices": g0_indices,
          "candidates": rows,
          "assumptions": ["Existing v0.1.0 unit factors and block map remain assumed.",
                          "Two spin-degenerate copies of the stored active bands for the count equation.",
                          "density_required minus charge_below is a candidate count, not verified correlated occupancy.",
                          "Stored H/P may not be pre-DMFT; stored DC may not be initial DC.",
                          "No mu, DC, scale or permutation was fitted to G0 or Sigma."],
          "conclusion_scope": "Numerical consistency of declared hypotheses only; no assignment, stage, convergence or DFT-only provenance certification."}
print(json.dumps(report, indent=2, allow_nan=False))
