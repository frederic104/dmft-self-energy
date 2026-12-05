"""One-run, one-shell non-SOC Matsubara reference adapter; no learned model."""

import argparse
import json
import platform
from pathlib import Path

import h5py
import numpy as np
import yaml
from matplotlib.figure import Figure

from .ed_report import write_csv
from .hdf import difference_metrics, read_complex_dataset, read_quantity
from .lattice import bz_average, lattice_green
from .physics import reviewed
from .provenance import sha256_file

CONTRACT = {
    "energy_unit": "eV",
    "basis": "orthonormal_bands_local_correlated",
    "target_semantics": "impurity_before_dc",
    "reference_semantics": "impurity_green",
    "chemical_potential": "same_energy_zero_and_stage",
    "double_counting": "local_potential_same_stage",
    "block_mapping": "listed_scalar_blocks_in_local_orbital_order",
    "stage_alignment": "selected_sigma_green_mu_dc_correspond",
}


def contract_status(config, exploratory):
    """Reuse the existing evidence-entry format; never infer verification."""
    definitions = config["definitions"]
    unresolved = []
    for key, value in CONTRACT.items():
        entry = definitions.get(key, {})
        if entry.get("value") != value:
            raise ValueError(f"Declare supported {key}={value}")
        if not reviewed(entry):
            unresolved.append(key)
    if unresolved and not exploratory:
        raise ValueError(
            "Unverified contract: "
            + ", ".join(unresolved)
            + "; obtain evidence or explicitly use --exploratory"
        )
    return unresolved


def _unitary(matrix, name):
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Invalid {name} dimensions")
    residual = float(np.max(abs(matrix.conj().T @ matrix - np.eye(len(matrix)))))
    if not np.isfinite(residual) or residual > 1e-6:
        raise ValueError(f"Nonunitary {name}: {residual}")
    return residual  # preserve rounded stored matrices; no polar repair


def read_archive(source, config):
    """Read only declared quantities and required single-shell DFTTools fields."""
    digest = sha256_file(source)
    if digest != config["source_sha256"]:
        raise ValueError("Source checksum mismatch")
    count = config["positive_frequency_count"]
    if not isinstance(count, int) or count < 2:
        raise ValueError("Need at least two positive frequencies")
    paths = config["paths"]
    scales = config["scales"]
    if set(scales) != {"hopping", "sigma", "mesh", "mu", "dc"} or any(
        not np.isfinite(v) or v <= 0 for v in scales.values()
    ):
        raise ValueError(
            "Declare positive conversion factors for all energy quantities"
        )
    with h5py.File(source, "r") as h:
        d = h[paths["dft"]]
        if (
            int(d["SP"][()]) != 0
            or int(d["SO"][()]) != 0
            or int(d["n_corr_shells"][()]) != 1
        ):
            raise ValueError("Only SP=SO=0 and exactly one correlated shell supported")
        dim = int(d["corr_shells/0/dim"][()])
        hopping = read_complex_dataset(d["hopping"])
        projectors = read_complex_dataset(d["proj_mat"])
        nk = len(hopping)
        if (
            hopping.ndim != 4
            or hopping.shape[1] != 1
            or hopping.shape[2] != hopping.shape[3]
            or projectors.shape != (nk, 1, 1, dim, hopping.shape[-1])
        ):
            raise ValueError("Unsupported padded hopping/projector layout")
        counts = np.asarray(d["n_orbitals"][()])
        if (
            counts.shape != (nk, 1)
            or not np.issubdtype(counts.dtype, np.integer)
            or np.any(counts < 1)
            or np.any(counts > hopping.shape[-1])
        ):
            raise ValueError("Invalid active band counts")
        weights = np.asarray(d["bz_weights"][()], dtype=float)
        bz_average(np.zeros((nk, 1)), weights)  # validate, never normalize
        rotation = np.eye(dim, dtype=complex)
        if int(d["use_rotations"][()]):
            if int(d["rot_mat_time_inv/0"][()]) != 0:
                raise ValueError("Antiunitary local rotations unsupported")
            rotation = read_complex_dataset(d["rot_mat/0"])
        if rotation.shape != (dim, dim):
            raise ValueError("Rotation dimension mismatch")
        rotation_error = _unitary(rotation, "local rotation")
        symmetry, time_inv = [np.eye(dim, dtype=complex)], [0]
        if int(d["symm_op"][()]):
            sym = h[paths["symmetry"]]
            if int(sym["SO"][()]) or int(sym["SP"][()]) or len(sym["orbits"]) != 1:
                raise ValueError("Unsupported symmetry spin/shell mapping")
            atom = int(d["corr_shells/0/atom"][()])
            for field in ("atom", "dim", "l", "sort", "SO", "irep"):
                if sym[f"orbits/0/{field}"][()] != d[f"corr_shells/0/{field}"][()]:
                    raise ValueError("Symmetry orbit differs from correlated shell")
            symmetry, time_inv = [], []
            for i in range(int(sym["n_symm"][()])):
                stored_perm = sym[f"perm/{i}"]
                if isinstance(stored_perm, h5py.Group):
                    permutation = np.asarray(
                        [
                            stored_perm[str(j)][()]
                            for j in range(int(sym["n_atoms"][()]))
                        ]
                    )
                else:
                    permutation = np.asarray(stored_perm[()])
                if (
                    permutation.shape != (int(sym["n_atoms"][()]),)
                    or not np.issubdtype(permutation.dtype, np.integer)
                    or not 1 <= atom <= len(permutation)
                ):
                    raise ValueError("Invalid symmetry atom permutation")
                if permutation[atom - 1] != atom:
                    raise ValueError("Symmetry maps to another correlated atom")
                matrix = read_complex_dataset(sym[f"mat/{i}/0"])
                if matrix.shape != (dim, dim):
                    raise ValueError("Symmetry matrix dimension mismatch")
                _unitary(matrix, "symmetry")
                symmetry.append(matrix)
                time_inv.append(int(sym[f"time_inv/{i}"][()]))
            if not symmetry or any(v not in (0, 1) for v in time_inv):
                raise ValueError("Invalid symmetry operations")
        sigma = read_quantity(h, paths["sigma"], count)
        reference = read_quantity(h, paths["reference"], count)
        if not np.array_equal(sigma.mesh, reference.mesh):
            raise ValueError(
                "Sigma/reference meshes differ; interpolation is forbidden"
            )
        if sigma.values.shape[1:3] != (1, 1) or reference.values.shape[1:3] != (1, 1):
            raise ValueError(
                "This adapter requires explicitly mapped scalar solver blocks"
            )
        mapping = config["blocks"]
        if set(mapping) != {"up", "down"} or any(
            len(v) != dim for v in mapping.values()
        ):
            raise ValueError("Map every orbital for both explicit spin blocks")
        names = [name for spin in ("up", "down") for name in mapping[spin]]
        if (
            len(set(names)) != len(names)
            or set(names) != set(sigma.blocks)
            or set(names) != set(reference.blocks)
        ):
            raise ValueError("Block map must cover Sigma and reference exactly once")
        ss, gg, dc = [], [], []
        for spin in ("up", "down"):
            s, g = [np.zeros((count, dim, dim), complex) for _ in range(2)]
            for j, name in enumerate(mapping[spin]):
                s[:, j, j] = (
                    sigma.values[sigma.blocks.index(name), 0, 0] * scales["sigma"]
                )
                # Green functions have inverse-energy units.
                g[:, j, j] = (
                    reference.values[reference.blocks.index(name), 0, 0]
                    / scales["mesh"]
                )
            ss.append(s)
            gg.append(g)
            dc.append(read_complex_dataset(h[paths["dc"][spin]]) * scales["dc"])
        mu = float(h[paths["mu"]][()]) * scales["mu"]
        arrays = {
            "hopping": hopping[:, 0] * scales["hopping"],
            "projectors": projectors[:, 0, 0],
            "n_orbitals": counts[:, 0],
            "weights": weights,
            "rotation": rotation,
            "symmetry": np.stack(symmetry),
            "time_inv": np.asarray(time_inv),
            "sigma": np.stack(ss),
            "reference": np.stack(gg),
            "dc": np.stack(dc),
            "z": sigma.mesh * scales["mesh"],
            "mu": np.asarray(mu),
        }
        info = {
            "nk": nk,
            "correlated_dimension": dim,
            "active_bands": counts[:, 0].tolist(),
            "symmetry_operations": len(symmetry),
            "rotation_unitarity_max": rotation_error,
            "stored_energy_unit": float(d["energy_unit"][()]),
            "sigma_dataset_paths": sigma.paths,
            "reference_dataset_paths": reference.paths,
        }
    return arrays, info


def _local_frame(arrays, raw):
    """Apply the same symmetry and rotation to G and its leading coefficient."""
    symmetric = np.zeros_like(raw)
    for matrix, inverse in zip(arrays["symmetry"], arrays["time_inv"], strict=True):
        value = raw.swapaxes(-1, -2) if inverse else raw
        symmetric += matrix @ value @ matrix.conj().T / len(arrays["symmetry"])
    r = arrays["rotation"]
    return r.conj().T @ symmetric @ r


def projector_normalization(arrays):
    """Conditional coefficient of 1/z; exclude padding, retain stored matrices."""
    terms = []
    for k, nb in enumerate(arrays["n_orbitals"]):
        p = arrays["projectors"][k, :, :nb]
        terms.append(p @ p.conj().T)
    return _local_frame(arrays, bz_average(np.stack(terms), arrays["weights"]))


def reconstruct(arrays, sigma, dc):
    """Stream active k blocks through the existing kernel; symmetry then local rotation."""
    a, r = arrays, arrays["rotation"]
    sigma_global = r @ sigma @ r.conj().T
    dc_global = r @ dc @ r.conj().T
    projected = []
    for k, nb in enumerate(a["n_orbitals"]):
        result = lattice_green(
            a["hopping"][k : k + 1, :nb, :nb],
            a["projectors"][k : k + 1, :, :nb],
            sigma_global,
            a["z"],
            float(a["mu"]),
            dc_global,
        )
        projected.append(result["projected_green_k"][0])
    raw = bz_average(np.stack(projected), a["weights"])
    return _local_frame(a, raw), raw


def evaluate(arrays):
    """Compare stored diagonal entries only; missing off-diagonals are not targets."""
    calculated, raw, free, rows = [], [], [], []
    for index, spin in enumerate(("up", "down")):
        s, dc = arrays["sigma"][index], arrays["dc"][index]
        g, before = reconstruct(arrays, s, dc)
        g0, _ = reconstruct(arrays, np.zeros_like(s), np.zeros_like(dc))
        calculated.append(g)
        raw.append(before)
        free.append(g0)
        for orbital in range(s.shape[-1]):
            left, right = (
                g[:, orbital, orbital],
                arrays["reference"][index, :, orbital, orbital],
            )
            rows.append(
                {
                    "spin": spin,
                    "orbital": orbital,
                    **difference_metrics(left, right),
                    "first_8_rms": difference_metrics(left[:8], right[:8])["rms"],
                    "reference_rms": float(np.sqrt(np.mean(abs(right) ** 2))),
                }
            )
    return {
        "green_local": np.stack(calculated),
        "green_before_symmetry": np.stack(raw),
        "noninteracting_green_local": np.stack(free),
    }, rows


def run(source, config_path, output, *, exploratory=False):
    source, config_path, output = map(Path, (source, config_path, output))
    if output.exists():
        raise FileExistsError(output)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    unresolved = contract_status(config, exploratory)
    arrays, observed = read_archive(source, config)
    result, rows = evaluate(arrays)
    output.mkdir(parents=True)
    np.savez_compressed(output / "normalized_input.npz", **arrays)
    np.savez_compressed(
        output / "reference_comparison.npz",
        z=arrays["z"],
        reference=arrays["reference"],
        **result,
    )
    write_csv(output / "comparison.csv", rows)
    fig = Figure(figsize=(11, 7), layout="constrained")
    axes = fig.subplots(2, 2)
    for i, spin in enumerate(("up", "down")):
        for j in range(arrays["sigma"].shape[-1]):
            for col, part in enumerate(("real", "imag")):
                ax = axes[i, col]
                ax.plot(
                    arrays["z"].imag,
                    getattr(arrays["reference"][i, :, j, j], part),
                    label=f"stored {spin}_{j}",
                )
                ax.plot(
                    arrays["z"].imag,
                    getattr(result["green_local"][i, :, j, j], part),
                    "--",
                    label=f"reconstructed {spin}_{j}",
                )
                ax.set(
                    xlabel="Positive Matsubara frequency (declared eV)",
                    ylabel=f"{part} G (1/eV)",
                )
                ax.legend(fontsize=7)
    fig.suptitle(
        "Conditional material reference comparison"
        if unresolved
        else "Declared-convention reference comparison"
    )
    fig.savefig(output / "comparison.png", dpi=140)
    summary = {
        "phase": "single_run_matsubara_reference",
        "source_sha256": config["source_sha256"],
        "config_sha256": sha256_file(config_path),
        "paths": config["paths"],
        "definitions": config["definitions"],
        "scales": config["scales"],
        "blocks": config["blocks"],
        "unverified_contract": unresolved,
        "observed": observed,
        "metrics": rows,
        "positive_frequency_count": config["positive_frequency_count"],
        "comparison_status": "conditional" if unresolved else "numerical_comparison",
        "convergence_status": "not_assessed",
        "material_validation": "not_assessed",
        "input_G0_semantics": "unresolved; G0-i not read or compared",
        "source_unchanged": sha256_file(source) == config["source_sha256"],
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "h5py": h5py.__version__,
        },
        "code_sha256": {
            n: sha256_file(Path(__file__).parent / n)
            for n in (
                "material_reference.py",
                "hdf.py",
                "extraction.py",
                "lattice.py",
                "physics.py",
            )
        },
        "artifacts_sha256": {
            p.name: sha256_file(p) for p in output.iterdir() if p.is_file()
        },
        "limitations": "Conditional scalar-solver-block map, one non-SOC shell; no producer or convergence certification. No continuation, DOS, density, model fitting or parameter adjustment. Noninteracting G is a constructed control, not a verified stored G0 match. Off-diagonal reference entries are unavailable; only diagonal entries are scored.",
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "config", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--exploratory",
        action="store_true",
        help="Evaluate explicit unverified hypotheses; never certify material data",
    )
    args = parser.parse_args()
    summary = run(args.source, args.config, args.output, exploratory=args.exploratory)
    print(summary["comparison_status"], args.output / "comparison.csv")


if __name__ == "__main__":
    main()
