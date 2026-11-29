"""Exploratory fixed-mu Sigma-to-lattice error propagation; no model fitting."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .ed_report import rmse, state_key, write_csv
from .ed_spectra import integrate
from .lattice import process
from .provenance import sha256_file

CONVENTIONS = {
    "basis": "orthonormal",
    "sigma_convention": "impurity_before_dc",
    "energy_axis": "relative_to_mu",
    "spin": "one_explicit_block",
    "energy_unit": "model_units",
    "interpretation": "synthetic",
    "domain": "real_frequency",
}


def chain_spectra(sigma, z, *, nk=256, path_points=121):
    """Same H=-2cos(k), P=1, mu=DC=0 for every input; one spin block."""
    if nk < 2 or path_points < 2:
        raise ValueError("Need at least two BZ and path points")
    common = {
        "sigma": np.asarray(sigma)[:, None, None],
        "z": z,
        "mu": 0.0,
        "dc": np.zeros((1, 1)),
    }
    results = {}
    for sampling, k in (
        ("bz", np.linspace(-np.pi, np.pi, nk, endpoint=False)),
        ("path", np.linspace(-np.pi, np.pi, path_points)),
    ):
        arrays = dict(
            common,
            hopping=(-2 * np.cos(k))[:, None, None],
            projectors=np.ones((len(k), 1, 1)),
        )
        arrays.update(
            weights=np.full(nk, 1 / nk)
        ) if sampling == "bz" else arrays.update(k_distance=k + np.pi)
        result = process(arrays, dict(CONVENTIONS, sampling=sampling))
        if sampling == "bz":
            results["dos"] = result["dos"]
        else:
            results["spectral_path"] = result["spectral_k"]
            results["green_path"] = result["green_k"][:, :, 0, 0]
            results["k_distance"] = result["k_distance"]
    return results


def compare_pair(reference, predicted, z, *, nk=256, path_points=121, low_energy=0.5):
    """Return scalar diagnostics and arrays on one identical embedding/mesh."""
    reference, predicted, z = [np.asarray(a) for a in (reference, predicted, z)]
    if (
        z.ndim != 1
        or len(z) < 3
        or reference.shape != z.shape
        or predicted.shape != z.shape
        or not np.isfinite(low_energy)
        or low_energy <= 0
    ):
        raise ValueError(
            "Expected matching frequency vectors and positive low-energy bound"
        )
    low = np.abs(z.real) <= low_energy
    if not low.any():
        raise ValueError("No samples in low-energy window")
    ref = chain_spectra(reference, z, nk=nk, path_points=path_points)
    pred = chain_spectra(predicted, z, nk=nk, path_points=path_points)
    delta = predicted - reference
    dos_delta = pred["dos"] - ref["dos"]
    path_delta = pred["spectral_path"] - ref["spectral_path"]
    identity = (
        pred["green_path"]
        - ref["green_path"]
        - pred["green_path"] * delta * ref["green_path"]
    )
    metrics = {
        "sigma_complex_rmse": float(rmse(delta)),
        "sigma_low_energy_rmse": float(rmse(delta[low])),
        "dos_rmse": float(rmse(dos_delta)),
        "dos_integrated_absolute_error": float(integrate(abs(dos_delta), z.real)),
        "path_rmse": float(rmse(path_delta)),
        "dyson_identity_max": float(np.max(abs(identity))),
    }
    for name, result, sigma in (
        ("reference", ref, reference),
        ("predicted", pred, predicted),
    ):
        metrics[name + "_window_weight"] = float(integrate(result["dos"], z.real))
        metrics[name + "_dos_negative_count"] = int(np.sum(result["dos"] < -1e-10))
        metrics[name + "_path_negative_count"] = int(
            np.sum(result["spectral_path"] < -1e-10)
        )
        metrics[name + "_sigma_positive_imaginary_count"] = int(
            np.sum(sigma.imag > 1e-10)
        )
    arrays = {
        "z": z,
        "reference_sigma": reference,
        "predicted_sigma": predicted,
        "reference_dos": ref["dos"],
        "predicted_dos": pred["dos"],
        "dos_difference": dos_delta,
        "reference_path": ref["spectral_path"],
        "predicted_path": pred["spectral_path"],
        "path_difference": path_delta,
        "k_distance": ref["k_distance"],
    }
    return metrics, arrays


def plot_pair(arrays, path, title):
    """Fixed first-state representative; no best-looking-state selection."""
    a, fig = arrays, Figure(figsize=(12, 9), layout="constrained")
    axes = fig.subplots(3, 3)
    e = a["z"].real
    for part, ax in zip(("real", "imag"), axes[0, :2]):
        for name in ("reference", "predicted"):
            ax.plot(e, getattr(a[name + "_sigma"], part), label=name)
        ax.set(title=f"Sigma {part}", xlabel="Energy relative to mu")
        ax.legend()
    axes[0, 2].plot(e, abs(a["predicted_sigma"] - a["reference_sigma"]))
    axes[0, 2].set(title="Absolute complex Sigma error")
    for name in ("reference", "predicted"):
        axes[1, 0].plot(e, a[name + "_dos"], label=name)
    axes[1, 0].set(title="Per-spin lattice DOS")
    axes[1, 0].legend()
    axes[1, 1].plot(e, a["dos_difference"])
    axes[1, 1].set(title="DOS: predicted - reference")
    axes[1, 2].axis("off")
    axes[1, 2].text(
        0,
        0.8,
        "Fixed mu=0; DC=0; P=1\nH(k)=-2 cos(k)\nFinite window, no normalization\nSynthetic embedding, not DMFT",
    )
    vmax = max(a["reference_path"].max(), a["predicted_path"].max())
    for ax, key in zip(
        axes[2], ("reference_path", "predicted_path", "path_difference")
    ):
        limit = np.max(abs(a[key])) if key == "path_difference" else vmax
        im = ax.pcolormesh(
            a["k_distance"],
            e,
            a[key].T,
            shading="auto",
            cmap="RdBu_r" if key == "path_difference" else "viridis",
            vmin=-limit if key == "path_difference" else 0,
            vmax=limit or 1,
        )
        ax.set(
            title=key.replace("_", " "),
            xlabel="Path distance (-pi to pi)",
            ylabel="Energy",
        )
        fig.colorbar(im, ax=ax)
    fig.suptitle(title)
    fig.savefig(path, dpi=130)


def analytic_bundle(eta, points):
    """Three prescribed rational states; perturbations are NOT trained predictions."""
    z = np.linspace(-6, 6, points) + 1j * eta
    # Columns: constant, positive residue, real pole.
    parameters = np.array([[0.2, 0.2, -0.8], [0.4, 0.3, 0.2], [0.6, 0.5, 1.5]])
    c, r, pole = parameters.T
    reference = c[:, None] + r[:, None] / (z - pole[:, None])
    predictions = {
        "identity_control": reference.copy(),
        "static_shift_0.05": reference + 0.05,
        "residue_plus_10pct": c[:, None] + 1.1 * r[:, None] / (z - pole[:, None]),
        "pole_shift_0.05": c[:, None] + r[:, None] / (z - pole[:, None] - 0.05),
    }
    return z, parameters, reference, predictions


def load_spectra(source):
    """Read only versioned full-complex exports, checking original artifact hashes."""
    source = Path(source)
    summary = json.loads((source / "summary.json").read_text())
    if summary.get("complex_sigma_schema") != 1:
        raise ValueError(
            "Full complex Sigma missing: rerun ed_spectra with the frozen panel"
        )
    bundles = []
    for rel, digest in summary["artifacts_sha256"].items():
        path = (source / rel).resolve()
        if not path.is_relative_to(source.resolve()) or sha256_file(path) != digest:
            raise ValueError("Spectral artifact path/checksum mismatch")
        with np.load(path, allow_pickle=False) as data:
            z, params, ref = [
                data[k].copy() for k in ("z", "parameters", "reference_sigma_z")
            ]
            if params.ndim != 2 or params.shape[1] != 8 or np.any(params[:, 6] != 0):
                raise ValueError(
                    "This fixed-mu embedding requires AIM mu=0 and eight parameter columns"
                )
            if (
                not np.isfinite(params).all()
                or ref.shape != (len(params), len(z))
                or len({state_key(p) for p in params}) != len(params)
            ):
                raise ValueError("Invalid or duplicate physical states")
            np.testing.assert_allclose(
                ref,
                1 / data["g0_z"] - 1 / data["reference_green_z"],
                rtol=1e-9,
                atol=1e-10,
            )
            predictions = {
                k.removesuffix("_sigma_z"): data[k].copy()
                for k in data.files
                if k.startswith("seed_") and k.endswith("_sigma_z")
            }
        axis = Path(rel).parts[0]
        expected = {
            f"seed_{r['model_seed']}_{r['candidate']}"
            for r in summary["comparisons"]
            if r["axis"] == axis
            and r["eta"] == float(z.imag[0])
            and r["status"] == "ok"
        }
        if not predictions or set(predictions) != expected:
            raise ValueError("Missing or mismatched successful prediction arrays")
        if any(v.shape != ref.shape for v in predictions.values()):
            raise ValueError("Prediction shape mismatch")
        bundles.append((axis, z, params, ref, predictions))
    if not bundles:
        raise ValueError("No complex spectral artifacts")
    provenance = {
        "summary_sha256": sha256_file(source / "summary.json"),
        "artifacts_sha256": summary["artifacts_sha256"],
        "model_bundle_sha256": summary["bundle_sha256"],
        "protocol_sha256": summary["protocol_sha256"],
        "dataset_sha256": summary["dataset_sha256"],
        "upstream_comparisons": summary["comparisons"],
        "state_selection": summary["state_selection"],
    }
    return bundles, provenance


def run(
    output,
    *,
    spectra=None,
    etas=(0.05, 0.1),
    points=1921,
    nk_values=(128, 256),
    strides=(1, 2),
    path_points=121,
):
    """Evaluate all states; keep seeds/eta/resolution separate in summaries."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if (
        not etas
        or not np.isfinite(etas).all()
        or min(etas) <= 0
        or len(set(etas)) != len(etas)
        or points < 3
        or not nk_values
        or min(nk_values) < 2
        or len(set(nk_values)) != len(nk_values)
        or not strides
        or min(strides) < 1
        or len(set(strides)) != len(strides)
        or path_points < 2
    ):
        raise ValueError("Invalid broadening or resolution settings")
    if spectra is None:
        bundles = [("analytic", *analytic_bundle(eta, points)) for eta in etas]
        provenance = {
            "kind": "analytic perturbations; no ED, checkpoint or training",
            "parameter_columns": ["constant", "residue", "pole"],
            "random_seed": None,
        }
    else:
        bundles, provenance = load_spectra(spectra)
    # Do not silently change the energy window or undersample the broadening.
    for _, z, _, _, _ in bundles:
        for stride in strides:
            if (
                (len(z) - 1) % stride
                or len(z[::stride]) < 3
                or np.max(np.diff(z.real[::stride])) > z.imag[0] / 4 + 1e-12
            ):
                raise ValueError(
                    "Resolve eta with four intervals and preserve both window endpoints"
                )
    output.mkdir(parents=True)
    rows, aggregates, artifacts = [], [], {}
    for bundle_index, (axis, z_full, params, ref, predictions) in enumerate(bundles):
        for stride in strides:
            z = z_full[::stride]
            for nk in nk_values:
                for candidate, prediction in predictions.items():
                    tag = f"bundle_{bundle_index}_{candidate}_stride_{stride}_nk_{nk}"
                    group, saved = [], []
                    for i, p in enumerate(params):
                        metrics, arrays = compare_pair(
                            ref[i, ::stride],
                            prediction[i, ::stride],
                            z,
                            nk=nk,
                            path_points=path_points,
                        )
                        row = dict(
                            axis=axis,
                            candidate=candidate,
                            eta=float(z.imag[0]),
                            energy_points=len(z),
                            nk=nk,
                            path_points=path_points,
                            state_index=i,
                            state_id=state_key(p),
                            status="ok",
                            **metrics,
                        )
                        rows.append(row)
                        group.append(row)
                        saved.append(arrays)
                    identifiers = {
                        k: group[0][k]
                        for k in (
                            "axis",
                            "candidate",
                            "eta",
                            "energy_points",
                            "nk",
                            "path_points",
                        )
                    }
                    aggregates.append(
                        dict(
                            identifiers,
                            physical_states=len(params),
                            **{
                                k + "_state_mean": float(np.mean([r[k] for r in group]))
                                for k in metrics
                            },
                            **{
                                k + "_state_max": float(np.max([r[k] for r in group]))
                                for k in metrics
                            },
                        )
                    )
                    # Save all states, not only the representative displayed below.
                    artifact = output / (tag + ".npz")
                    np.savez_compressed(
                        artifact,
                        parameters=params,
                        **{k: np.stack([a[k] for a in saved]) for k in saved[0]},
                    )
                    artifacts[artifact.name] = sha256_file(artifact)
                    if stride == strides[0] and nk == max(nk_values):
                        plot_pair(
                            saved[0],
                            output / (tag + ".png"),
                            f"{axis}: state index 0; {candidate}; eta={z.imag[0]:g}",
                        )
    write_csv(output / "states.csv", rows)
    write_csv(output / "aggregate.csv", aggregates)
    summary = {
        "phase": "exploratory_lattice_error_propagation",
        "provenance": provenance,
        "embedding": dict(
            CONVENTIONS,
            hamiltonian="-2*cos(k)",
            projector=1,
            mu=0,
            dc=0,
            hopping=1,
            bz="uniform [-pi,pi)",
            path="uniform [-pi,pi]",
            filling_protocol="fixed_mu",
            interaction=(
                "AIM U*n_up*n_down; no Hartree subtraction"
                if spectra is not None
                else "Prescribed rational functions; no underlying AIM asserted"
            ),
        ),
        "low_energy_bound": 0.5,
        "nk_values": nk_values,
        "strides": strides,
        "path_points": path_points,
        "representative": "first stored state, index 0",
        "aggregates": aggregates,
        "artifacts_sha256": artifacts,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            **{
                n: version(n) for n in ("scipy", "matplotlib", "scikit-learn", "joblib")
            },
        },
        "source_sha256": {
            n: sha256_file(Path(__file__).parent / n)
            for n in (
                "lattice_errors.py",
                "lattice.py",
                "ed_spectra.py",
                "ed_report.py",
                "ed.py",
                "learning/causal_decoder.py",
            )
        },
        "interpretation": "Synthetic embedding error propagation, not self-consistent lattice DMFT or material accuracy. Existing reserved states are exploratory. Seeds and sensitivity meshes are not independent states. No fixed-filling solve, clipping, spin factor, or spectral normalization.",
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--spectra",
        type=Path,
        help="New ed_spectra complex export; omit for analytic fixture",
    )
    parser.add_argument(
        "--etas",
        type=float,
        nargs="+",
        default=[0.05, 0.1],
        help="Analytic fixture only",
    )
    parser.add_argument(
        "--points", type=int, default=1921, help="Analytic fixture only"
    )
    parser.add_argument("--nk", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--strides", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--path-points", type=int, default=121)
    args = parser.parse_args()
    run(
        args.output,
        spectra=args.spectra,
        etas=args.etas,
        points=args.points,
        nk_values=args.nk,
        strides=args.strides,
        path_points=args.path_points,
    )
    print(f"Saved {args.output / 'aggregate.csv'}")


if __name__ == "__main__":
    main()
