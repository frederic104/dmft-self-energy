"""Compare saved material Sigma predictions through one fixed Matsubara lattice."""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .ed_report import write_csv
from .learning.data import load_json
from .material_reference import reconstruct
from .provenance import sha256_file


def _load_verified(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f"Artifact checksum mismatch: {path.name}")
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def align_prediction(saved, summary, arrays, contract):
    """Require the exact run, target, grid and block map; never interpolate."""
    if (
        summary["prediction_schema"] != 1
        or summary["source_sha256"] != contract["source_sha256"]
        or summary["target_path"] != contract["paths"]["sigma"]
    ):
        raise ValueError("Prediction source/target/schema differs from reference")
    mesh = saved["mesh"] * contract["scales"]["mesh"]
    if mesh.shape != arrays["z"].shape or not np.array_equal(mesh, arrays["z"]):
        raise ValueError("Prediction mesh differs; interpolation/truncation forbidden")
    blocks = saved["target_blocks"].tolist()
    expected = [name for spin in ("up", "down") for name in contract["blocks"][spin]]
    if (
        len(blocks) != len(set(blocks))
        or set(blocks) != set(expected)
        or len(expected) != len(set(expected))
    ):
        raise ValueError("Prediction blocks must cover the reference exactly once")
    result = []
    for key in ("predicted", "reference"):
        values = saved[key]
        if (
            values.shape != (len(blocks), 1, 1, len(mesh))
            or not np.isfinite(values).all()
        ):
            raise ValueError(
                "Prediction/reference must have finite scalar-block layout"
            )
        mapped = np.zeros_like(arrays["sigma"])
        for i, spin in enumerate(("up", "down")):
            for j, name in enumerate(contract["blocks"][spin]):
                mapped[i, :, j, j] = (
                    values[blocks.index(name), 0, 0] * contract["scales"]["sigma"]
                )
        result.append(mapped)
    if not np.allclose(result[1], arrays["sigma"], rtol=1e-12, atol=1e-12):
        raise ValueError("Prepared Sigma reference differs from archive Sigma")
    return result[0]


def green(arrays, sigma):
    """Keep Hamiltonian, projectors, mu, DC, rotations and symmetry fixed."""
    result = np.stack(
        [reconstruct(arrays, sigma[i], arrays["dc"][i])[0] for i in range(2)]
    )
    if not np.isfinite(result).all():
        raise ValueError("Non-finite reconstructed Green function")
    return result


def compare(arrays, predicted, reference_green, *, oracle_ablation=False):
    """Return diagonal errors; oracle component substitutions are diagnostics."""
    if predicted.shape != arrays["sigma"].shape or not np.isfinite(predicted).all():
        raise ValueError("Invalid predicted Sigma")
    reference = arrays["sigma"]
    cases = {"full": predicted}
    if oracle_ablation:
        cases.update(
            real_error_only=predicted.real + 1j * reference.imag,
            imag_error_only=reference.real + 1j * predicted.imag,
        )
    results, rows = {}, []
    for name, sigma in cases.items():
        calculated = green(arrays, sigma)
        results[name] = calculated
        for i, spin in enumerate(("up", "down")):
            for j in range(sigma.shape[-1]):
                s, sr = sigma[i, :, j, j], reference[i, :, j, j]
                g, gr = calculated[i, :, j, j], reference_green[i, :, j, j]
                stored = arrays["reference"][i, :, j, j]
                row = {
                    "case": name,
                    "spin": spin,
                    "orbital": j,
                    "oracle": name != "full",
                    "sigma_reference_rms": float(np.sqrt(np.mean(abs(sr) ** 2))),
                    "reconstructed_reference_g_rms": float(
                        np.sqrt(np.mean(abs(gr) ** 2))
                    ),
                    "stored_reference_g_rms": float(np.sqrt(np.mean(abs(stored) ** 2))),
                }
                for label, delta in (
                    ("sigma", s - sr),
                    ("propagated_g", g - gr),
                    ("reference_residual_g", gr - stored),
                    ("total_g", g - stored),
                ):
                    row[f"{label}_rms"] = float(np.sqrt(np.mean(abs(delta) ** 2)))
                    row[f"{label}_first_8_rms"] = float(
                        np.sqrt(np.mean(abs(delta[:8]) ** 2))
                    )
                # A necessary scalar sign diagnostic, not a causal representation proof.
                row["sigma_positive_imag_count"] = int(np.sum(s.imag > 1e-12))
                rows.append(row)
    if oracle_ablation:
        results["nonadditive_delta_g"] = (
            results["full"]
            - results["real_error_only"]
            - results["imag_error_only"]
            + reference_green
        )
    return results, rows


def run(reference, predictions, output, *, oracle_ablation=False):
    reference, output = Path(reference), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if not predictions:
        raise ValueError("At least one prediction export is required")
    contract = load_json(reference / "summary.json")
    arrays = _load_verified(
        reference / "normalized_input.npz",
        contract["artifacts_sha256"]["normalized_input.npz"],
    )
    saved_ref = _load_verified(
        reference / "reference_comparison.npz",
        contract["artifacts_sha256"]["reference_comparison.npz"],
    )
    reference_green = green(arrays, arrays["sigma"])
    if not np.allclose(
        reference_green, saved_ref["green_local"], rtol=1e-12, atol=1e-12
    ):
        raise ValueError("Current kernel differs from saved reference reconstruction")
    exports, identities, common = [], set(), None
    for directory in map(Path, predictions):
        summary = load_json(directory / "summary.json")
        saved = _load_verified(
            directory / "prediction.npz", summary["prediction_sha256"]
        )
        predicted = align_prediction(saved, summary, arrays, contract)
        signature = tuple(
            summary[k]
            for k in (
                "prepared_manifest_sha256",
                "prepared_arrays_sha256",
                "metrics_sha256",
                "split",
                "group_id",
                "input_path",
            )
        )
        if common is not None and signature != common:
            raise ValueError(
                "Comparisons must use the same experiment, prepared data and split"
            )
        common = signature
        identity = (summary["candidate"], summary["seed"])
        if identity in identities:
            raise ValueError("Duplicate candidate/seed prediction")
        identities.add(identity)
        exports.append((summary, predicted, sha256_file(directory / "summary.json")))

    rows, all_arrays = (
        [],
        {
            "z": arrays["z"],
            "reference_sigma": arrays["sigma"],
            "reference_green": reference_green,
            "stored_green": arrays["reference"],
        },
    )
    fig = Figure(figsize=(10, 4), layout="constrained")
    axes = fig.subplots(1, 2)
    for index, (summary, predicted, _) in enumerate(exports):
        results, metrics = compare(
            arrays, predicted, reference_green, oracle_ablation=oracle_ablation
        )
        for row in metrics:
            rows.append(
                {
                    "prediction_index": index,
                    "candidate": summary["candidate"],
                    "model": summary["model"]["name"],
                    "seed": summary["seed"],
                    "split": summary["split"],
                    "group_id": summary["group_id"],
                    "actual_latent_dimension": summary["actual_latent_dimension"],
                    **row,
                }
            )
        all_arrays[f"prediction_{index}_sigma"] = predicted
        all_arrays.update(
            {f"prediction_{index}_{key}": value for key, value in results.items()}
        )
        for ax, delta in zip(
            axes, (predicted - arrays["sigma"], results["full"] - reference_green)
        ):
            diagonal = np.diagonal(delta, axis1=-2, axis2=-1)
            error = np.sqrt(np.mean(abs(diagonal) ** 2, axis=(0, 2)))
            ax.plot(
                arrays["z"].imag,
                error,
                label=f"c{summary['candidate']} {summary['model']['name']} s{summary['seed']}",
            )
    for ax, label in zip(
        axes, ("Sigma RMS error (declared eV)", "Propagated G RMS error (1/eV)")
    ):
        ax.set(xlabel="Positive Matsubara frequency (declared eV)", ylabel=label)
        ax.legend(fontsize=7)
    fig.suptitle(
        f"Conditional single-run pilot; original split: {exports[0][0]['split']}"
    )
    output.mkdir(parents=True)
    write_csv(output / "comparison.csv", rows)
    np.savez_compressed(output / "comparison.npz", **all_arrays)
    fig.savefig(output / "comparison.png", dpi=140)
    result = {
        "phase": "fixed_lattice_material_pilot",
        "source_sha256": contract["source_sha256"],
        "reference_summary_sha256": sha256_file(reference / "summary.json"),
        "reference_contract": contract,
        "predictions": [{"summary": s, "summary_sha256": h} for s, _, h in exports],
        "oracle_ablation": oracle_ablation,
        "single_source_run_count": 1,
        "comparison_status": contract["comparison_status"],
        "convergence_status": "not_assessed",
        "material_generalization": "not_assessed",
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
        "code_sha256": {
            name: sha256_file(Path(__file__).parent / name)
            for name in ("material_pilot.py", "material_reference.py", "lattice.py")
        },
        "artifacts_sha256": {p.name: sha256_file(p) for p in output.iterdir()},
        "limitations": "Fixed mu/DC, no DMFT feedback or density consistency. Diagonal scores only; off-diagonal stored G unavailable. Seeds/channels are not physical samples. Real/imag substitutions use reference Sigma and need not define an analytic causal function. RMS errors do not add. No analytic continuation or real-frequency DOS validation. Existing inspected splits remain exploratory.",
    }
    (output / "summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--predictions", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--oracle-ablation", action="store_true")
    args = parser.parse_args()
    result = run(
        args.reference,
        args.predictions,
        args.output,
        oracle_ablation=args.oracle_ablation,
    )
    print(result["comparison_status"], args.output / "comparison.csv")


if __name__ == "__main__":
    main()
