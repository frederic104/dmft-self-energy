"""Read-only, conditional matrix diagnostics; never a convergence certificate."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import h5py
import numpy as np

from .extraction import UnsupportedSchemaError
from .hdf import read_quantity
from .provenance import sha256_file, software_versions


def _nonnegative(value: float, name: str) -> None:
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


def check_block(
    values: np.ndarray,
    mesh: np.ndarray,
    *,
    atol: float,
    rtol: float,
    mesh_atol: float = 1e-12,
    mesh_rtol: float = 1e-10,
    beta: float | None = None,
) -> dict:
    """Check (frequency,row,column) matrices without modifying the input.

    Under the conventional fermionic resolvent/Sigma convention, sign(omega)
    times (F-F^dagger)/(2i) must be negative semidefinite. This pointwise test
    is necessary, not sufficient for causal interpolation. Tolerances are
    numerical, not statistical confidence intervals or convergence thresholds.
    """
    for name, value in (
        ("atol", atol),
        ("rtol", rtol),
        ("mesh_atol", mesh_atol),
        ("mesh_rtol", mesh_rtol),
    ):
        _nonnegative(value, name)
    values = np.asarray(values, dtype=complex)
    mesh = np.asarray(mesh, dtype=complex)
    if (
        mesh.ndim != 1
        or not mesh.size
        or not np.isfinite(mesh).all()
        or not np.allclose(mesh.real, 0, atol=mesh_atol, rtol=0)
        or np.any(mesh.imag == 0)
        or np.any(np.diff(mesh.imag) <= 0)
    ):
        raise ValueError("Need finite, ordered, nonzero imaginary frequencies")
    if (
        values.ndim != 3
        or values.shape[0] != mesh.size
        or values.shape[1] != values.shape[2]
        or values.shape[1] == 0
        or not np.isfinite(values).all()
    ):
        raise ValueError("Need finite (frequency,row,column) square matrices")
    if beta is not None and (not np.isfinite(beta) or beta <= 0):
        raise ValueError("beta must be finite and positive in reciprocal native units")

    omega = mesh.imag
    positive = np.flatnonzero(omega > 0)
    negative = np.flatnonzero(omega < 0)
    adjoint = values.conj().swapaxes(-1, -2)
    imaginary = (values - adjoint) / (2j)
    eigenvalues = np.linalg.eigvalsh(imaginary * np.sign(omega)[:, None, None])
    maxima = eigenvalues[:, -1]
    thresholds = atol + rtol * np.max(np.abs(eigenvalues), axis=-1)
    signs = {}
    for label, indices in (("positive", positive), ("negative", negative)):
        if not indices.size:
            signs[label] = {"status": "not_assessed", "frequency_count": 0}
            continue
        worst = int(indices[np.argmax(maxima[indices] - thresholds[indices])])
        violations = int(np.count_nonzero(maxima[indices] > thresholds[indices]))
        signs[label] = {
            "status": "violation" if violations else "within_tolerance",
            "frequency_count": int(indices.size),
            "violating_frequency_count": violations,
            "max_eigenvalue": float(np.max(maxima[indices])),
            "worst_excess_index": worst,
            "worst_excess_omega": float(omega[worst]),
            "eigenvalue_at_worst_excess": float(maxima[worst]),
            "threshold_at_worst_excess": float(thresholds[worst]),
        }

    # Pair only actually present points. Do not synthesize negative-frequency data.
    pairs, used = [], set()
    for index in positive:
        target = -omega[index]
        tolerance = mesh_atol + mesh_rtol * abs(target)
        lo, hi = np.searchsorted(
            omega, [target - tolerance, target + tolerance], side="left"
        )
        if hi < len(omega) and omega[hi] == target + tolerance:
            hi += 1
        matches = [j for j in range(lo, hi) if omega[j] < 0]
        if len(matches) > 1 or (matches and matches[0] in used):
            raise ValueError(
                "Ambiguous +/- frequency pairing at declared mesh tolerance"
            )
        if matches:
            pairs.append((int(index), matches[0]))
            used.add(matches[0])
    symmetry = {
        "status": "not_assessed",
        "pair_count": len(pairs),
        "unpaired_positive_count": int(len(positive) - len(pairs)),
        "unpaired_negative_count": int(len(negative) - len(pairs)),
        "coverage": "complete" if len(pairs) * 2 == len(omega) else "partial",
        "note": "Stored pairs only; producer-imposed symmetry is not independent evidence.",
    }
    if pairs:
        pos, neg = np.asarray(pairs).T
        residual = np.linalg.norm(values[neg] - adjoint[pos], axis=(-2, -1))
        scale = np.maximum(
            np.linalg.norm(values[neg], axis=(-2, -1)),
            np.linalg.norm(values[pos], axis=(-2, -1)),
        )
        threshold = atol + rtol * scale
        worst = int(np.argmax(residual - threshold))
        violations = int(np.count_nonzero(residual > threshold))
        symmetry.update(
            {
                "status": "violation" if violations else "within_tolerance",
                "violating_pair_count": violations,
                "max_frobenius_residual": float(np.max(residual)),
                "worst_excess_positive_omega": float(omega[pos[worst]]),
                "residual_at_worst_excess": float(residual[worst]),
                "threshold_at_worst_excess": float(threshold[worst]),
            }
        )

    grid = {"status": "not_assessed", "declared_beta": beta}
    if beta is not None:
        indices = np.rint((omega * beta / np.pi - 1) / 2)
        expected = (2 * indices + 1) * np.pi / beta
        residual = np.abs(omega - expected)
        violations = int(
            np.count_nonzero(residual > mesh_atol + mesh_rtol * np.abs(expected))
        )
        grid.update(
            {
                "status": "violation" if violations else "within_tolerance",
                "violating_frequency_count": violations,
                "max_abs_frequency_residual": float(np.max(residual)),
                "distinct_index_count": int(np.unique(indices).size),
                "note": "Conditional on declared beta/units; metadata reconstruction is not an independent temperature check.",
            }
        )
    return {
        "matrix_size": values.shape[1],
        "frequency_count": len(omega),
        "omega_min": float(omega[0]),
        "omega_max": float(omega[-1]),
        "sign_condition": signs,
        "adjoint_symmetry": symmetry,
        "fermionic_grid": grid,
    }


def audit_file(
    source: Path,
    paths: list[str],
    *,
    expected_sha256: str,
    atol: float,
    rtol: float,
    beta: float | None = None,
    mesh_atol: float = 1e-12,
    mesh_rtol: float = 1e-10,
) -> dict:
    """Inspect one nominated file and explicit quantities; retain read failures."""
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Select distinct, explicit HDF5 quantity paths")
    digest = sha256_file(source)
    if digest != expected_sha256.lower():
        raise ValueError("Source SHA-256 differs from nominated reference")
    tolerances = {
        "atol": atol,
        "rtol": rtol,
        "mesh_atol": mesh_atol,
        "mesh_rtol": mesh_rtol,
    }
    for name, value in tolerances.items():
        _nonnegative(value, name)
    if beta is not None and (not np.isfinite(beta) or beta <= 0):
        raise ValueError("beta must be finite and positive")
    report = {
        "schema_version": 1,
        "source": source.name,
        "source_sha256": digest,
        "software": {"python": platform.python_version(), **software_versions()},
        "implementation_sha256": {
            name: sha256_file(Path(__file__).with_name(name))
            for name in ("matsubara_checks.py", "hdf.py", "extraction.py")
        },
        "tolerances": tolerances,
        "declared_beta": beta,
        "interpretation": "Conditional necessary-condition diagnostics in native units; conventional fermionic Green/self-energy sign and compatible matrix basis assumed, not established by path names. No convergence, input-semantics, moment, causal-continuation or spectral-accuracy certification.",
        "convergence_status": "not_assessed",
        "input_semantics": "unresolved",
        "quantities": [],
    }
    with h5py.File(source, "r") as handle:
        for path in paths:
            entry = {"path": path}
            try:
                quantity = read_quantity(handle, path, None)
                entry.update(
                    {
                        "status": "observed",
                        "blocks": [
                            {
                                "label": label,
                                "data_path": quantity.paths[i],
                                "mesh_metadata": quantity.mesh_metadata[i],
                                **check_block(
                                    np.moveaxis(quantity.values[i], -1, 0),
                                    quantity.mesh,
                                    beta=beta,
                                    **tolerances,
                                ),
                            }
                            for i, label in enumerate(quantity.blocks)
                        ],
                    }
                )
            except (UnsupportedSchemaError, ValueError, np.linalg.LinAlgError) as error:
                entry.update({"status": "error", "error": str(error)})
            report["quantities"].append(entry)
    report["read_error_count"] = sum(
        entry["status"] == "error" for entry in report["quantities"]
    )
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--quantity", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--atol",
        type=float,
        required=True,
        help="Absolute diagnostic tolerance in native quantity units",
    )
    parser.add_argument("--rtol", type=float, required=True)
    parser.add_argument("--mesh-atol", type=float, default=1e-12)
    parser.add_argument("--mesh-rtol", type=float, default=1e-10)
    parser.add_argument(
        "--beta",
        type=float,
        help="Optional declared beta in reciprocal native mesh units",
    )
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output exists; choose a new path to preserve evidence")
    try:
        report = audit_file(
            args.source,
            args.quantity,
            expected_sha256=args.source_sha256,
            atol=args.atol,
            rtol=args.rtol,
            beta=args.beta,
            mesh_atol=args.mesh_atol,
            mesh_rtol=args.mesh_rtol,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        f"Saved {args.output}; read errors={report['read_error_count']}. "
        "No physical convergence verdict."
    )
    if report["read_error_count"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
