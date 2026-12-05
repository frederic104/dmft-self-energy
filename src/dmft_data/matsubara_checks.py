"""Read-only, conditional matrix diagnostics; never a convergence certificate."""

from __future__ import annotations

import argparse
import json
import platform
import re
from pathlib import Path

import h5py
import numpy as np

from .extraction import UnsupportedSchemaError
from .hdf import read_quantity
from .provenance import sha256_file, software_versions


def moment_inventory(handle: h5py.File) -> dict:
    """Name-based discovery only: no moment payloads, decoding or stage inference."""
    pattern = re.compile(
        r"moment|hartree|density|occup|h_int|interaction|kanamori|gf_struct|"
        r"block_structure|basis|tail|(?:^|[/_])(u|j|u_int|j_hund|occ|n_imp)(?:$|[/_])",
        re.IGNORECASE,
    )
    candidates = []

    def visit(name, obj):
        attributes = [str(key) for key in obj.attrs if pattern.search(str(key))]
        if not pattern.search(name) and not attributes:
            return
        item = {"path": "/" + name, "candidate_attributes": attributes}
        if isinstance(obj, h5py.Dataset):
            item.update(
                kind="dataset",
                shape=list(obj.shape) if obj.shape is not None else None,
                dtype=str(obj.dtype),
            )
        else:
            item["kind"] = "group"
        candidates.append(item)

    visit("", handle)
    handle.visititems(visit)
    return {
        "status": "name_candidates_found" if candidates else "no_name_candidates",
        "candidates": candidates,
        "interpretation": "Names/shapes/attribute names only; no values or stage assignments inspected. No matches does not prove absence under other names. density_required is not a measured correlated occupation. Stored moments may have been imposed in tail processing and need provenance review before independent comparison.",
    }


def green_normalization(values, mesh, windows, expected_m0=None):
    """Fit zG with real diagonal moments; describe window dependence, no verdict.

    Windows are one-based inclusive positions on the positive mesh. Fit a scaled
    polynomial in 1/z of degree 2 and 3; the intercept is the estimated M0.
    Do not fix it to unity or to the conditional projector expectation.
    These degrees share real-part powers 0 and 2, so they do not assess M0's
    sensitivity to omitted higher even powers.
    """
    values, mesh = np.asarray(values), np.asarray(mesh)
    if (
        values.ndim != 1
        or mesh.ndim != 1
        or values.shape != mesh.shape
        or not np.isfinite(values).all()
        or not np.isfinite(mesh).all()
        or not np.allclose(mesh.real, 0, atol=1e-14, rtol=0)
    ):
        raise ValueError("Need finite scalar Green values and imaginary mesh")
    positive = mesh.imag > 0
    z, g = mesh[positive], values[positive]
    if not z.size or np.any(np.diff(z.imag) <= 0) or not windows:
        raise ValueError("Need ordered positive frequencies and explicit tail windows")
    rows = []
    for start, stop in windows:
        if start < 1 or stop > len(z) or stop - start + 1 < 8:
            raise ValueError(
                "Tail windows need at least 8 available points; no clipping"
            )
        zz, gg = z[start - 1 : stop], g[start - 1 : stop]
        scale = float(np.sqrt(zz[0].imag * zz[-1].imag))
        target = zz * gg
        for degree in (2, 3):
            design = (scale / zz[:, None]) ** np.arange(degree + 1)
            a = np.concatenate([design.real, design.imag])
            b = np.concatenate([target.real, target.imag])
            coeff, _, rank, singular = np.linalg.lstsq(a, b, rcond=None)
            if rank != degree + 1 or not np.isfinite(coeff).all():
                raise ValueError("Rank-deficient or non-finite tail fit")
            fitted = design @ coeff
            rows.append(
                {
                    "start_positive_index": start,
                    "stop_positive_index": stop,
                    "omega_min": float(zz[0].imag),
                    "omega_max": float(zz[-1].imag),
                    "degree_in_inverse_z": degree,
                    "frequency_scale": scale,
                    "estimated_m0": float(coeff[0]),
                    "conditional_m0_difference": None
                    if expected_m0 is None
                    else float(coeff[0] - expected_m0),
                    "zg_fit_complex_rms": float(
                        np.sqrt(np.mean(abs(fitted - target) ** 2))
                    ),
                    "design_condition_number": float(singular[0] / singular[-1]),
                    "max_abs_zg_minus_conditional_m0": None
                    if expected_m0 is None
                    else float(np.max(abs(target - expected_m0))),
                }
            )
    estimates = [row["estimated_m0"] for row in rows]
    return {
        "status": "observed",
        "positive_frequency_count": len(z),
        "conditional_expected_m0": expected_m0,
        "m0_window_order_spread": max(estimates) - min(estimates),
        "m0_order_sensitivity": {
            "status": "not_assessed",
            "real_part_inverse_z_powers": [0, 2],
            "reason": "With real coefficients on the imaginary axis, degrees 2 and 3 use the same even-power real-part basis. Adding the imaginary 1/z^3 term does not independently test M0 truncation bias. The legacy spread field describes the range across supplied fits, not an uncertainty bound.",
        },
        "fits": rows,
        "interpretation": "Scalar diagonal Green hypothesis; finite-window fits, not independently measured moments. Spread/residuals are descriptive, not confidence intervals, convergence or an asymptotic-regime certificate.",
    }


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
    tail_config: Path | None = None,
    tail_windows: list[tuple[int, int]] | None = None,
) -> dict:
    """Inspect one nominated file and explicit quantities; retain read failures."""
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Select distinct, explicit HDF5 quantity paths")
    if (tail_config is None) != (tail_windows is None):
        raise ValueError("Supply both tail_config and explicit tail_windows")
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
    expected = {}
    reference_error = 0
    if tail_config is not None:
        import yaml

        from .material_reference import (
            contract_status,
            projector_normalization,
            read_archive,
        )

        config = yaml.safe_load(tail_config.read_text(encoding="utf-8"))
        if config["source_sha256"] != digest:
            raise ValueError("Material config nominates a different source SHA-256")
        report.update(
            {
                "mode": "green_normalization_and_moment_inventory",
                "tail_fit_policy": "Declared quantities are treated as scalar Green functions. Fit degrees 2 and 3 in every declared window; no model selection, renormalization, pass threshold or use of atol/rtol for tail fits.",
                "tail_windows": tail_windows,
                "material_config_sha256": sha256_file(tail_config),
                "material_definitions": config["definitions"],
                "material_scales": config["scales"],
                "block_mapping": config["blocks"],
                "sigma_moment_comparison": {
                    "status": "not_assessed",
                    "reason": "Inventory first; requires reviewed moment origin, basis, interaction, density and stage. No Sigma-infinity or occupancy inferred.",
                },
            }
        )
        report["implementation_sha256"].update(
            {
                name: sha256_file(Path(__file__).with_name(name))
                for name in ("material_reference.py", "lattice.py", "physics.py")
            }
        )
        try:
            unresolved = contract_status(config, exploratory=True)
            arrays, _ = read_archive(source, config)
            m0 = projector_normalization(arrays)
            if np.max(abs(m0.imag.diagonal())) > 1e-10:
                raise ValueError("Projected normalization has complex diagonal")
            expected = {
                name: float(m0[j, j].real)
                for names in config["blocks"].values()
                for j, name in enumerate(names)
            }
            report["normalization_reference"] = {
                "status": "conditional",
                "unverified_contract": unresolved,
                "quantity_path": config["paths"]["reference"],
                "m0_real": m0.real.tolist(),
                "m0_imag": m0.imag.tolist(),
                "max_abs_m0_minus_identity": float(np.max(abs(m0 - np.eye(len(m0))))),
                "interpretation": "Active-band sum of weighted P P-dagger, archive symmetry then local rotation. Compare stored diagonal entries only under declared basis/block mapping. G0-1 has no assigned expectation. No unit conversion or renormalization of zG.",
            }
        except (OSError, KeyError, ValueError) as error:
            report["normalization_reference"] = {"status": "error", "error": str(error)}
            reference_error = 1
    with h5py.File(source, "r") as handle:
        if tail_config is not None:
            report["moment_inventory"] = moment_inventory(handle)
        for path in paths:
            entry = {"path": path}
            try:
                quantity = read_quantity(handle, path, None)
                if tail_config is not None:
                    if quantity.values.shape[1:3] != (1, 1):
                        raise ValueError(
                            "Tail mode requires stored scalar Green blocks"
                        )
                    entry.update(
                        status="observed",
                        blocks=[
                            {
                                "label": label,
                                "data_path": quantity.paths[i],
                                "mesh_metadata": quantity.mesh_metadata[i],
                                **green_normalization(
                                    quantity.values[i, 0, 0],
                                    quantity.mesh,
                                    tail_windows,
                                    expected.get(label)
                                    if path == config["paths"]["reference"]
                                    else None,
                                ),
                            }
                            for i, label in enumerate(quantity.blocks)
                        ],
                    )
                    report["quantities"].append(entry)
                    continue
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
    report["read_error_count"] = reference_error + sum(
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
        "--tail-config",
        type=Path,
        help="Instead of sign checks, inventory moments and fit Green normalization using this conditional material config; --quantity must name Green functions",
    )
    parser.add_argument(
        "--tail-window",
        action="append",
        help="One-based inclusive positive-mesh window START:STOP; repeat",
    )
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
        windows = None
        if args.tail_window is not None:
            windows = [
                tuple(map(int, window.split(":"))) for window in args.tail_window
            ]
            if any(len(window) != 2 for window in windows):
                raise ValueError("Tail window must be START:STOP")
        report = audit_file(
            args.source,
            args.quantity,
            expected_sha256=args.source_sha256,
            atol=args.atol,
            rtol=args.rtol,
            beta=args.beta,
            mesh_atol=args.mesh_atol,
            mesh_rtol=args.mesh_rtol,
            tail_config=args.tail_config,
            tail_windows=windows,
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
