"""Reproducible baseline selection with a separate, held-out final test set."""

from __future__ import annotations

import importlib.metadata
import platform
import subprocess
import warnings
from pathlib import Path

import joblib
import numpy as np

from ..provenance import sha256_file
from .data import load_json, quantity_pairs, write_json
from .models import Baseline, decode, encode
from .splits import aggregate_groups, blocked_partition


def inference_code_hashes():
    """Freeze feature construction, grouping, decoding and prediction behavior."""
    directory = Path(__file__).parent
    return {
        name: sha256_file(directory / name)
        for name in ("experiment.py", "models.py", "splits.py")
    }


def error_metrics(
    predicted: np.ndarray, reference: np.ndarray, low_count=10, floor=1e-12
) -> dict:
    if (
        predicted.shape != reference.shape
        or predicted.ndim < 2
        or not predicted.size
        or not np.isfinite(predicted).all()
        or not np.isfinite(reference).all()
    ):
        raise ValueError("Metrics require finite, nonempty, identically shaped arrays")
    difference = np.abs(predicted - reference)
    per_sample = np.sqrt(np.mean(difference**2, axis=tuple(range(1, difference.ndim))))
    denominator = np.sqrt(np.mean(np.abs(reference) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(difference**2))),
        "mae": float(difference.mean()),
        "max_abs": float(difference.max()),
        "relative_rms": float(
            np.sqrt(np.mean(difference**2)) / max(denominator, floor)
        ),
        "imaginary_rmse": float(
            np.sqrt(np.mean((predicted.imag - reference.imag) ** 2))
        ),
        "low_frequency_rmse": float(np.sqrt(np.mean(difference[..., :low_count] ** 2))),
        "upper_window_rmse": float(np.sqrt(np.mean(difference[..., -low_count:] ** 2))),
        "per_group_rmse": per_sample.tolist(),
        "relative_rms_floor": floor,
        "low_upper_window_count": min(low_count, predicted.shape[-1]),
    }


def causality_metrics(values: np.ndarray, tolerance=1e-10) -> dict:
    matrices = np.moveaxis(values, -1, -3)
    antihermitian = (matrices - matrices.swapaxes(-1, -2).conj()) / (2j)
    eigenvalues = np.linalg.eigvalsh(antihermitian)
    return {
        "positive_imaginary_eigenvalue_fraction": float(
            np.mean(eigenvalues > tolerance)
        ),
        "maximum_positive_imaginary_eigenvalue": float(max(0, eigenvalues.max())),
        "tolerance": tolerance,
        "scope": "necessary_Matsubara_matrix_sign_check_only",
    }


def _prepared_data(config, root, *, require_test, roles, frozen_arrays_sha256=None):
    """Validate one immutable prepared snapshot; aggregate only requested roles."""
    prepared = (root / config["prepared"]).resolve()
    manifest = load_json(prepared / "manifest.json")
    arrays_sha256 = sha256_file(prepared / "arrays.npz")
    if frozen_arrays_sha256 is not None and arrays_sha256 != frozen_arrays_sha256:
        raise ValueError("Frozen prepared data changed: arrays.npz")
    if arrays_sha256 != manifest.get("arrays_sha256"):
        raise ValueError("Prepared arrays checksum differs from the manifest")
    with np.load(prepared / "arrays.npz", allow_pickle=False) as stored:
        x, y, meshes = stored["inputs"], stored["targets"], stored["meshes"]
    records = manifest["records"]
    if manifest["task"] != config.get("task", "exploratory"):
        raise ValueError("Training task must match the prepared manifest task")
    prepared_config = manifest.get("config", {})
    for key, default in (("selection", {}), ("positive_frequency_count", 64)):
        if prepared_config.get(key, default) != config.get(key, default):
            raise ValueError(
                f"Training {key} differs from prepared data; prepare again"
            )
    for key in ("input_semantics", "target_semantics"):
        if len({r.get(key) or "unresolved" for r in records}) > 1:
            raise ValueError(f"Use separate experiments for different {key}")
    if (
        len(x) != len(records)
        or len(y) != len(records)
        or meshes.ndim != 2
        or len(meshes) != len(records)
        or x.ndim != 5
        or y.ndim != 5
        or x.shape[-1] != meshes.shape[-1]
        or y.shape[-1] != meshes.shape[-1]
    ):
        raise ValueError("Prepared arrays and manifest sample counts differ")
    splits = blocked_partition(records, config["split"], require_test=require_test)
    evaluated_indices = [i for role in roles for i in splits[role]]
    if not all(np.isfinite(a[evaluated_indices]).all() for a in (x, y, meshes)):
        raise ValueError("Non-finite arrays in the requested evaluation partitions")
    # Exact paired duplicates cannot provide an independent evaluation.
    for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        keys_left = {records[i]["pair_payload_sha256"] for i in splits[left]}
        keys_right = {records[i]["pair_payload_sha256"] for i in splits[right]}
        if keys_left & keys_right:
            raise ValueError("Exact paired payload replica crosses split boundaries")
    # Grid information accompanies each curve, allowing explicitly conditioned beta studies.
    features = np.concatenate([encode(x), meshes.imag], axis=1)
    parameter_features = config.get("parameter_features", [])
    if set(parameter_features) & {"nwarmup", "seed", "iteration", "n_cycles", "run_id"}:
        raise ValueError("Solver settings and replica labels are not physical features")
    if parameter_features:
        parameters = np.array(
            [[r[key] for key in parameter_features] for r in records], dtype=float
        )
        if not np.isfinite(parameters).all():
            raise ValueError(
                "Parameter features must be explicitly supplied finite numbers"
            )
        features = np.concatenate([features, parameters], axis=1)
    for indices in splits.values():
        for group in {records[i]["group_id"] for i in indices}:
            member_meshes = meshes[
                [i for i in indices if records[i]["group_id"] == group]
            ]
            if not all(np.array_equal(member_meshes[0], m) for m in member_meshes):
                raise ValueError("Cannot average replicas on different meshes")
            members = [records[i] for i in indices if records[i]["group_id"] == group]
            for key in [
                "material",
                "beta",
                "input_semantics",
                "target_semantics",
                "input_path",
                "target_path",
                *parameter_features,
            ]:
                if len({str(r.get(key)) for r in members}) != 1:
                    raise ValueError(f"Inconsistent {key} within replica group {group}")
    grouped = {
        role: aggregate_groups(features, y, records, splits[role]) for role in roles
    }
    return prepared, manifest, records, x, y, meshes, splits, grouped


def _metric_options(config):
    evaluation = config.get("evaluation", {})
    options = {
        "low_count": evaluation.get("low_frequency_count", 10),
        "floor": evaluation.get("relative_rms_floor", 1e-12),
    }
    if (
        type(options["low_count"]) is not int
        or options["low_count"] < 1
        or not np.isfinite(options["floor"])
        or options["floor"] <= 0
    ):
        raise ValueError(
            "Evaluation frequency count and finite RMS floor must be positive"
        )
    return options


def _score_test(models, seeds, grouped, meshes, records, splits, output, options):
    test_x, test_y, test_groups = grouped["test"]
    test_mesh = np.stack(
        [
            meshes[next(i for i in splits["test"] if records[i]["group_id"] == group)]
            for group in test_groups
        ]
    )
    tests = []
    for seed, model in zip(seeds, models, strict=True):
        prediction = decode(model.predict(test_x), test_y.shape[1:])
        errors = error_metrics(prediction, test_y, **options)
        np.savez_compressed(
            output / f"test_predictions_seed_{seed}.npz",
            predicted=prediction,
            reference=test_y,
            groups=np.asarray(test_groups),
            meshes=test_mesh,
        )
        tests.append(
            {
                "seed": seed,
                "errors": errors,
                "prediction_causality": causality_metrics(prediction),
                "reference_causality": causality_metrics(test_y),
            }
        )
    return tests


def run_experiment(config: dict, root: Path, *, validation_only: bool = True) -> dict:
    """Fit/select on development data; legacy combined scoring is explicit opt-in."""
    output = (root / config["experiment"]).resolve()
    if output.exists():
        raise FileExistsError(f"Use a new experiment directory: {output}")
    roles = (
        ("train", "validation") if validation_only else ("train", "validation", "test")
    )
    prepared, manifest, records, x, y, meshes, splits, grouped = _prepared_data(
        config, root, require_test=not validation_only, roles=roles
    )
    parameter_features = config.get("parameter_features", [])
    train_x, train_y, _ = grouped["train"]
    validation_x, validation_y, _ = grouped["validation"]
    candidates = config.get(
        "models",
        [
            {"name": "mean"},
            {"name": "nearest"},
            {"name": "pca_ridge", "latent_dimension": 4, "alpha": 1.0},
        ],
    )
    if not candidates:
        raise ValueError("Specify at least one model")
    seeds = config.get("seeds", [0])
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Specify distinct seeds")
    metric_options = _metric_options(config)
    output.mkdir(parents=True)
    write_json(output / "config.json", config)
    write_json(
        output / "feature_layout.json",
        {
            "input_shape": list(x.shape[1:]),
            "target_shape": list(y.shape[1:]),
            "input_blocks": manifest["input_blocks"],
            "target_blocks": manifest["target_blocks"],
            "order": "flattened_complex_input_real_then_imag_then_positive_omega_then_parameters",
            "parameter_features": parameter_features,
        },
    )
    write_json(
        output / "splits.json",
        {
            role: {
                "indices": indices,
                "groups": list(dict.fromkeys(records[i]["group_id"] for i in indices)),
                "sources": [records[i]["relative_source_path"] for i in indices],
            }
            for role, indices in splits.items()
        },
    )
    scores, fitted, validation_predictions = [], [], []
    for index, specification in enumerate(candidates):
        seed_scores, models, predictions = [], [], []
        for seed in seeds:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = Baseline(specification, seed).fit(train_x, encode(train_y))
            model.task = manifest["task"]
            model.input_semantics = records[0].get("input_semantics", "unresolved")
            model.target_shape = y.shape[1:]
            model.training_groups = grouped["train"][2]
            prediction = decode(model.predict(validation_x), y.shape[1:])
            predictions.append(prediction)
            metrics = error_metrics(prediction, validation_y, **metric_options)
            if model.pca is not None:
                projected = model.pca.inverse_transform(
                    model.pca.transform(model.y_scaler.transform(encode(validation_y)))
                )
                reconstructed = decode(
                    model.y_scaler.inverse_transform(projected), y.shape[1:]
                )
                metrics["representation_only_rmse"] = error_metrics(
                    reconstructed, validation_y, **metric_options
                )["rmse"]
            joblib.dump(model, output / f"candidate_{index}_seed_{seed}.joblib")
            seed_scores.append(
                {
                    "seed": seed,
                    "validation": metrics,
                    "actual_latent_dimension": getattr(model, "actual_dimension", None),
                    "warnings": [str(item.message) for item in caught],
                }
            )
            models.append(model)
        scores.append(
            {
                "specification": specification,
                "seeds": seed_scores,
                "validation_rmse": float(
                    np.mean([s["validation"]["rmse"] for s in seed_scores])
                ),
            }
        )
        fitted.append(models)
        validation_predictions.append(predictions)
    selected = min(range(len(scores)), key=lambda i: scores[i]["validation_rmse"])
    validation_mesh = np.stack(
        [
            meshes[
                next(i for i in splits["validation"] if records[i]["group_id"] == group)
            ]
            for group in grouped["validation"][2]
        ]
    )
    for seed, prediction in zip(seeds, validation_predictions[selected], strict=True):
        np.savez_compressed(
            output / f"validation_predictions_seed_{seed}.npz",
            predicted=prediction,
            reference=validation_y,
            groups=np.asarray(grouped["validation"][2]),
            meshes=validation_mesh,
        )
    test_groups = list(dict.fromkeys(records[i]["group_id"] for i in splits["test"]))
    tests = []
    if not validation_only:
        tests = _score_test(
            fitted[selected],
            seeds,
            grouped,
            meshes,
            records,
            splits,
            output,
            metric_options,
        )
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=root, text=True
            )
        )
    except (OSError, subprocess.CalledProcessError):
        revision = "unknown"
        dirty = None
    report = {
        "status": "completed",
        "task": manifest["task"],
        "interpretation": manifest["interpretation"],
        "quantity_pairs": quantity_pairs(records),
        "aggregation": "arithmetic_mean_of_runs_per_reviewed_group",
        "declared_assumptions": config.get("assumptions", []),
        "input_semantics": sorted(
            {r.get("input_semantics", "unresolved") for r in records}
        ),
        "sample_count": len(records),
        "group_count": manifest["group_count"],
        "candidates": scores,
        "selected_candidate": selected,
        "test_groups": test_groups,
        "test": tests,
        "validation": [
            {"seed": entry["seed"], "errors": entry["validation"]}
            for entry in scores[selected]["seeds"]
        ],
        "test_status": "deferred" if validation_only else "legacy_combined_evaluation",
        "prepared_manifest_sha256": sha256_file(prepared / "manifest.json"),
        "prepared_arrays_sha256": sha256_file(prepared / "arrays.npz"),
        "git_revision": revision,
        "git_dirty": dirty,
        "python": platform.python_version(),
        "versions": {
            p: importlib.metadata.version(p)
            for p in ["numpy", "h5py", "scikit-learn", "joblib"]
        },
        "limitations": [
            "Group counts depend on supplied metadata; uncertainty is not a QMC error bar.",
            "Sign checks alone do not establish causality, spectral accuracy, or filling.",
            "Real-frequency spectra and lattice DOS are not evaluated.",
        ],
    }
    write_json(output / "metrics.json", report)
    write_json(
        output / "selection.json",
        {
            "schema_version": 2,
            "inference_code_sha256": inference_code_hashes(),
            "validation_only": validation_only,
            "selected_candidate": selected,
            "prepared": str(prepared),
            "prepared_manifest_sha256": report["prepared_manifest_sha256"],
            "prepared_arrays_sha256": report["prepared_arrays_sha256"],
            "files_sha256": {
                name: sha256_file(output / name)
                for name in (
                    "config.json",
                    "metrics.json",
                    "splits.json",
                    "feature_layout.json",
                )
                + tuple(f"validation_predictions_seed_{seed}.npz" for seed in seeds)
            },
            "checkpoints": [
                {
                    "seed": seed,
                    "file": f"candidate_{selected}_seed_{seed}.joblib",
                    "sha256": sha256_file(
                        output / f"candidate_{selected}_seed_{seed}.joblib"
                    ),
                }
                for seed in seeds
            ],
            "provenance_note": "Hashes detect changes; they are not authenticated signatures.",
        },
    )
    return report


def evaluate_test(experiment: Path, output: Path) -> dict:
    """Evaluate the frozen validation winner without fitting or changing selection.

    Only use trusted local joblib checkpoints. A separate invocation does not
    establish that the holdout was previously unseen or physically independent.
    """
    experiment, output = Path(experiment).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a new test output directory: {output}")
    selection = load_json(experiment / "selection.json")
    if (
        selection.get("schema_version") != 2
        or selection.get("validation_only") is not True
    ):
        raise ValueError(
            "Requires a schema-2 frozen validation-only experiment; do not relabel old selections"
        )
    if selection.get("inference_code_sha256") != inference_code_hashes():
        raise ValueError(
            "Frozen inference code changed; use the original code revision"
        )
    required_files = {
        "config.json",
        "metrics.json",
        "splits.json",
        "feature_layout.json",
    }
    if not required_files.issubset(selection.get("files_sha256", {})):
        raise ValueError("Frozen selection is missing required artifact hashes")
    for name, expected in selection["files_sha256"].items():
        if sha256_file(experiment / name) != expected:
            raise ValueError(f"Frozen experiment changed: {name}")
    metrics = load_json(experiment / "metrics.json")
    selected = metrics["selected_candidate"]
    expected_seeds = [
        entry["seed"] for entry in metrics["candidates"][selected]["seeds"]
    ]
    if not {
        f"validation_predictions_seed_{seed}.npz" for seed in expected_seeds
    }.issubset(selection["files_sha256"]):
        raise ValueError("Frozen selection is missing validation prediction hashes")
    if (
        selection["selected_candidate"] != selected
        or [entry["seed"] for entry in selection["checkpoints"]] != expected_seeds
        or any(
            entry["file"] != f"candidate_{selected}_seed_{entry['seed']}.joblib"
            for entry in selection["checkpoints"]
        )
    ):
        raise ValueError(
            "Frozen selection differs from validation-selected candidate/seeds"
        )
    prepared = Path(selection["prepared"])
    if sha256_file(prepared / "manifest.json") != selection["prepared_manifest_sha256"]:
        raise ValueError("Frozen prepared data changed: manifest.json")
    config = load_json(experiment / "config.json")
    config["prepared"] = str(prepared)
    _, manifest, records, _, y, meshes, splits, grouped = _prepared_data(
        config,
        experiment,
        require_test=True,
        roles=("test",),
        frozen_arrays_sha256=selection["prepared_arrays_sha256"],
    )
    checkpoints = selection["checkpoints"]
    for entry in checkpoints:
        if sha256_file(experiment / entry["file"]) != entry["sha256"]:
            raise ValueError(f"Frozen checkpoint changed: {entry['file']}")
    models = [joblib.load(experiment / entry["file"]) for entry in checkpoints]
    trained_groups = list(
        dict.fromkeys(records[i]["group_id"] for i in splits["train"])
    )
    for entry, model in zip(checkpoints, models, strict=True):
        if (
            model.seed != entry["seed"]
            or model.specification != metrics["candidates"][selected]["specification"]
            or tuple(model.target_shape) != y.shape[1:]
            or model.training_groups != trained_groups
            or model.task != manifest["task"]
        ):
            raise ValueError("Checkpoint metadata differs from the frozen experiment")
    output.mkdir(parents=True)
    tests = _score_test(
        models,
        [entry["seed"] for entry in checkpoints],
        grouped,
        meshes,
        records,
        splits,
        output,
        _metric_options(config),
    )
    report = {
        "status": "completed",
        "phase": "frozen_holdout_evaluation",
        "selected_candidate": selection["selected_candidate"],
        "selection_sha256": sha256_file(experiment / "selection.json"),
        "prepared_manifest_sha256": selection["prepared_manifest_sha256"],
        "prepared_arrays_sha256": selection["prepared_arrays_sha256"],
        "checkpoints": checkpoints,
        "test_groups": grouped["test"][2],
        "test": tests,
        "refit": False,
        "task": metrics["task"],
        "scientific_interpretation": metrics["interpretation"],
        "quantity_pairs": metrics["quantity_pairs"],
        "input_semantics": metrics["input_semantics"],
        "target_semantics": sorted(
            {r.get("target_semantics") or "unresolved" for r in records}
        ),
        "declared_assumptions": metrics["declared_assumptions"],
        "aggregation": metrics["aggregation"],
        "selected_model": metrics["candidates"][selected],
        "evaluation_options": _metric_options(config),
        "test_run_count": len(splits["test"]),
        "test_group_count": len(grouped["test"][2]),
        "target_convergence_statuses": sorted(
            {
                records[i].get("convergence_status", "not_assessed")
                for i in splits["test"]
            }
        ),
        "limitations": metrics["limitations"],
        "inference_code_sha256": selection["inference_code_sha256"],
        "artifacts_sha256": {
            f"test_predictions_seed_{entry['seed']}.npz": sha256_file(
                output / f"test_predictions_seed_{entry['seed']}.npz"
            )
            for entry in checkpoints
        },
        "python": platform.python_version(),
        "versions": {
            p: importlib.metadata.version(p)
            for p in ("numpy", "scikit-learn", "joblib")
        },
        "evaluation_code_sha256": sha256_file(Path(__file__)),
        "holdout_independence": "not_certified_by_this_command",
        "interpretation": "Previously inspected CVO/BVO remain exploratory. Separate execution does not create a new blind test.",
    }
    write_json(output / "metrics.json", report)
    return report
