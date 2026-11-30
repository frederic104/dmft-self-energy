"""Explain single-run versus group-mean validation error without fitting."""

import numpy as np

from .learning.models import decode, encode


def decompose(prediction, target, group_prediction, group_target):
    """Signed complex error identity; squared-error cross terms need not be positive."""
    terms = {
        "group_error": group_prediction - group_target,
        "prediction_shift": prediction - group_prediction,
        "negative_target_shift": group_target - target,
    }
    error = prediction - target
    if not np.allclose(sum(terms.values()), error, atol=1e-12, rtol=1e-12):
        raise ValueError("Error decomposition failed")
    rows = []
    for name, count in (
        ("full", error.shape[-1]),
        ("first_8", min(8, error.shape[-1])),
    ):
        parts = {key: value[..., :count] for key, value in terms.items()}
        row = {"window": name, "frequency_count": count}
        for key, value in parts.items():
            row[key + "_rms"] = float(np.sqrt(np.mean(abs(value) ** 2)))
        cross_sum = 0.0
        keys = list(parts)
        for i, left in enumerate(keys):
            for right in keys[i + 1 :]:
                cross = float(2 * np.mean((parts[left].conj() * parts[right]).real))
                row[f"cross_{left}_{right}"] = cross
                cross_sum += cross
        mse = float(np.mean(abs(error[..., :count]) ** 2))
        row["single_run_rms"] = float(np.sqrt(mse))
        row["mse_identity_residual"] = (
            mse - sum(row[key + "_rms"] ** 2 for key in keys) - cross_sum
        )
        rows.append(row)
    return terms, rows


def diagnose(
    inputs, targets, meshes, records, idx, splits, layout, model, candidate_metrics
):
    """Use the original arithmetic group mean and trained preprocessing only."""
    group = records[idx]["group_id"]
    members = [i for i, record in enumerate(records) if record["group_id"] == group]
    if len(members) < 2:
        raise ValueError("Group diagnostic requires at least two recorded runs")
    for i in members:
        roles = [
            role
            for role in ("train", "validation", "test")
            if i in splits[role]["indices"]
        ]
        if roles != ["validation"]:
            raise ValueError("Group diagnostic requires exclusively validation members")
    for key in (
        "material",
        "beta",
        "input_path",
        "target_path",
        "input_semantics",
        "target_semantics",
    ):
        if len({str(records[i].get(key)) for i in members}) != 1:
            raise ValueError(f"Group metadata differs: {key}")
    if not all(np.array_equal(meshes[idx], meshes[i]) for i in members):
        raise ValueError("Group meshes differ; no interpolation or averaging allowed")
    if not all(np.isfinite(a[members]).all() for a in (inputs, targets, meshes)):
        raise ValueError("Non-finite group inputs, targets or meshes")
    features = np.concatenate([encode(inputs[members]), meshes[members].imag], axis=1)
    if layout["parameter_features"]:
        extra = np.asarray(
            [[records[i][k] for k in layout["parameter_features"]] for i in members],
            dtype=float,
        )
        if not np.isfinite(extra).all():
            raise ValueError("Non-finite physical parameter features")
        features = np.concatenate([features, extra], axis=1)
    position = members.index(idx)
    mean_feature = features.mean(axis=0, keepdims=True)
    # predict(mean input), not mean(predict(each run)), for nonlinear predictors.
    selected_features = np.concatenate(
        [features[position : position + 1], mean_feature]
    )
    predicted = decode(model.predict(selected_features), tuple(layout["target_shape"]))
    if not np.isfinite(predicted).all():
        raise ValueError("Non-finite group prediction")
    group_target = targets[members].mean(axis=0)
    terms, rows = decompose(predicted[0], targets[idx], predicted[1], group_target)
    seed_entries = [
        entry for entry in candidate_metrics["seeds"] if entry["seed"] == model.seed
    ]
    if len(seed_entries) != 1:
        raise ValueError("Candidate seed missing or duplicated")
    group_index = splits["validation"]["groups"].index(group)
    recorded = seed_entries[0]["validation"]["per_group_rmse"][group_index]
    if not np.isclose(rows[0]["group_error_rms"], recorded, rtol=1e-9, atol=1e-12):
        raise ValueError("Recomputed group RMSE differs from saved validation score")
    input_mean = inputs[members].mean(axis=0)
    scaled = model.x_scaler.transform(selected_features)
    summary = {
        "group_id": group,
        "run_count": len(members),
        "members": [
            {
                "source": records[i]["relative_source_path"],
                "source_sha256": records[i]["source_sha256"],
            }
            for i in members
        ],
        "recorded_group_rmse": recorded,
        "selected_input_minus_group_rms_native": float(
            np.sqrt(np.mean(abs(inputs[idx] - input_mean) ** 2))
        ),
        "selected_feature_minus_group_rms_training_scaled": float(
            np.sqrt(np.mean((scaled[0] - scaled[1]) ** 2))
        ),
        "within_group_target_spread_rms_native": float(
            np.sqrt(np.mean(abs(targets[members] - group_target) ** 2))
        ),
        "interpretation": "Arithmetic group mean includes the nominated run, matching the original experiment. Runs are not independent physical states. Spread is not identified as solver noise or convergence error. Native input and Sigma metrics have different units; cross terms use squared native Sigma units. Existing validation reused, no new selection or fitting.",
    }
    arrays = {
        "mesh": meshes[idx],
        "selected_input": inputs[idx],
        "group_input": input_mean,
        "selected_target": targets[idx],
        "group_target": group_target,
        "selected_prediction": predicted[0],
        "group_prediction": predicted[1],
        **terms,
    }
    return summary, arrays, rows
