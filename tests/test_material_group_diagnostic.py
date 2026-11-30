"""Error identities and reproduction of the original grouped validation task."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from test_learning import setup_experiment

from dmft_data.learning.data import prepare
from dmft_data.learning.experiment import run_experiment
from dmft_data.material_group_diagnostic import decompose, diagnose
from dmft_data.material_prediction_view import visualize
from dmft_data.material_reference import contract_status


def test_signed_cancellation_and_complex_cross_terms():
    shape = (1, 1, 1, 12)
    target = np.full(shape, 3 + 4j)
    prediction = target.copy()
    group_target = np.zeros(shape, complex)
    group_prediction = np.full(shape, 1 - 2j)
    terms, rows = decompose(prediction, target, group_prediction, group_target)
    np.testing.assert_allclose(sum(terms.values()), 0)
    for row in rows:
        assert row["single_run_rms"] == 0
        assert row["group_error_rms"] > 0
        assert abs(row["mse_identity_residual"]) < 1e-12
        assert any(value < 0 for key, value in row.items() if key.startswith("cross_"))


def test_nonlinear_model_uses_prediction_at_mean_input():
    inputs = np.zeros((2, 1, 1, 1, 2), complex)
    inputs[1] = 2
    targets = np.zeros_like(inputs)
    meshes = np.tile([1j, 3j], (2, 1))
    records = [
        {"group_id": "group", "relative_source_path": str(i), "source_sha256": str(i)}
        for i in range(2)
    ]
    splits = {
        "train": {"indices": []},
        "test": {"indices": []},
        "validation": {"indices": [0, 1], "groups": ["group"]},
    }
    model = SimpleNamespace(
        seed=0,
        x_scaler=SimpleNamespace(transform=lambda x: x),
        predict=lambda x: np.column_stack(
            [x[:, 0] ** 2, x[:, 0] ** 2, np.zeros((len(x), 2))]
        ),
    )
    score = {"seeds": [{"seed": 0, "validation": {"per_group_rmse": [1.0]}}]}
    _, arrays, _ = diagnose(
        inputs,
        targets,
        meshes,
        records,
        0,
        splits,
        {"parameter_features": [], "target_shape": [1, 1, 1, 2]},
        model,
        score,
    )
    np.testing.assert_array_equal(arrays["group_prediction"], 1)  # f(mean)=1, mean(f)=2
    meshes[1] *= 2
    with pytest.raises(ValueError, match="meshes differ"):
        diagnose(
            inputs,
            targets,
            meshes,
            records,
            0,
            splits,
            {"parameter_features": [], "target_shape": [1, 1, 1, 2]},
            model,
            score,
        )


def test_saved_group_score_and_single_run_decomposition(tmp_path):
    config = setup_experiment(tmp_path)
    config["models"] = [{"name": "mean"}, {"name": "pca_ridge", "latent_dimension": 4}]
    prepare(config, tmp_path)
    run_experiment(config, tmp_path)
    source = "CVO/run0.h5"
    for candidate in (0, 1):
        out = tmp_path / f"result_{candidate}"
        result = visualize(
            tmp_path / "prepared",
            tmp_path / "experiment",
            source,
            tmp_path / "raw" / source,
            out,
            seed=3,
            candidate=candidate,
            require_split="validation",
            group_diagnostic=True,
        )
        diag = result["group_diagnostic"]
        assert diag["run_count"] == 2
        assert diag["selected_input_minus_group_rms_native"] > 0
        assert diag["within_group_target_spread_rms_native"] > 0
        with np.load(out / "group_diagnostic.npz") as arrays:
            error = arrays["selected_prediction"] - arrays["selected_target"]
            np.testing.assert_allclose(
                error,
                arrays["group_error"]
                + arrays["prediction_shift"]
                + arrays["negative_target_shift"],
            )
            assert np.sqrt(np.mean(abs(arrays["group_error"]) ** 2)) == pytest.approx(
                diag["recorded_group_rmse"]
            )
            if candidate == 0:
                np.testing.assert_array_equal(arrays["prediction_shift"], 0)
        assert (out / "group_diagnostic.csv").exists()
    # Refuse to silently substitute a new score for the original validation result.
    metrics_path = tmp_path / "experiment/metrics.json"
    metrics = json.loads(metrics_path.read_text())
    metrics["candidates"][0]["seeds"][0]["validation"]["per_group_rmse"][0] += 1
    metrics_path.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="saved validation score"):
        visualize(
            tmp_path / "prepared",
            tmp_path / "experiment",
            source,
            tmp_path / "raw" / source,
            tmp_path / "mismatch",
            seed=3,
            candidate=0,
            group_diagnostic=True,
        )
    assert not (tmp_path / "mismatch").exists()
    with pytest.raises(ValueError, match="validation only"):
        visualize(
            tmp_path / "prepared",
            tmp_path / "experiment",
            "BVO/run0.h5",
            tmp_path / "raw/BVO/run0.h5",
            tmp_path / "test_blocked",
            seed=3,
            group_diagnostic=True,
        )


def test_cvo_contract_remains_an_explicit_hypothesis():
    root = Path(__file__).parents[1]
    config = yaml.safe_load((root / "configs/cvo_reference.example.yaml").read_text())
    inventory = json.loads((root / "reports/triqs_inspection.json").read_text())
    # The expected archive digest is traced to the existing committed inventory.
    assert config["source_sha256"] in json.dumps(inventory)
    with pytest.raises(ValueError, match="Unverified contract"):
        contract_status(config, False)
    assert len(contract_status(config, True)) == 8
