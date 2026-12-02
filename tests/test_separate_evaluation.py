"""Development never predicts test values; frozen evaluation never fits."""

import json

import numpy as np
import pytest
from test_learning import setup_experiment

from dmft_data.learning.data import prepare
from dmft_data.learning.experiment import evaluate_test, run_experiment
from dmft_data.learning.models import Baseline
from dmft_data.learning.splits import blocked_partition
from dmft_data.provenance import sha256_file


def test_default_development_does_not_predict_test(tmp_path, monkeypatch):
    config = setup_experiment(tmp_path)
    config["models"] = [{"name": "mean"}]
    prepare(config, tmp_path)
    calls = []
    original = Baseline.predict

    def record(self, features):
        calls.append(features.copy())
        return original(self, features)

    monkeypatch.setattr(Baseline, "predict", record)
    report = run_experiment(config, tmp_path)
    assert report["test"] == [] and report["test_status"] == "deferred"
    assert len(calls) == 1  # Only the one validation group.
    assert not list((tmp_path / "experiment").glob("test_predictions*"))
    assert (tmp_path / "experiment/selection.json").is_file()


def test_frozen_evaluation_matches_legacy_without_fitting(tmp_path, monkeypatch):
    config = setup_experiment(tmp_path)
    config["models"] = [
        {"name": "nearest"},
        {"name": "pca_ridge", "latent_dimension": 1},
    ]
    prepare(config, tmp_path)
    legacy = run_experiment(
        {**config, "experiment": "legacy"}, tmp_path, validation_only=False
    )
    development = run_experiment(config, tmp_path)
    experiment = tmp_path / "experiment"
    before = {p.name: sha256_file(p) for p in experiment.iterdir() if p.is_file()}

    def no_fit(*args, **kwargs):
        raise AssertionError("Frozen evaluation must not fit")

    monkeypatch.setattr(Baseline, "fit", no_fit)
    monkeypatch.setattr("sklearn.preprocessing.StandardScaler.fit", no_fit)
    monkeypatch.setattr("sklearn.decomposition.PCA.fit", no_fit)
    arrays_hash_reads = []

    def counted_hash(path):
        if path == (tmp_path / "prepared/arrays.npz"):
            arrays_hash_reads.append(path)
        return sha256_file(path)

    monkeypatch.setattr("dmft_data.learning.experiment.sha256_file", counted_hash)
    final = evaluate_test(experiment, tmp_path / "heldout")
    assert len(arrays_hash_reads) == 1
    assert final["test"] == legacy["test"]
    assert final["selected_candidate"] == development["selected_candidate"]
    assert final["refit"] is False
    assert before == {
        p.name: sha256_file(p) for p in experiment.iterdir() if p.is_file()
    }
    with pytest.raises(FileExistsError):
        evaluate_test(experiment, tmp_path / "heldout")


@pytest.mark.parametrize(
    "artifact", ["checkpoint", "config", "metrics", "arrays", "manifest"]
)
def test_frozen_evaluation_rejects_changed_inputs(tmp_path, artifact):
    config = setup_experiment(tmp_path)
    config["models"] = [{"name": "mean"}]
    prepare(config, tmp_path)
    run_experiment(config, tmp_path)
    paths = {
        "checkpoint": "experiment/candidate_0_seed_3.joblib",
        "config": "experiment/config.json",
        "metrics": "experiment/metrics.json",
        "arrays": "prepared/arrays.npz",
        "manifest": "prepared/manifest.json",
    }
    with (tmp_path / paths[artifact]).open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        evaluate_test(tmp_path / "experiment", tmp_path / "heldout")
    assert not (tmp_path / "heldout").exists()


def test_development_can_reserve_a_block_without_test_samples(tmp_path):
    config = setup_experiment(tmp_path)
    config["models"] = [{"name": "mean"}]
    # The future block remains explicitly reserved, but is not yet collected.
    config["split"]["test"] = ["FUTURE"]
    prepare(config, tmp_path)
    result = run_experiment(config, tmp_path)
    assert result["test_groups"] == [] and result["test"] == []
    with pytest.raises(ValueError, match="partitions need samples"):
        evaluate_test(tmp_path / "experiment", tmp_path / "heldout")


def test_absent_test_never_weakens_replica_partitioning():
    records = [
        {"group_id": "same", "material": m, "relative_source_path": m}
        for m in ("SVO", "CVO")
    ]
    with pytest.raises(ValueError, match="crosses"):
        blocked_partition(records, {"validation": ["CVO"]}, require_test=False)


def test_test_targets_cannot_change_development_predictions_or_selection(tmp_path):
    config = setup_experiment(tmp_path)
    prepare(config, tmp_path)
    first = run_experiment(config, tmp_path)
    manifest_path = tmp_path / "prepared/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    arrays_path = tmp_path / "prepared/arrays.npz"
    with np.load(arrays_path, allow_pickle=False) as stored:
        arrays = dict(stored)
    for i, record in enumerate(manifest["records"]):
        if record["material"] == "BVO":
            arrays["targets"][i] = 1e100
    np.savez_compressed(arrays_path, **arrays)
    manifest["arrays_sha256"] = sha256_file(arrays_path)
    manifest_path.write_text(json.dumps(manifest))
    second = run_experiment({**config, "experiment": "changed_test"}, tmp_path)
    assert first["candidates"] == second["candidates"]
    assert first["selected_candidate"] == second["selected_candidate"]
    assert first["test"] == second["test"] == []


def test_selection_cannot_switch_candidate_without_matching_validation(tmp_path):
    config = setup_experiment(tmp_path)
    prepare(config, tmp_path)
    run_experiment(config, tmp_path)
    path = tmp_path / "experiment/selection.json"
    selection = json.loads(path.read_text())
    selection["selected_candidate"] = (selection["selected_candidate"] + 1) % 4
    path.write_text(json.dumps(selection))
    with pytest.raises(ValueError, match="validation-selected"):
        evaluate_test(tmp_path / "experiment", tmp_path / "heldout")


def test_reserved_run_export_requires_separate_evaluation(tmp_path):
    from dmft_data.material_prediction_view import visualize

    config = setup_experiment(tmp_path)
    prepare(config, tmp_path)
    run_experiment(config, tmp_path)
    with pytest.raises(ValueError, match="Reserved test export"):
        visualize(
            tmp_path / "prepared",
            tmp_path / "experiment",
            "BVO/run0.h5",
            tmp_path / "raw/BVO/run0.h5",
            tmp_path / "view",
            seed=3,
        )


def test_evaluate_test_cli(tmp_path, caplog):
    from dmft_data.__main__ import main

    config = setup_experiment(tmp_path)
    config["models"] = [{"name": "mean"}]
    prepare(config, tmp_path)
    run_experiment(config, tmp_path)
    main(
        [
            "evaluate-test",
            "--experiment",
            str(tmp_path / "experiment"),
            "--output",
            str(tmp_path / "heldout"),
        ]
    )
    report = json.loads((tmp_path / "heldout/metrics.json").read_text())
    assert report["phase"] == "frozen_holdout_evaluation"
    assert report["refit"] is False


def test_standalone_test_report_preserves_scientific_scope(tmp_path):
    config = setup_experiment(tmp_path)
    config["models"] = [{"name": "pca_ridge", "latent_dimension": 16}]
    config["assumptions"] = ["Synthetic only; input semantics unresolved."]
    prepare(config, tmp_path)
    training = run_experiment(config, tmp_path)
    result = evaluate_test(tmp_path / "experiment", tmp_path / "heldout")
    assert result["task"] == "exploratory"
    assert result["declared_assumptions"] == config["assumptions"]
    assert result["quantity_pairs"] == training["quantity_pairs"]
    assert result["selected_model"]["seeds"][0]["actual_latent_dimension"] == 1
    assert result["target_convergence_statuses"] == ["not_assessed"]
    assert result["test_run_count"] == 2 and result["test_group_count"] == 1
    assert result["aggregation"] == training["aggregation"]
    for filename, digest in result["artifacts_sha256"].items():
        assert sha256_file(tmp_path / "heldout" / filename) == digest


@pytest.mark.parametrize(
    "change", ["code", "missing_hash", "validation_prediction", "old_schema"]
)
def test_incomplete_or_changed_freeze_is_rejected(tmp_path, monkeypatch, change):
    config = setup_experiment(tmp_path)
    config["models"] = [{"name": "mean"}]
    prepare(config, tmp_path)
    run_experiment(config, tmp_path)
    path = tmp_path / "experiment/selection.json"
    selection = json.loads(path.read_text())
    if change == "code":
        monkeypatch.setattr(
            "dmft_data.learning.experiment.inference_code_hashes", dict
        )
    elif change == "missing_hash":
        selection["files_sha256"].pop("config.json")
    elif change == "old_schema":
        selection["schema_version"] = 1
    else:
        with (tmp_path / "experiment/validation_predictions_seed_3.npz").open(
            "ab"
        ) as f:
            f.write(b"changed")
    path.write_text(json.dumps(selection))
    with pytest.raises(ValueError):
        evaluate_test(tmp_path / "experiment", tmp_path / "heldout")
    assert not (tmp_path / "heldout").exists()


def test_changed_validation_predictions_cannot_feed_physics_diagnostic(tmp_path):
    from dmft_data.physics import diagnose

    config = setup_experiment(tmp_path)
    config["models"] = [{"name": "mean"}]
    prepare(config, tmp_path)
    run_experiment(config, tmp_path)
    with (tmp_path / "experiment/validation_predictions_seed_3.npz").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="diagnostic artifact changed"):
        diagnose(config, tmp_path)
    assert not (tmp_path / "experiment/physics_diagnostics").exists()


@pytest.mark.parametrize("invalid", ["nan", "broadcast"])
def test_metrics_reject_invalid_predictions(invalid):
    from dmft_data.learning.experiment import error_metrics

    target = np.ones((2, 1, 1, 1, 4), complex)
    predicted = target[:1] if invalid == "broadcast" else target * np.nan
    with pytest.raises(ValueError, match="identically shaped"):
        error_metrics(predicted, target)
