"""Matched-run interface and nonlinear propagation, independent of training."""

import json

import numpy as np
import pytest
from test_material_reference import fixture

from dmft_data.material_pilot import align_prediction, compare, green, run
from dmft_data.material_reference import CONTRACT, read_archive
from dmft_data.material_reference import run as reference_run
from dmft_data.provenance import sha256_file


def export(tmp_path, config, arrays, *, candidate=0, name="prediction"):
    directory = tmp_path / name
    directory.mkdir()
    # Deliberately permute block order: explicit names must control mapping.
    blocks = ["down_1", "up_0", "down_0", "up_1"]
    values = np.empty((4, 1, 1, len(arrays["z"])), complex)
    for b, block in enumerate(blocks):
        spin, orbital = block.split("_")
        values[b, 0, 0] = (
            arrays["sigma"][int(spin == "down"), :, int(orbital), int(orbital)]
            / config["scales"]["sigma"]
        )
    saved = {
        "mesh": arrays["z"] / config["scales"]["mesh"],
        "predicted": values + 0.1 - 0.2j,
        "reference": values,
        "target_blocks": np.asarray(blocks),
    }
    np.savez_compressed(directory / "prediction.npz", **saved)
    summary = {
        "prediction_schema": 1,
        "source_sha256": config["source_sha256"],
        "target_path": config["paths"]["sigma"],
        "input_path": "/dmft_output/G0-1",
        "prediction_sha256": sha256_file(directory / "prediction.npz"),
        "prepared_manifest_sha256": "manifest",
        "prepared_arrays_sha256": "arrays",
        "metrics_sha256": "metrics",
        "split": "train",
        "group_id": "synthetic/beta40",
        "candidate": candidate,
        "seed": 0,
        "model": {"name": "mean"},
        "actual_latent_dimension": None,
    }
    (directory / "summary.json").write_text(json.dumps(summary))
    return directory, saved, summary


def test_identity_preserves_reference_residual_and_oracle_nonlinearity(tmp_path):
    path, _, config = fixture(tmp_path)
    arrays, _ = read_archive(path, config)
    arrays["reference"] += 0.01 * np.eye(2)
    gr = green(arrays, arrays["sigma"])
    _, identity = compare(arrays, arrays["sigma"], gr)
    assert all(r["propagated_g_rms"] == 0 for r in identity)
    for row in identity:
        assert row["total_g_rms"] == pytest.approx(0.01)
        assert row["reference_residual_g_rms"] == pytest.approx(0.01)
    pred = arrays["sigma"] + (0.1 - 0.2j) * np.eye(2)
    results, rows = compare(arrays, pred, gr, oracle_ablation=True)
    assert {r["case"] for r in rows} == {"full", "real_error_only", "imag_error_only"}
    assert {r["sigma_positive_imag_count"] for r in rows} == {0}
    for row in rows:
        assert row["sigma_rms"] == pytest.approx(
            {"full": np.sqrt(0.05), "real_error_only": 0.1, "imag_error_only": 0.2}[
                row["case"]
            ]
        )
    assert np.max(abs(results["nonadditive_delta_g"])) > 0.001
    np.testing.assert_allclose(
        results["full"] - arrays["reference"],
        (results["full"] - gr) + (gr - arrays["reference"]),
    )
    # Imag-only perturbation makes the real-only oracle identical to reference.
    results, _ = compare(
        arrays, arrays["sigma"] - 0.2j * np.eye(2), gr, oracle_ablation=True
    )
    np.testing.assert_allclose(results["real_error_only"], gr)
    np.testing.assert_allclose(results["nonadditive_delta_g"], 0, atol=1e-14)


def test_export_alignment_and_end_to_end_comparison(tmp_path):
    path, cfg, config = fixture(tmp_path)
    reference = tmp_path / "reference"
    reference_run(path, cfg, reference, exploratory=True)
    arrays, _ = read_archive(path, config)
    directory, saved, summary = export(tmp_path, config, arrays)
    predicted = align_prediction(saved, summary, arrays, config)
    np.testing.assert_allclose(np.diagonal(predicted, axis1=-2, axis2=-1), 0.1 - 0.2j)
    second, _, _ = export(tmp_path, config, arrays, candidate=1, name="second")
    out = tmp_path / "result"
    result = run(reference, [directory, second], out, oracle_ablation=True)
    assert result["comparison_status"] == "conditional"
    assert result["material_generalization"] == "not_assessed"
    assert result["single_source_run_count"] == 1 and len(result["predictions"]) == 2
    assert len((out / "comparison.csv").read_text().splitlines()) == 25
    assert (out / "comparison.png").stat().st_size > 0
    assert str(tmp_path) not in (out / "summary.json").read_text()
    with np.load(out / "comparison.npz") as saved:
        assert "prediction_1_nonadditive_delta_g" in saved
    with pytest.raises(FileExistsError):
        run(reference, [directory], out)
    with pytest.raises(ValueError, match="Duplicate"):
        run(reference, [directory, directory], tmp_path / "duplicate")
    second_summary = json.loads((second / "summary.json").read_text())
    second_summary["split"] = "test"
    (second / "summary.json").write_text(json.dumps(second_summary))
    with pytest.raises(ValueError, match="same experiment"):
        run(reference, [directory, second], tmp_path / "different_split")
    with (directory / "prediction.npz").open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        run(reference, [directory], tmp_path / "tampered")


@pytest.mark.parametrize(
    "failure", ["source", "target", "mesh", "blocks", "reference", "nonfinite", "shape"]
)
def test_alignment_rejects_incompatible_exports(tmp_path, failure):
    path, _, config = fixture(tmp_path)
    arrays, _ = read_archive(path, config)
    _, saved, summary = export(tmp_path, config, arrays)
    if failure == "source":
        summary["source_sha256"] = "other"
    elif failure == "target":
        summary["target_path"] = "/other/Sigma_iw"
    elif failure == "mesh":
        saved["mesh"] *= 2
    elif failure == "blocks":
        saved["target_blocks"][0] = saved["target_blocks"][1]
    elif failure == "reference":
        saved["reference"] += 0.01
    elif failure == "nonfinite":
        saved["predicted"][0, 0, 0, 0] = np.nan
    else:
        saved["predicted"] = saved["predicted"][..., :-1]
    with pytest.raises(ValueError):
        align_prediction(saved, summary, arrays, config)


def test_declared_scales_and_named_orbital_mapping(tmp_path):
    path, _, config = fixture(tmp_path)
    config["scales"]["sigma"] = 2
    config["scales"]["mesh"] = 4
    arrays, _ = read_archive(path, config)
    # Distinct nonzero targets prevent swapped channels from passing unnoticed.
    for i in range(2):
        for j in range(2):
            arrays["sigma"][i, :, j, j] = i + j / 10 - 0.1j
    _, saved, summary = export(tmp_path, config, arrays)
    predicted = align_prediction(saved, summary, arrays, config)
    np.testing.assert_allclose(predicted, arrays["sigma"] + (0.2 - 0.4j) * np.eye(2))
    saved["reference"][[0, 1]] = saved["reference"][[1, 0]]
    with pytest.raises(ValueError, match="Prepared Sigma"):
        align_prediction(saved, summary, arrays, config)


def test_reviewed_conventions_and_zero_prediction_error_are_not_material_validation(
    tmp_path,
):
    import csv

    import yaml

    path, cfg, config = fixture(tmp_path)
    config["definitions"] = {
        key: {"value": value, "status": "reviewed", "evidence": "Synthetic convention"}
        for key, value in CONTRACT.items()
    }
    cfg.write_text(yaml.safe_dump(config))
    reference = tmp_path / "reference"
    reference_run(path, cfg, reference)
    arrays, _ = read_archive(path, config)
    directory, saved, summary = export(tmp_path, config, arrays)
    saved["predicted"] = saved["reference"].copy()
    np.savez_compressed(directory / "prediction.npz", **saved)
    summary["prediction_sha256"] = sha256_file(directory / "prediction.npz")
    (directory / "summary.json").write_text(json.dumps(summary))
    out = tmp_path / "identity"
    result = run(reference, [directory], out)
    assert result["comparison_status"] == "numerical_comparison"
    assert result["convergence_status"] == "not_assessed"
    assert result["material_generalization"] == "not_assessed"
    with (out / "comparison.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert all(float(row["sigma_rms"]) == 0 for row in rows)
    assert all(float(row["propagated_g_rms"]) == 0 for row in rows)
