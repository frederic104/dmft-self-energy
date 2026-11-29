"""Validation membership and missing material fields remain explicit."""

import json

import pytest
from test_learning import setup_experiment

from dmft_data.learning.data import prepare
from dmft_data.learning.experiment import run_experiment
from dmft_data.material_prediction_view import visualize
from dmft_data.material_validation_probe import inspect


@pytest.fixture
def experiment(tmp_path):
    cfg = setup_experiment(tmp_path)
    cfg["models"] = [{"name": "mean"}]
    prepare(cfg, tmp_path)
    run_experiment(cfg, tmp_path)
    return tmp_path


def test_inspects_validation_without_inventing_lattice_contract(experiment):
    p = experiment
    source = "CVO/run0.h5"
    result = inspect(p / "prepared", p / "experiment", source, p / "raw" / source)
    assert result["split"] == "validation"
    assert result["lattice_contract"] == "not_defined"
    assert result["fields"]["/dft_input/hopping"] == {"present": False}
    assert result["quantities"]["/dmft_output/Sigma_iw"]["same_mesh_as_prepared"]
    assert [e["path"] for e in result["errors"]] == ["/dmft_output/G_iw"]
    assert str(p) not in json.dumps(result)
    summary = visualize(
        p / "prepared",
        p / "experiment",
        source,
        p / "raw" / source,
        p / "prediction",
        seed=3,
        require_split="validation",
    )
    assert summary["split"] == "validation"


@pytest.mark.parametrize("material", ["SVO", "BVO"])
def test_rejects_train_and_test_before_inference(experiment, material):
    p = experiment
    source = f"{material}/run0.h5"
    with pytest.raises(ValueError, match="validation split"):
        inspect(p / "prepared", p / "experiment", source, p / "raw" / source)
    with pytest.raises(ValueError, match="Required split"):
        visualize(
            p / "prepared",
            p / "experiment",
            source,
            p / "raw" / source,
            p / "prediction",
            seed=3,
            require_split="validation",
        )
    assert not (p / "prediction").exists()


def test_rejects_group_overlap_and_wrong_source(experiment):
    p = experiment
    source = "CVO/run0.h5"
    with pytest.raises(ValueError, match="checksum"):
        inspect(p / "prepared", p / "experiment", source, p / "raw/SVO/run0.h5")
    split_path = p / "experiment/splits.json"
    splits = json.loads(split_path.read_text())
    splits["train"]["indices"].append(splits["validation"]["indices"][1])
    split_path.write_text(json.dumps(splits))
    with pytest.raises(ValueError, match="crosses"):
        inspect(p / "prepared", p / "experiment", source, p / "raw" / source)
