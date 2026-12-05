"""Independent active-band limits and one-run adapter evidence boundaries."""

from copy import deepcopy
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from dmft_data.material_reference import (
    CONTRACT,
    projector_normalization,
    read_archive,
    reconstruct,
    run,
)
from dmft_data.provenance import sha256_file


def fixture(tmp_path):
    path = tmp_path / "one.h5"
    z = 1j * (2 * np.arange(16) + 1) * np.pi / 40
    # Two k points, second padded with a deliberately nonzero inactive band.
    h = np.array([np.diag([-0.5, 0.7]), np.diag([0.2, 123.0])], complex)
    p = np.array([np.eye(2), [[1.0, 123.0], [0.3, 321.0]]], complex)
    weights = np.array([0.4, 0.6])
    g = np.stack(
        [
            weights[0] / (z + 0.5) + weights[1] / (z - 0.2),
            weights[0] / (z - 0.7) + weights[1] * 0.09 / (z - 0.2),
        ],
        axis=1,
    )
    with h5py.File(path, "w") as f:

        def put(name, value):
            a = np.asarray(value)
            if np.iscomplexobj(a):
                d = f.create_dataset(name, data=np.stack((a.real, a.imag), axis=-1))
                d.attrs["__complex__"] = "1"
            else:
                f.create_dataset(name, data=value if isinstance(value, str) else a)

        for name, value in {
            "SP": 0,
            "SO": 0,
            "n_corr_shells": 1,
            "use_rotations": 0,
            "symm_op": 0,
            "energy_unit": 13.605698,
            "corr_shells/0/dim": 2,
        }.items():
            put("dft_input/" + name, value)
        put("dft_input/hopping", h[:, None])
        put("dft_input/proj_mat", p[:, None, None])
        put("dft_input/n_orbitals", [[2], [1]])
        put("dft_input/bz_weights", weights)
        put("user_data/chemical_potential", 0.0)
        for spin in ("up", "down"):
            put("user_data/dc_imp/0/" + spin, np.zeros((2, 2)))
            for orbital in range(2):
                for quantity, values in (
                    ("Sigma_iw", np.zeros_like(z)),
                    ("G_iw", g[:, orbital]),
                ):
                    root = f"dmft_output/{quantity}/{spin}_{orbital}"
                    put(root + "/data", values[:, None, None])
                    put(root + "/mesh/size", len(z))
                    put(root + "/mesh/positive_freq_only", 1)
                    put(root + "/mesh/domain/beta", 40.0)
                    put(root + "/mesh/domain/statistic", "Fermion")
    config = yaml.safe_load(
        (Path(__file__).parents[1] / "configs/svo_reference.example.yaml").read_text()
    )
    config["source_sha256"] = sha256_file(path)
    config["positive_frequency_count"] = 16
    config["blocks"] = {s: [f"{s}_0", f"{s}_1"] for s in ("up", "down")}
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(config))
    return path, cfg, config


def test_noninteracting_active_bands_export_and_no_evidence_promotion(tmp_path):
    path, cfg, config = fixture(tmp_path)
    with pytest.raises(ValueError, match="Unverified contract"):
        run(path, cfg, tmp_path / "blocked")
    summary = run(path, cfg, tmp_path / "out", exploratory=True)
    assert max(r["rms"] for r in summary["metrics"]) < 1e-14
    assert summary["observed"]["active_bands"] == [2, 1]
    assert summary["convergence_status"] == "not_assessed"
    assert summary["comparison_status"] == "conditional"
    assert summary["source_unchanged"]
    assert (
        len(summary["metrics"]) == 4
    )  # two spins, two diagonal entries; not four states
    assert str(tmp_path) not in (tmp_path / "out/summary.json").read_text()
    with np.load(tmp_path / "out/reference_comparison.npz") as a:
        # Off-diagonal reference zeros are NOT scored as if measured.
        assert abs(a["green_local"][0, 0, 0, 1]) > 0.1
    for key, value in CONTRACT.items():
        config["definitions"][key] = {
            "value": value,
            "status": "reviewed",
            "evidence": "synthetic fixture",
        }
    cfg.write_text(yaml.safe_dump(config))
    reviewed = run(path, cfg, tmp_path / "reviewed")
    assert reviewed["comparison_status"] == "numerical_comparison"
    assert reviewed["material_validation"] == "not_assessed"
    with pytest.raises(FileExistsError):
        run(path, cfg, tmp_path / "out")


def test_rotation_symmetry_and_antiunitary_transpose_order(tmp_path):
    path, _, config = fixture(tmp_path)
    a, _ = read_archive(path, config)
    a["rotation"] = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    identity = np.eye(2)
    swap = np.array([[0, 1], [1, 0]])
    a["symmetry"] = np.stack([identity, swap])
    a["time_inv"] = np.array([0, 1])
    s = np.tile(np.diag([0.2, 0.5]), (16, 1, 1)).astype(complex)
    dc = np.diag([0.1, 0.3])
    actual, raw = reconstruct(a, s, dc)
    # Independent dense scalar-band construction, with padded columns excluded.
    expected = []
    r = a["rotation"]
    for z in a["z"]:
        g = np.zeros((2, 2), complex)
        for k, n in enumerate([2, 1]):
            p = a["projectors"][k, :, :n]
            h = a["hopping"][k, :n, :n]
            g += (
                a["weights"][k]
                * p
                @ np.linalg.inv(
                    z * np.eye(n) - h - p.conj().T @ r @ (s[0] - dc) @ r.conj().T @ p
                )
                @ p.conj().T
            )
        expected.append(r.conj().T @ ((g + swap @ g.T @ swap) / 2) @ r)
    np.testing.assert_allclose(actual, expected, atol=1e-13)
    wrong = r.conj().T @ ((raw + swap @ raw.conj() @ swap) / 2) @ r
    assert np.max(abs(actual - wrong)) > 0.1  # transpose, not conjugation of G(iw)


def test_projector_normalization_uses_active_bands_and_same_local_frame(tmp_path):
    path, _, config = fixture(tmp_path)
    arrays, _ = read_archive(path, config)
    # Independent expectation: first k identity, second active vector (1, 0.3).
    raw = np.array([[1.0, 0.18], [0.18, 0.454]], complex)
    np.testing.assert_allclose(projector_normalization(arrays), raw, atol=1e-15)
    r = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    s = np.diag([1, 1j])
    arrays.update(rotation=r, symmetry=np.stack([np.eye(2), s]), time_inv=[0, 1])
    expected = r.conj().T @ ((raw + s @ raw.T @ s.conj().T) / 2) @ r
    np.testing.assert_allclose(projector_normalization(arrays), expected, atol=1e-15)


def test_archive_symmetry_list_storage_is_applied(tmp_path):
    path, _, config = fixture(tmp_path)
    with h5py.File(path, "r+") as f:
        f["dft_input/symm_op"][...] = 1
        shell = {"dim": 2, "atom": 1, "l": 1, "sort": 0, "SO": 0, "irep": 0}
        for key, value in shell.items():
            if key != "dim":
                f.create_dataset("dft_input/corr_shells/0/" + key, data=value)
            f.create_dataset("dft_symmcorr_input/orbits/0/" + key, data=value)
        for key, value in {"SP": 0, "SO": 0, "n_atoms": 1, "n_symm": 2}.items():
            f.create_dataset("dft_symmcorr_input/" + key, data=value)
        for i, matrix in enumerate((np.eye(2), np.array([[0, 1], [1, 0]]))):
            f.create_dataset(f"dft_symmcorr_input/perm/{i}/0", data=1)
            f.create_dataset(f"dft_symmcorr_input/time_inv/{i}", data=0)
            f.create_dataset(
                f"dft_symmcorr_input/mat/{i}/0", data=matrix.astype(complex)
            )
    config["source_sha256"] = sha256_file(path)
    a, info = read_archive(path, config)
    actual, raw = reconstruct(a, a["sigma"][0], a["dc"][0])
    expected = (raw[:, 0, 0] + raw[:, 1, 1]) / 2
    np.testing.assert_allclose(actual[:, 0, 0], expected)
    np.testing.assert_allclose(actual[:, 1, 1], expected)
    assert info["symmetry_operations"] == 2


@pytest.mark.parametrize(
    "failure", ["hash", "blocks", "mesh", "bands", "soc", "rotation", "symmetry"]
)
def test_rejects_unsupported_or_inconsistent_inputs(tmp_path, failure):
    path, _, config = fixture(tmp_path)
    config = deepcopy(config)
    if failure == "hash":
        config["source_sha256"] = "wrong"
    elif failure == "blocks":
        config["blocks"]["up"][1] = "up_0"
    else:
        with h5py.File(path, "r+") as f:
            if failure == "mesh":
                f["dmft_output/G_iw/up_0/mesh/domain/beta"][...] = 41.0
            elif failure == "bands":
                f["dft_input/n_orbitals"][0, 0] = 6
            elif failure == "soc":
                f["dft_input/SO"][...] = 1
            elif failure == "rotation":
                f["dft_input/use_rotations"][...] = 1
                f.create_dataset("dft_input/rot_mat_time_inv/0", data=0)
                f.create_dataset(
                    "dft_input/rot_mat/0", data=2 * np.eye(2, dtype=complex)
                )
            else:
                f["dft_input/symm_op"][...] = (
                    1  # missing symmetry must fail, never ignore
                )
        config["source_sha256"] = sha256_file(path)
    with pytest.raises((ValueError, KeyError)):
        read_archive(path, config)
