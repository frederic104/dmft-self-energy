"""Analytic matrix references, corrupted data, and a read-only HDF5 workflow."""

import json

import h5py
import numpy as np
import pytest

from dmft_data.hdf import read_quantity
from dmft_data.matsubara_checks import (
    audit_file,
    check_block,
    green_normalization,
    main,
    moment_inventory,
)
from dmft_data.provenance import sha256_file


def reference():
    mesh = 1j * (2 * np.arange(-4, 4) + 1) * np.pi / 20
    # Complex Hermitian hopping: adjoint symmetry is not elementwise conjugation.
    hopping = np.array([[0.4, 0.2 + 0.3j], [0.2 - 0.3j, -0.7]])
    values = np.linalg.inv(mesh[:, None, None] * np.eye(2) - hopping)
    return mesh, values


def check(values, mesh, **kwargs):
    return check_block(values, mesh, atol=1e-12, rtol=1e-10, **kwargs)


def write_source(path, *, positive_only=False, packed=False):
    mesh, values = reference()
    if positive_only:
        mesh, values = mesh[4:], values[4:]
    with h5py.File(path, "w") as handle:
        for name in ("down_0", "up_0"):
            block = handle.create_group(f"dmft_output/G_iw/{name}")
            if packed:
                data = block.create_dataset(
                    "data", data=np.stack([values.real, values.imag], axis=-1)
                )
                data.attrs["__complex__"] = "1"
            else:
                block.create_dataset("data", data=values)
            block.create_dataset("mesh/size", data=len(mesh))
            block.create_dataset("mesh/positive_freq_only", data=int(positive_only))
            block.create_dataset("mesh/domain/beta", data=20.0)
            block.create_dataset("mesh/domain/statistic", data="Fermion")
    return mesh, values


def test_complex_resolvent_and_unitary_rotation():
    mesh, values = reference()
    before = values.copy()
    result = check(values, mesh, beta=20)
    assert result["adjoint_symmetry"]["max_frobenius_residual"] < 1e-14
    assert result["adjoint_symmetry"]["coverage"] == "complete"
    assert result["fermionic_grid"]["status"] == "within_tolerance"
    assert np.max(np.abs(values[:4] - values[4:][::-1].conj())) > 0.1
    unitary = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    rotated = unitary @ values @ unitary.conj().T
    for side in ("positive", "negative"):
        sign = result["sign_condition"][side]
        assert sign["status"] == "within_tolerance"
        assert check(rotated, mesh)["sign_condition"][side]["max_eigenvalue"] == (
            pytest.approx(sign["max_eigenvalue"])
        )
    assert np.array_equal(values, before)


def test_matrix_violation_hidden_by_diagonals_and_trace():
    # Both diagonal imaginary parts and Im Tr are negative, but eigenvalue +1.
    matrix = 1j * np.array([[-1, 2], [2, -1]])
    result = check(matrix[None], np.array([1j]))
    sign = result["sign_condition"]["positive"]
    assert sign["status"] == "violation"
    assert sign["max_eigenvalue"] == pytest.approx(1)
    assert sign["violating_frequency_count"] == 1
    assert result["adjoint_symmetry"]["status"] == "not_assessed"
    assert result["adjoint_symmetry"]["unpaired_positive_count"] == 1


def test_self_energy_with_hermitian_static_part_and_positive_residue():
    mesh, _ = reference()
    static = np.array([[2, 0.7j], [-0.7j, 3]])
    coupling = np.array([[1, 0.2j], [0.5, 0.4]])
    residue = coupling @ coupling.conj().T
    sigma = static + residue / (mesh[:, None, None] - 0.6)
    result = check(sigma, mesh)
    assert result["sign_condition"]["positive"]["status"] == "within_tolerance"
    assert result["sign_condition"]["negative"]["status"] == "within_tolerance"
    assert result["adjoint_symmetry"]["status"] == "within_tolerance"


def test_positive_offdiagonal_imaginary_part_can_be_physical():
    residue = np.array([[1, -0.5], [-0.5, 1]])
    value = residue / 1j
    assert value[0, 1].imag > 0
    assert check(value[None], [1j])["sign_condition"]["positive"]["status"] == (
        "within_tolerance"
    )


def test_negative_frequency_damage_and_partial_pairing():
    mesh, values = reference()
    values[0] += 0.3 * np.eye(2)
    result = check(values, mesh)
    assert result["adjoint_symmetry"]["status"] == "violation"
    assert result["adjoint_symmetry"]["violating_pair_count"] == 1
    partial = check(values[1:], mesh[1:])["adjoint_symmetry"]
    assert partial["coverage"] == "partial"
    assert partial["pair_count"] == 3
    assert partial["unpaired_positive_count"] == 1
    with pytest.raises(ValueError, match="Ambiguous"):
        check(values, mesh, mesh_atol=2)


def test_declared_beta_is_optional_and_conditional():
    mesh, values = reference()
    assert check(values, mesh)["fermionic_grid"]["status"] == "not_assessed"
    assert check(values, mesh, beta=21)["fermionic_grid"]["status"] == "violation"
    for beta in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="beta"):
            check(values, mesh, beta=beta)


@pytest.mark.parametrize(
    "invalid",
    [
        np.array([0j]),
        np.array([1j, 1j]),
        np.array([2j, 1j]),
        np.array([1 + 1j]),
        np.array([complex("nan")]),
    ],
)
def test_invalid_mesh_rejected(invalid):
    with pytest.raises(ValueError, match="frequencies"):
        check(np.zeros((len(invalid), 1, 1)), invalid)


@pytest.mark.parametrize("packed", [False, True])
def test_full_mesh_hdf_reader_retains_signed_points_and_old_selection(tmp_path, packed):
    source = tmp_path / "reference.h5"
    mesh, values = write_source(source, packed=packed)
    digest = sha256_file(source)
    with h5py.File(source, "r") as handle:
        full = read_quantity(handle, "/dmft_output/G_iw", None)
        selected = read_quantity(handle, "/dmft_output/G_iw", 3)
    np.testing.assert_array_equal(full.mesh, mesh)
    np.testing.assert_array_equal(np.moveaxis(full.values[0], -1, 0), values)
    np.testing.assert_array_equal(selected.values, full.values[..., 4:7])
    report = audit_file(
        source,
        ["/dmft_output/G_iw", "/missing"],
        expected_sha256=digest,
        atol=1e-10,
        rtol=1e-8,
        beta=20,
    )
    assert report["read_error_count"] == 1
    assert report["quantities"][1]["status"] == "error"
    blocks = report["quantities"][0]["blocks"]
    assert [block["label"] for block in blocks] == ["down_0", "up_0"]
    assert blocks[0]["frequency_count"] == 8
    assert blocks[0]["mesh_metadata"]["reconstructed"] is True
    assert report["convergence_status"] == "not_assessed"
    assert report["input_semantics"] == "unresolved"
    assert str(tmp_path) not in json.dumps(report)
    assert sha256_file(source) == digest
    with pytest.raises(ValueError, match="SHA-256"):
        audit_file(
            source,
            ["/dmft_output/G_iw"],
            expected_sha256="wrong",
            atol=1e-10,
            rtol=1e-8,
        )


def test_cli_preserves_output_and_never_invents_negative_data(tmp_path):
    source = tmp_path / "positive.h5"
    write_source(source, positive_only=True)
    output = tmp_path / "report.json"
    args = [
        "--source",
        str(source),
        "--source-sha256",
        sha256_file(source),
        "--quantity",
        "/dmft_output/G_iw",
        "--output",
        str(output),
        "--atol",
        "1e-10",
        "--rtol",
        "1e-8",
    ]
    main(args)
    report = json.loads(output.read_text())
    assert report["quantities"][0]["blocks"][0]["adjoint_symmetry"]["status"] == (
        "not_assessed"
    )
    with pytest.raises(SystemExit):
        main(args)
    assert json.loads(output.read_text()) == report


def test_full_mesh_catches_violation_beyond_training_window():
    mesh = 1j * np.arange(1, 202, 2)
    values = (1 / mesh)[:, None, None]
    values[70] = 1j
    assert check(values[:64], mesh[:64])["sign_condition"]["positive"]["status"] == (
        "within_tolerance"
    )
    result = check(values, mesh)["sign_condition"]["positive"]
    assert result["violating_frequency_count"] == 1
    assert result["worst_excess_index"] == 70


def test_full_reader_does_not_guess_ambiguous_axis(tmp_path):
    source = tmp_path / "ambiguous.h5"
    with h5py.File(source, "w") as handle:
        block = handle.create_group("F/block")
        block.create_dataset("data", data=np.ones((2, 2, 2), complex))
        block.create_dataset("mesh", data=[-1j, 1j])
    report = audit_file(
        source, ["/F"], expected_sha256=sha256_file(source), atol=1e-12, rtol=1e-10
    )
    assert "Ambiguous frequency axis" in report["quantities"][0]["error"]


def test_cli_retains_read_errors_and_returns_failure(tmp_path):
    source = tmp_path / "reference.h5"
    write_source(source)
    output = tmp_path / "errors.json"
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--source",
                str(source),
                "--source-sha256",
                sha256_file(source),
                "--quantity",
                "/missing",
                "--quantity",
                "/dmft_output/G_iw",
                "--output",
                str(output),
                "--atol",
                "1e-10",
                "--rtol",
                "1e-8",
            ]
        )
    assert error.value.code == 2
    report = json.loads(output.read_text())
    assert report["read_error_count"] == 1
    assert report["quantities"][1]["status"] == "observed"
    assert set(report["implementation_sha256"]) == {
        "matsubara_checks.py",
        "hdf.py",
        "extraction.py",
    }


@pytest.mark.parametrize("name", ["atol", "rtol", "mesh_atol", "mesh_rtol"])
@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_invalid_tolerances_rejected(name, value):
    mesh, values = reference()
    kwargs = {"atol": 1e-12, "rtol": 1e-10, name: value}
    with pytest.raises(ValueError, match=name):
        check_block(values, mesh, **kwargs)


def test_finite_square_matrix_required():
    mesh, values = reference()
    values[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="square matrices"):
        check(values, mesh)
    with pytest.raises(ValueError, match="square matrices"):
        check(np.zeros((len(mesh), 2, 1)), mesh)


def test_tail_normalization_recovers_spectral_mass_without_fixing_it():
    z = 1j * (2 * np.arange(-512, 512) + 1) * np.pi / 40
    values = 1.7 / (z - 0.4)
    result = green_normalization(values, z, [(129, 256), (257, 512)], 1.0)
    assert len(result["fits"]) == 4
    assert result["m0_window_order_spread"] < 1e-6
    for row in result["fits"]:
        assert row["estimated_m0"] == pytest.approx(1.7, abs=1e-6)
        assert row["conditional_m0_difference"] == pytest.approx(0.7, abs=1e-6)
    assert (
        green_normalization(values, z, [(257, 512)])["conditional_expected_m0"] is None
    )
    # Reciprocal energy/Green unit changes leave zG and the fitted M0 invariant.
    scaled = green_normalization(values / 13.6, z * 13.6, [(129, 256), (257, 512)])
    np.testing.assert_allclose(
        [r["estimated_m0"] for r in result["fits"]],
        [r["estimated_m0"] for r in scaled["fits"]],
    )


def test_equal_degree2_degree3_intercepts_do_not_certify_m0_accuracy():
    # A physical unit-residue pole has exact M0=1. At these finite frequencies,
    # omitted even powers bias both fits equally despite their different degrees.
    z = 1j * np.arange(10, 42)
    result = green_normalization(1 / (z - 4), z, [(1, 16), (17, 32)], 1.0)
    assert result["m0_order_sensitivity"]["status"] == "not_assessed"
    assert result["m0_order_sensitivity"]["real_part_inverse_z_powers"] == [0, 2]
    for second, third in zip(result["fits"][::2], result["fits"][1::2]):
        assert second["estimated_m0"] == pytest.approx(third["estimated_m0"], abs=1e-13)
    assert abs(result["fits"][0]["estimated_m0"] - 1) > 1e-4
    assert (
        result["fits"][1]["zg_fit_complex_rms"]
        < result["fits"][0]["zg_fit_complex_rms"]
    )


@pytest.mark.parametrize("windows", [[], [(0, 10)], [(1, 7)], [(5, 20)]])
def test_tail_windows_are_not_silently_changed(windows):
    z = 1j * np.arange(1, 17)
    with pytest.raises(ValueError):
        green_normalization(1 / z, z, windows)


def test_moment_inventory_does_not_read_or_classify_payload(tmp_path, monkeypatch):
    with h5py.File(tmp_path / "metadata.h5", "w") as h:
        h.create_dataset(
            "solver/Sigma_moments/up/data", shape=(1000000000,), dtype="f8"
        )
        h.create_dataset("dft_input/density_required", data=1.0)
        h.create_group("other").attrs["U"] = 5.0
        monkeypatch.setattr(
            h5py.Dataset,
            "__getitem__",
            lambda *args: pytest.fail("Inventory read a payload"),
        )
        report = moment_inventory(h)
    assert report["status"] == "name_candidates_found"
    paths = {r["path"]: r for r in report["candidates"]}
    assert paths["/solver/Sigma_moments/up/data"]["shape"] == [1000000000]
    assert paths["/other"]["candidate_attributes"] == ["U"]
    assert "scalar_value" not in paths["/dft_input/density_required"]
    assert "not a measured correlated occupation" in report["interpretation"]


def test_tail_cli_reuses_material_map_and_preserves_unknown_input(tmp_path):
    from test_material_reference import fixture

    source, cfg, _ = fixture(tmp_path)
    with h5py.File(source, "r+") as h:
        h.copy("dmft_output/G_iw", "dmft_output/G0-1")
        h.create_dataset("solver/Sigma_Hartree/up", data=[2.0, 3.0])
    import yaml

    config = yaml.safe_load(cfg.read_text())
    digest = sha256_file(source)
    config["source_sha256"] = digest
    cfg.write_text(yaml.safe_dump(config))
    output = tmp_path / "tail.json"
    main(
        [
            "--source",
            str(source),
            "--source-sha256",
            digest,
            "--quantity",
            "/dmft_output/G_iw",
            "--quantity",
            "/dmft_output/G0-1",
            "--output",
            str(output),
            "--atol",
            "1e-10",
            "--rtol",
            "1e-8",
            "--tail-config",
            str(cfg),
            "--tail-window",
            "9:16",
        ]
    )
    report = json.loads(output.read_text())
    assert report["read_error_count"] == 0
    assert report["normalization_reference"]["status"] == "conditional"
    reference, unknown = report["quantities"]
    expected = {"up_0": 1.0, "down_0": 1.0, "up_1": 0.454, "down_1": 0.454}
    for block in reference["blocks"]:
        assert block["conditional_expected_m0"] == pytest.approx(
            expected[block["label"]]
        )
    assert all(b["conditional_expected_m0"] is None for b in unknown["blocks"])
    assert "sign_condition" not in reference["blocks"][0]
    assert report["sigma_moment_comparison"]["status"] == "not_assessed"
    assert report["input_semantics"] == "unresolved"
    assert report["convergence_status"] == "not_assessed"
    assert sha256_file(source) == digest

    # Unsupported projector convention does not discard the moment inventory.
    config["definitions"]["basis"]["value"] = "unsupported"
    cfg.write_text(yaml.safe_dump(config))
    partial = audit_file(
        source,
        ["/dmft_output/G_iw"],
        expected_sha256=digest,
        atol=1e-10,
        rtol=1e-8,
        tail_config=cfg,
        tail_windows=[(9, 16)],
    )
    assert partial["read_error_count"] == 1
    assert partial["moment_inventory"]["status"] == "name_candidates_found"
    assert partial["normalization_reference"]["status"] == "error"
    assert all(
        b["conditional_expected_m0"] is None for b in partial["quantities"][0]["blocks"]
    )
