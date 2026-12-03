"""Analytic matrix references, corrupted data, and a read-only HDF5 workflow."""

import json

import h5py
import numpy as np
import pytest

from dmft_data.hdf import read_quantity
from dmft_data.matsubara_checks import audit_file, check_block, main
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
