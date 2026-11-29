"""Analytic error propagation, real-axis ED limits and artifact boundaries."""

import json

import numpy as np
import pytest

from dmft_data.ed import AIMParameters, self_energy_z, solve
from dmft_data.lattice_errors import compare_pair, load_spectra, run


def test_zero_error_and_exact_nonlinear_resolvent_identity():
    z = np.linspace(-4, 4, 401) + 0.1j
    sigma = 0.4 + 0.3 / (z - 1.5)
    m, a = compare_pair(sigma, sigma, z, nk=32, path_points=31)
    assert m["dos_rmse"] == m["path_rmse"] == m["sigma_complex_rmse"] == 0
    assert 0 < m["reference_window_weight"] < 1  # no forced normalization
    m, a = compare_pair(sigma, sigma + 0.05, z, nk=32, path_points=31)
    assert m["sigma_complex_rmse"] == pytest.approx(0.05)
    assert m["dos_rmse"] > 0 and m["path_rmse"] > 0
    assert m["dyson_identity_max"] < 1e-12
    # Independent scalar denominator on the declared path, DC=0 (not .4).
    k = a["k_distance"] - np.pi
    expected = (
        -np.imag(1 / (z[None, :] + 2 * np.cos(k[:, None]) - sigma - 0.05)) / np.pi
    )
    np.testing.assert_allclose(a["predicted_path"], expected, atol=1e-12)


def test_complex_ed_noninteracting_and_atomic_limits():
    z = np.linspace(-4, 4, 301) + 0.07j
    p = AIMParameters(-0.3, 0.0, (-1.0, 1.0), (0.5, 0.7), chemical_potential=0.17)
    np.testing.assert_allclose(self_energy_z(solve(p), z), 0, atol=2e-12)
    p = AIMParameters(-1.0, 2.0, (-1.0, 1.0), (0.0, 0.0))
    np.testing.assert_allclose(self_energy_z(solve(p), z), 1 + 1 / z, atol=2e-12)
    with pytest.raises(ValueError, match="upper-half"):
        self_energy_z(solve(p), z.real)


def test_report_preserves_states_and_resolution_labels(tmp_path):
    out = tmp_path / "result"
    s = run(
        out, etas=(0.2,), points=241, nk_values=(8, 16), strides=(1,), path_points=9
    )
    assert len(s["aggregates"]) == 8
    assert all(r["physical_states"] == 3 for r in s["aggregates"])
    assert all(
        r["dos_rmse_state_mean"] == 0
        for r in s["aggregates"]
        if r["candidate"] == "identity_control"
    )
    assert s["embedding"]["filling_protocol"] == "fixed_mu"
    assert len(list(out.glob("*.png"))) == 4
    with np.load(next(out.glob("*.npz"))) as a:
        assert a["reference_path"].shape == (3, 9, 241)
        assert a["parameters"].shape == (3, 3)
    assert str(tmp_path) not in (out / "summary.json").read_text()
    with pytest.raises(FileExistsError):
        run(out)
    with pytest.raises(ValueError, match="Resolve eta"):
        run(tmp_path / "bad", points=31)
    with pytest.raises(ValueError, match="Invalid"):
        run(tmp_path / "invalid", etas=(-0.1,))


def test_legacy_spectrum_is_not_complex_sigma(tmp_path):
    (tmp_path / "summary.json").write_text(
        json.dumps({"phase": "frozen_impurity_spectra"})
    )
    with pytest.raises(ValueError, match="rerun ed_spectra"):
        load_spectra(tmp_path)
