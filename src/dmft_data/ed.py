"""Finite-temperature exact diagonalization reference for a small AIM.

The model has one spinful impurity and two spin-degenerate bath sites.  It is a
controlled impurity reference only: its broadened impurity spectrum is not a
lattice density of states and it does not implement a DMFT self-consistency.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class AIMParameters:
    """Parameters of ``H`` (not of ``H - mu*N``), in one common energy unit."""

    epsilon_d: float
    interaction_u: float
    bath_energies: tuple[float, float]
    hybridizations: tuple[float, float]
    chemical_potential: float = 0.0
    beta: float = 20.0

    def __post_init__(self) -> None:
        if self.beta <= 0:
            raise ValueError("beta must be positive")
        if len(self.bath_energies) != 2 or len(self.hybridizations) != 2:
            raise ValueError("this reference has exactly two bath sites")


@dataclass(frozen=True)
class EDResult:
    """Thermal eigensystem plus impurity operators in the eigenbasis."""

    parameters: AIMParameters
    energies: np.ndarray
    weights: np.ndarray
    impurity_annihilation: tuple[np.ndarray, np.ndarray]


def _annihilation(orbital: int, n_orbitals: int = 6) -> np.ndarray:
    """Return c_orbital in ascending-orbital fermionic Fock convention."""
    dimension = 1 << n_orbitals
    operator = np.zeros((dimension, dimension), dtype=complex)
    mask = (1 << orbital) - 1
    for state in range(dimension):
        if state & (1 << orbital):
            destination = state ^ (1 << orbital)
            sign = -1 if ((state & mask).bit_count() % 2) else 1
            operator[destination, state] = sign
    return operator


def solve(params: AIMParameters) -> EDResult:
    """Diagonalize K = H - mu*N in the full 64-state Fock space.

    Orbital order is ``(d_up, d_down, b0_up, b0_down, b1_up, b1_down)`` and
    ``H = eps_d n_d + U n_d_up n_d_down + sum(eps_l n_l +
    V_l(d^dag c_l + c_l^dag d))``.  The grand-canonical eigenvalues returned
    here include the supplied chemical potential.
    """
    annihilation = tuple(_annihilation(index) for index in range(6))
    number = tuple(op.conj().T @ op for op in annihilation)
    hamiltonian = (params.epsilon_d - params.chemical_potential) * (
        number[0] + number[1]
    )
    hamiltonian = hamiltonian + params.interaction_u * (number[0] @ number[1])
    for bath, (energy, coupling) in enumerate(
        zip(params.bath_energies, params.hybridizations, strict=True)
    ):
        for spin in range(2):
            bath_orbital = 2 + 2 * bath + spin
            impurity_orbital = spin
            hamiltonian = hamiltonian + (energy - params.chemical_potential) * number[
                bath_orbital
            ]
            hamiltonian = hamiltonian + coupling * (
                annihilation[impurity_orbital].conj().T @ annihilation[bath_orbital]
                + annihilation[bath_orbital].conj().T @ annihilation[impurity_orbital]
            )
    energies, eigenvectors = np.linalg.eigh(hamiltonian)
    shifted = energies - energies.min()
    weights = np.exp(-params.beta * shifted)
    weights /= weights.sum()
    d_eigenbasis = tuple(
        eigenvectors.conj().T @ annihilation[spin] @ eigenvectors for spin in range(2)
    )
    return EDResult(params, energies, weights, d_eigenbasis)


def matsubara_frequencies(beta: float, count: int) -> np.ndarray:
    """Return the first ``count`` positive fermionic Matsubara frequencies."""
    if beta <= 0 or count < 1:
        raise ValueError("beta must be positive and count must be at least one")
    return (2 * np.arange(count) + 1) * np.pi / beta


def _lehmann_green(result: EDResult, z: np.ndarray, spin: int) -> np.ndarray:
    energies = result.energies
    numerator = result.weights[:, None] + result.weights[None, :]
    # Rows m and columns n represent <m|d|n>; denominator z + E_m - E_n.
    transition_weight = np.abs(result.impurity_annihilation[spin]) ** 2 * numerator
    differences = energies[:, None] - energies[None, :]
    # Limit temporary memory for dense real-frequency grids.
    chunks = []
    for start in range(0, len(z), 128):
        points = z[start : start + 128, None, None]
        chunks.append(np.sum(transition_weight / (points + differences), axis=(1, 2)))
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=complex)


def green_iw(result: EDResult, omega: np.ndarray, spin: int | None = None) -> np.ndarray:
    """Return Lehmann impurity G(i omega), spin averaged by default."""
    omega = np.asarray(omega, dtype=float)
    if omega.ndim != 1:
        raise ValueError("omega must be a one-dimensional frequency array")
    return green_z(result, 1j * omega, spin)


def impurity_occupancy(result: EDResult, spin: int | None = None) -> float:
    """Return thermal impurity occupation per spin, averaged when spin is None."""
    spins = range(2) if spin is None else (spin,)
    if any(value not in (0, 1) for value in spins):
        raise ValueError("spin must be 0, 1, or None")
    occupations = [
        np.dot(result.weights, np.sum(np.abs(result.impurity_annihilation[s]) ** 2, axis=0))
        for s in spins
    ]
    return float(np.mean(occupations))


def green_z(result: EDResult, z: np.ndarray, spin: int | None = None) -> np.ndarray:
    """Return retarded/complex-frequency impurity Green's function by Lehmann ED."""
    z = np.asarray(z, dtype=complex)
    if z.ndim != 1:
        raise ValueError("z must be a one-dimensional complex-frequency array")
    spins = range(2) if spin is None else (spin,)
    if any(value not in (0, 1) for value in spins):
        raise ValueError("spin must be 0, 1, or None")
    values = sum(_lehmann_green(result, z, value) for value in spins)
    return values / len(tuple(spins))


def noninteracting_green_iw(params: AIMParameters, omega: np.ndarray) -> np.ndarray:
    """Return analytic impurity G0 for the same finite bath and convention."""
    return noninteracting_green_z(params, 1j * np.asarray(omega, dtype=float))


def noninteracting_green_z(params: AIMParameters, z: np.ndarray) -> np.ndarray:
    """Analytic impurity G0 at complex frequencies measured relative to mu."""
    z = np.asarray(z, dtype=complex) + params.chemical_potential
    hybridization = sum(
        coupling**2 / (z - energy)
        for energy, coupling in zip(
            params.bath_energies, params.hybridizations, strict=True
        )
    )
    return 1.0 / (z - params.epsilon_d - hybridization)


def self_energy_iw(result: EDResult, omega: np.ndarray) -> np.ndarray:
    """Return Sigma = G0^-1 - G^-1, with no double-counting correction."""
    return self_energy_z(result, 1j * np.asarray(omega, dtype=float))


def self_energy_z(result: EDResult, z: np.ndarray) -> np.ndarray:
    """Complex Sigma from full Lehmann G and analytic G0, before any DC."""
    z = np.asarray(z, dtype=complex)
    if z.ndim != 1 or not np.isfinite(z).all() or np.any(z.imag <= 0):
        raise ValueError("Expected finite upper-half-plane frequencies")
    green = green_z(result, z)
    g0 = noninteracting_green_z(result.parameters, z)
    return 1.0 / g0 - 1.0 / green


def spectral_function(result: EDResult, energy: np.ndarray, broadening: float) -> np.ndarray:
    """Return A_imp(omega) = -Im G^R(omega+i eta)/pi for eta > 0."""
    if broadening <= 0:
        raise ValueError("broadening must be positive")
    values = green_z(result, np.asarray(energy, dtype=float) + 1j * broadening)
    return -values.imag / np.pi


def generate_small_dataset(
    output: Path,
    *,
    samples: int = 8,
    seed: int = 0,
    beta: float = 20.0,
    frequency_count: int = 64,
    overwrite: bool = False,
    fixed_u: float | None = None,
    fixed_bath: tuple[float, float, float, float] | None = None,
    bath_scales: tuple[float, ...] | None = None,
    bath_axis: str = "coupling",
) -> dict[str, object]:
    """Generate AIM states; with bath_scales, samples is the count per scale.

    The same epsilon values occur at each scale, intentionally controlling their
    distribution in a bath holdout. Other modes preserve their original sampling.
    """
    if samples < 1:
        raise ValueError("samples must be at least one")
    if bath_axis not in {"coupling", "energy"} or (bath_axis == "energy" and bath_scales is None):
        raise ValueError("bath_axis must be coupling or energy; energy requires bath_scales")
    if fixed_u is not None and not np.isfinite(fixed_u):
        raise ValueError("fixed_u must be finite")
    if fixed_bath is not None and (len(fixed_bath) != 4 or not np.isfinite(fixed_bath).all()):
        raise ValueError("fixed_bath must contain four finite numbers")
    if bath_scales is not None:
        if fixed_bath is None or fixed_u is None:
            raise ValueError("bath_scales requires fixed_bath and fixed_u")
        if (not len(bath_scales) or not np.isfinite(bath_scales).all()
                or min(bath_scales) <= 0 or len(set(bath_scales)) != len(bath_scales)
                or not np.any(np.asarray(fixed_bath[2:]) != 0)):
            raise ValueError("bath_scales must be unique positive finite values with a nonzero base coupling")
        if bath_axis == "energy" and not any(e != 0 and v != 0 for e, v in zip(fixed_bath[:2], fixed_bath[2:])):
            raise ValueError("Energy scaling requires a nonzero coupled bath energy")
    output = Path(output)
    if output.suffix != ".npz":
        raise ValueError("output must have a .npz extension")
    if output.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    omega = matsubara_frequencies(beta, frequency_count)
    parameters, greens, g0s, sigmas, occupations = [], [], [], [], []
    levels = rng.uniform(-1.0, 0.2, samples) if bath_scales is not None else None
    n_scales = len(bath_scales) if bath_scales is not None else 1
    for index in range(samples * n_scales):
        epsilon_d = float(levels[index // n_scales] if levels is not None else rng.uniform(-1.0, 0.2))
        interaction_u = float(rng.uniform(0.5, 4.0) if fixed_u is None else fixed_u)
        bath = fixed_bath if fixed_bath is not None else (
            *rng.uniform(-2.0, 2.0, 2), *rng.uniform(0.15, 1.0, 2)
        )
        if bath_scales is not None:
            scale = bath_scales[index % n_scales]
            bath = ((*fixed_bath[:2], *(scale * v for v in fixed_bath[2:]))
                    if bath_axis == "coupling" else
                    (*(scale * e for e in fixed_bath[:2]), *fixed_bath[2:]))
        params = AIMParameters(
            epsilon_d=epsilon_d,
            interaction_u=interaction_u,
            bath_energies=tuple(float(x) for x in bath[:2]),
            hybridizations=tuple(float(x) for x in bath[2:]),
            beta=beta,
        )
        result = solve(params)
        parameters.append(
            [
                params.epsilon_d,
                params.interaction_u,
                *params.bath_energies,
                *params.hybridizations,
                params.chemical_potential,
                params.beta,
            ]
        )
        green = green_iw(result, omega)
        g0 = noninteracting_green_iw(params, omega)
        greens.append(green)
        g0s.append(g0)
        sigmas.append(1.0 / g0 - 1.0 / green)
        occupations.append(impurity_occupancy(result))
    metadata = {
        "model": "finite_bath_AIM_1_impurity_2_bath_spinful",
        "samples": len(parameters),
        "seed": seed,
        "beta": beta,
        "fixed_u": fixed_u,
        "fixed_bath": fixed_bath if bath_scales is None else None,
        "sampling_ranges": {"epsilon_d": [-1.0, 0.2], "U": [0.5, 4.0],
                            "bath_energy": [-2.0, 2.0], "hybridization": [0.15, 1.0]},
        "frequency_count": frequency_count,
        "numpy_version": np.__version__,
        "convention": "K=H-mu*N; Sigma=G0^-1-G_imp^-1; spin_averaged",
        "limitation": "Impurity ED reference; not lattice DMFT or lattice DOS.",
        "occupancy_convention": "exact thermal impurity occupancy per spin; spin symmetric",
    }
    extra = {}
    if bath_scales is not None:
        metadata.update(base_bath=fixed_bath, bath_scales=list(bath_scales),
                        samples_per_bath=samples, bath_axis=bath_axis,
                        bath_design="paired epsilon_d; scale couplings or energies according to bath_axis")
        # These are actual generated ranges, not the generic random-bath defaults.
        metadata["sampling_ranges"].update(
            U=[fixed_u, fixed_u],
            bath_energy=[float(np.min(np.asarray(parameters)[:, 2:4])),
                         float(np.max(np.asarray(parameters)[:, 2:4]))],
            hybridization=[float(np.min(np.asarray(parameters)[:, 4:6])),
                           float(np.max(np.asarray(parameters)[:, 4:6]))],
        )
        extra["bath_scale"] = np.tile(bath_scales, samples)
    np.savez_compressed(
        output,
        omega=omega,
        parameters=np.asarray(parameters),
        green=np.asarray(greens),
        g0=np.asarray(g0s),
        sigma=np.asarray(sigmas),
        occupancy_per_spin=np.asarray(occupations),
        metadata=np.asarray(json.dumps(metadata)),
        parameter_columns=np.asarray(
            [
                "epsilon_d",
                "interaction_u",
                "epsilon_b0",
                "epsilon_b1",
                "V_b0",
                "V_b1",
                "chemical_potential",
                "beta",
            ]
        ),
        **extra,
    )
    return metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--beta", type=float, default=20.0)
    parser.add_argument("--frequency-count", type=int, default=64)
    parser.add_argument("--fixed-u", type=float, help="Fix U instead of sampling it")
    parser.add_argument("--fixed-bath", type=float, nargs=4, metavar=("E0", "E1", "V0", "V1"))
    parser.add_argument("--bath-scales", type=float, nargs="+",
                        help="Scale the chosen bath axis; samples is the paired epsilon count per scale")
    parser.add_argument("--bath-axis", choices=("coupling", "energy"), default="coupling")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    metadata = generate_small_dataset(
        args.output,
        samples=args.samples,
        seed=args.seed,
        beta=args.beta,
        frequency_count=args.frequency_count,
        overwrite=args.overwrite,
        fixed_u=args.fixed_u,
        fixed_bath=tuple(args.fixed_bath) if args.fixed_bath is not None else None,
        bath_scales=tuple(args.bath_scales) if args.bath_scales is not None else None,
        bath_axis=args.bath_axis,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
