"""Exact pure-Python O(3) real spherical harmonic Wigner-D representations.

Convention (verified directly against sisl 0.20.0 AtomicOrbital.psi /
SphericalOrbital.psi / sisl._core.orbital._rspherical_harm for l = 0..3):

    Y_l^{m, sisl}(theta, phi) =
        sqrt(2) * Im[Y_l^{|m|}(phi, theta)]   for m < 0
        Re[Y_l^{0}(phi, theta)]               for m = 0
        sqrt(2) * Re[Y_l^{m}(phi, theta)]     for m > 0

where Y_l^m(phi, theta) = scipy.special.sph_harm_y(l, m, phi, theta) includes
the Condon-Shortley phase (-1)^m, and the m-ordering within each shell is
strictly m = [-l, -l+1, ..., +l].

Active rotation convention for any R in O(3) and unit vector u in S^2:

    Y_l(R u) = D^(l)(R) Y_l(u),    D^(l)(R) = (det R)^l * D^(l)(R_proper)

where R_proper = (det R) * R in SO(3). Under active rotation r -> R r,
real-space two-center and Kohn-Sham blocks transform as:

    S_rot^(n) = D(R) S_0^(n) D(R)^T
    H_rot^(n) = D(R) H_0^(n) D(R)^T
"""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation


def rotation_matrix_axis_angle(axis: Sequence[float] | np.ndarray, angle_rad: float) -> np.ndarray:
    """Return proper SO(3) rotation matrix for active rotation around ``axis`` by ``angle_rad``.

    Uses Rodrigues' formula: R = I + sin(theta) K + (1 - cos(theta)) K^2.
    """
    ax = np.asarray(axis, dtype=np.float64)
    if ax.shape != (3,):
        raise ValueError(f"axis must have shape (3,), got {ax.shape}")
    if not np.all(np.isfinite(ax)) or not np.isfinite(angle_rad):
        raise ValueError("axis and angle_rad must be finite")
    norm = float(np.linalg.norm(ax))
    if norm == 0.0:
        raise ValueError("axis must be non-zero")
    ux, uy, uz = ax / norm
    K = np.array(
        [
            [0.0, -uz, uy],
            [uz, 0.0, -ux],
            [-uy, ux, 0.0],
        ],
        dtype=np.float64,
    )
    theta = float(angle_rad)
    return np.eye(3, dtype=np.float64) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def validate_orthogonal_matrix(R: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Validate that ``R`` is a real 3x3 orthogonal matrix in O(3)."""
    R_arr = np.asarray(R, dtype=np.float64)
    if R_arr.shape != (3, 3):
        raise ValueError(f"R must have shape (3, 3), got {R_arr.shape}")
    if not np.all(np.isfinite(R_arr)):
        raise ValueError("R must contain only finite values")
    ortho_err = float(np.max(np.abs(R_arr.T @ R_arr - np.eye(3, dtype=np.float64))))
    if ortho_err >= tol:
        raise ValueError(f"R is not orthogonal: max|R^T R - I| = {ortho_err:.3e} >= {tol:.3e}")
    det_R = float(np.linalg.det(R_arr))
    det_err = abs(abs(det_R) - 1.0)
    if det_err >= tol:
        raise ValueError(f"R does not have unit-magnitude determinant: ||det(R)| - 1| = {det_err:.3e} >= {tol:.3e}")
    return R_arr


@lru_cache(maxsize=None)
def complex_to_real_sisl_matrix(l: int) -> np.ndarray:
    """Unitary change-of-basis matrix C^(l) mapping complex Y_l (CS phase) to sisl real Y_l.

    Both bases are ordered by m = [-l, -l+1, ..., +l], and Y_l^{real}(u) = C^(l) Y_l^{CS}(u).
    """
    if not isinstance(l, (int, np.integer)) or l < 0:
        raise ValueError(f"Angular momentum l must be a non-negative integer, got {l!r}")
    l = int(l)
    dim = 2 * l + 1
    C = np.zeros((dim, dim), dtype=np.complex128)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)

    # m = 0
    C[l, l] = 1.0 + 0.0j
    for k in range(1, l + 1):
        sign = 1.0 if (k % 2 == 0) else -1.0
        # m = +k: sqrt(2) Re[Y_l^k] = (Y_l^k + (-1)^k Y_l^{-k}) / sqrt(2)
        C[k + l, k + l] = inv_sqrt2
        C[k + l, -k + l] = sign * inv_sqrt2
        # m = -k: sqrt(2) Im[Y_l^k] = (-i Y_l^k + i (-1)^k Y_l^{-k}) / sqrt(2)
        C[-k + l, k + l] = -1.0j * inv_sqrt2
        C[-k + l, -k + l] = 1.0j * sign * inv_sqrt2

    C.setflags(write=False)
    return C


@lru_cache(maxsize=None)
def wigner_d_generators_real(l: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached real skew-symmetric so(3) generators (G_x, G_y, G_z) for shell ``l``.

    Satisfies D^(l)(exp(omega . J)) = exp(omega_x G_x + omega_y G_y + omega_z G_z)
    in the sisl real spherical harmonic basis with Y_l(R u) = D^(l)(R) Y_l(u).
    """
    if not isinstance(l, (int, np.integer)) or l < 0:
        raise ValueError(f"Angular momentum l must be a non-negative integer, got {l!r}")
    l = int(l)
    dim = 2 * l + 1
    ms = np.arange(-l, l + 1, dtype=np.float64)

    Lz = np.diag(ms).astype(np.complex128)
    Lp = np.zeros((dim, dim), dtype=np.complex128)
    for idx in range(dim - 1):
        m = ms[idx]
        Lp[idx + 1, idx] = np.sqrt((l - m) * (l + m + 1.0))
    Lm = Lp.T
    Lx = 0.5 * (Lp + Lm)
    Ly = -0.5j * (Lp - Lm)

    # For active point rotation Y_l(R_z(a) u) = exp(+i a L_z) Y_l(u),
    # the representation generators matching [J_x, J_y] = +J_z are G_k = i * L_k^T.
    C = complex_to_real_sisl_matrix(l)
    C_dag = C.conj().T

    gens = []
    for Lk in (Lx, Ly, Lz):
        Gk_cplx = C @ (1.0j * Lk.T) @ C_dag
        max_imag = float(np.max(np.abs(Gk_cplx.imag)))
        if max_imag > 1e-12:
            raise RuntimeError(f"Generator for l={l} has non-negligible imaginary part: {max_imag:.3e}")
        Gk_real = 0.5 * (Gk_cplx.real - Gk_cplx.real.T)
        Gk_real.setflags(write=False)
        gens.append(Gk_real)

    return (gens[0], gens[1], gens[2])


def wigner_d_real(l: int, R: np.ndarray, validate: bool = True, tol: float = 1e-10) -> np.ndarray:
    """Compute the exact (2l+1) x (2l+1) real Wigner-D matrix D^(l)(R) for R in O(3).

    Matches sisl real spherical harmonics such that Y_l(R u) = D^(l)(R) Y_l(u)
    with parity D^(l)(R) = (det R)^l * D^(l)(R_proper).
    """
    if not isinstance(l, (int, np.integer)) or l < 0:
        raise ValueError(f"Angular momentum l must be a non-negative integer, got {l!r}")
    l = int(l)

    R_arr = validate_orthogonal_matrix(R, tol=tol) if validate else np.asarray(R, dtype=np.float64)
    det_R = float(np.linalg.det(R_arr))
    is_improper = det_R < 0.0
    if l == 0:
        return np.array([[1.0]], dtype=np.float64)

    R_proper = -R_arr if is_improper else R_arr
    rotvec = Rotation.from_matrix(R_proper).as_rotvec()
    Gx, Gy, Gz = wigner_d_generators_real(l)
    D = expm(rotvec[0] * Gx + rotvec[1] * Gy + rotvec[2] * Gz)
    if is_improper and (l % 2 == 1):
        D = -D
    return np.asarray(D, dtype=np.float64)


def _orbital_lm_list(geom_or_orbs: object) -> list[tuple[int, int]]:
    """Extract ordered ``[(l, m), ...]`` from a sisl Hamiltonian, Geometry, or orbital sequence."""
    geom = getattr(geom_or_orbs, "geometry", None)
    if geom is not None and hasattr(geom, "atoms") and hasattr(geom, "na"):
        geom_or_orbs = geom

    if hasattr(geom_or_orbs, "atoms") and hasattr(geom_or_orbs, "na"):
        lm_list: list[tuple[int, int]] = []
        for ia in range(geom_or_orbs.na):
            atom = geom_or_orbs.atoms[ia]
            for orb in atom.orbitals:
                if not hasattr(orb, "l") or not hasattr(orb, "m"):
                    raise ValueError(
                        f"Atom {ia} ({atom.symbol}) contains orbital {orb!r} without (l, m) attributes; "
                        "cannot construct Wigner-D representation."
                    )
                lm_list.append((int(orb.l), int(orb.m)))
        return lm_list

    if isinstance(geom_or_orbs, Iterable):
        lm_list = []
        for item in geom_or_orbs:
            if hasattr(item, "l") and hasattr(item, "m"):
                lm_list.append((int(item.l), int(item.m)))
            elif isinstance(item, tuple) and len(item) == 2:
                lm_list.append((int(item[0]), int(item[1])))
            else:
                raise ValueError(f"Unsupported orbital descriptor: {item!r}")
        return lm_list

    raise TypeError(f"Expected sisl Geometry, Hamiltonian, or orbital sequence, got {type(geom_or_orbs)!r}")


def extract_shells_from_geometry(geom_or_orbs: object) -> list[tuple[int, int, int]]:
    """Group consecutive orbitals into angular-momentum shells ``(start, stop, l)``.

    Strictly asserts that each consecutive block of length ``2*l + 1`` has
    magnetic quantum numbers ``m == list(range(-l, l + 1))``.
    """
    lm_list = _orbital_lm_list(geom_or_orbs)
    if not lm_list:
        raise ValueError("Orbital list is empty")

    shells: list[tuple[int, int, int]] = []
    idx = 0
    n_orb = len(lm_list)
    while idx < n_orb:
        l_val = lm_list[idx][0]
        if l_val < 0:
            raise ValueError(f"Invalid angular momentum l={l_val} at orbital index {idx}")
        shell_len = 2 * l_val + 1
        end = idx + shell_len
        if end > n_orb:
            raise ValueError(
                f"Incomplete shell for l={l_val} starting at orbital index {idx}: "
                f"expected {shell_len} orbitals, only {n_orb - idx} remain"
            )
        shell_ls = [pair[0] for pair in lm_list[idx:end]]
        shell_ms = [pair[1] for pair in lm_list[idx:end]]
        expected_ms = list(range(-l_val, l_val + 1))
        if any(lv != l_val for lv in shell_ls):
            raise ValueError(
                f"Non-contiguous shell at orbital indices [{idx}, {end}): got l={shell_ls}, "
                f"expected all l={l_val}"
            )
        assert shell_ms == expected_ms, (
            f"Shell m-ordering mismatch at orbital indices [{idx}, {end}) for l={l_val}: "
            f"got {shell_ms}, expected {expected_ms}"
        )
        shells.append((idx, end, l_val))
        idx = end

    return shells


def D_from_geometry(geom: object, R: np.ndarray, validate: bool = True, tol: float = 1e-10) -> np.ndarray:
    """Build the full block-diagonal orthogonal matrix D(R) from a sisl Geometry/Hamiltonian."""
    R_arr = validate_orthogonal_matrix(R, tol=tol) if validate else np.asarray(R, dtype=np.float64)
    shells = extract_shells_from_geometry(geom)
    no = shells[-1][1]
    D = np.zeros((no, no), dtype=np.float64)

    cache_l: dict[int, np.ndarray] = {}
    for start, end, l_val in shells:
        if l_val not in cache_l:
            cache_l[l_val] = wigner_d_real(l_val, R_arr, validate=False)
        D[start:end, start:end] = cache_l[l_val]

    return D


def random_o3_matrix(rng: np.random.Generator, improper: bool = False) -> np.ndarray:
    """Sample a Haar-random matrix in SO(3) (or O(3)\\SO(3) if ``improper=True``)."""
    R = Rotation.random(random_state=rng).as_matrix()
    if improper:
        R = -R
    return np.asarray(R, dtype=np.float64)
