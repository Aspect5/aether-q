"""Phase 4 (P4-T01a): Real SIESTA 5.4.2 periodic diamond NV- bath & PySCF screened Coulomb integrals.

Constructs the periodic 2x2x2 primitive FCC diamond NV- supercell (C14 N1-,
62 valence electrons, DZP 195 orbitals, real PseudoDojo C.psml + N.psml), runs
real Fortran SIESTA 5.4.2 SCF, projects the 4-orbital defect manifold
(a1_N, a1_C, ex, ey) onto the vacancy-pointing sp^3 dangling-bond hybrids inside
the real SIESTA bath, and computes ab initio 4-index Coulomb integrals on the
exact tetrahedral NC3H12- vacancy cluster using PySCF (screened by diamond's
experimental optical dielectric constant eps_inf = 5.7).

All energies in the exported bundle (`nv_active_space.npz`) are in Hartree;
diagnostics also report eV using HARTREE_TO_EV = 27.211386245988.
Two-electron integrals `g2e_*` follow PySCF chemist's notation `(pq|rs)`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg
import sisl
import yaml
from pyscf import ao2mo, fci, gto, scf

REPO_ROOT = Path("/Users/pseelma1/Desktop/Antigravity Repos/aether-q")
PARENT_COMMIT = "9dd08d994384f56e559d085afb7c93322949cb8e"
DEFAULT_SIESTA_BIN = REPO_ROOT / ".conda-env" / "bin" / "siesta"
DEFAULT_C_PSEUDO = REPO_ROOT / "data" / "pseudos" / "C.psml"
DEFAULT_N_PSEUDO = REPO_ROOT / "data" / "pseudos" / "N.psml"
DEFAULT_SHA256SUMS = REPO_ROOT / "data" / "pseudos" / "SHA256SUMS.txt"
DEFAULT_SIESTA_DATA_DIR = REPO_ROOT / "data" / "siesta_nv_diamond" / "nv_diamond_2x2x2"
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "runs" / "P4-T01a"

DIAMOND_A0_ANG = 3.567
EXPECTED_NV_ATOMS = 15
EXPECTED_NV_ELECTRONS = 62.0
EXPECTED_NV_ORBITALS = 195
DIAMOND_EPS_INF = 5.7
HARTREE_TO_EV = 27.211386245988
ORBITAL_LABELS = ("a1_N", "a1_C", "ex", "ey")
NV_ACTIVE_ELEC = 6

# C_3v symmetry-adapted linear combination (SALC) orthogonal transform
# acting on [|n>, |c1>, |c2>, |c3>] -> [|a1_N>, |a1_C>, |ex>, |ey>].
U_SALC_C3V = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)],
        [0.0, 1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0), 0.0],
        [0.0, 1.0 / math.sqrt(6.0), 1.0 / math.sqrt(6.0), -2.0 / math.sqrt(6.0)],
    ],
    dtype=np.float64,
)

# Standard tetrahedral bond lengths for H-capping the NC3H12- cluster
DEFAULT_D_CH_ANG = 1.09
DEFAULT_D_NH_ANG = 1.01

DOUBLE_COUNTING_NOTE = (
    "h1e_nv is projected directly from real spin-restricted SIESTA 5.4.2 PBE-DZP "
    "Gamma-point H_sym (without explicit double-counting subtraction V_dc), while "
    "g2e_screened = g2e_bare / eps_inf uses ab initio PySCF sto-3g NC3H12- integrals "
    "screened by diamond's experimental optical dielectric constant eps_inf = 5.7. "
    "This omits a DFT-to-CI double-counting term V_dc (e.g., FLL or active-space "
    "Hartree-XC subtraction), which can shift the diagonal a1-e splitting; however, "
    "the 3A2 -> 1E spin-flip gap is governed primarily by the ex-ey exchange integral "
    "K_{ex,ey}. Unscreened g2e_bare_ha is preserved alongside g2e_screened_ha for "
    "sensitivity checks."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pseudopotential_checksums(
    c_pseudo: Path = DEFAULT_C_PSEUDO,
    n_pseudo: Path = DEFAULT_N_PSEUDO,
    sums_path: Path = DEFAULT_SHA256SUMS,
) -> dict[str, dict[str, Any]]:
    """Verify C.psml and N.psml SHA-256 against data/pseudos/SHA256SUMS.txt."""
    expected: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            expected[parts[1].lstrip("*")] = parts[0]

    results: dict[str, dict[str, Any]] = {}
    for path in (c_pseudo, n_pseudo):
        if not path.is_file():
            raise FileNotFoundError(f"Pseudopotential not found: {path}")
        actual = sha256_file(path)
        exp = expected.get(path.name)
        if exp is None:
            raise ValueError(f"Missing expected SHA-256 for {path.name} in {sums_path}")
        if actual != exp:
            raise ValueError(
                f"SHA-256 mismatch for {path.name}: expected {exp}, got {actual}"
            )
        results[path.name] = {
            "path": str(path),
            "sha256": actual,
            "verified": True,
        }
    return results


def build_nv_diamond_geometry(
    a0_ang: float = DIAMOND_A0_ANG,
) -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    """Build periodic 2x2x2 primitive FCC diamond NV- supercell (15 atoms: 1 N + 14 C).

    Atom ordering is fixed and C_3v-symmetric around the vacancy at r_V = (0, 0, 0):
      - Atom 0: N  at a0 * (+0.25, +0.25, +0.25)
      - Atom 1: C1 at a0 * (+0.25, -0.25, -0.25)  [image of (1,0,0) + basis1]
      - Atom 2: C2 at a0 * (-0.25, +0.25, -0.25)  [image of (0,1,0) + basis1]
      - Atom 3: C3 at a0 * (-0.25, -0.25, +0.25)  [image of (0,0,1) + basis1]
      - Atoms 4..14: remaining 11 carbon sites of the 2x2x2 primitive FCC cell.
    """
    a_prim = a0_ang * np.array(
        [
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    cell_ang = 2.0 * a_prim
    basis = (
        np.array(
            [
                [0.0, 0.0, 0.0],
                [0.25, 0.25, 0.25],
            ],
            dtype=np.float64,
        )
        * a0_ang
    )

    sites: dict[tuple[int, int, int, int], np.ndarray] = {}
    for i in range(2):
        for j in range(2):
            for k in range(2):
                origin = i * a_prim[0] + j * a_prim[1] + k * a_prim[2]
                for b in range(2):
                    sites[(i, j, k, b)] = origin + basis[b]

    vacancy_key = (0, 0, 0, 0)
    n_key = (0, 0, 0, 1)
    c_nn_specs = [
        ((1, 0, 0, 1), -cell_ang[0]),  # a0 * (+0.25, -0.25, -0.25)
        ((0, 1, 0, 1), -cell_ang[1]),  # a0 * (-0.25, +0.25, -0.25)
        ((0, 0, 1, 1), -cell_ang[2]),  # a0 * (-0.25, -0.25, +0.25)
    ]

    coords: list[np.ndarray] = [sites[n_key].copy()]
    species: list[str] = ["N"]
    species_idx: list[int] = [2]  # 1=C, 2=N
    used = {vacancy_key, n_key}

    for key, shift in c_nn_specs:
        coords.append(sites[key] + shift)
        species.append("C")
        species_idx.append(1)
        used.add(key)

    for key in sorted(sites.keys()):
        if key in used:
            continue
        coords.append(sites[key].copy())
        species.append("C")
        species_idx.append(1)

    xyz_ang = np.vstack(coords)
    if xyz_ang.shape != (EXPECTED_NV_ATOMS, 3):
        raise ValueError(f"Expected ({EXPECTED_NV_ATOMS}, 3) coords, got {xyz_ang.shape}")
    return cell_ang, xyz_ang, species, species_idx


def minimum_image_vector(vec: np.ndarray, cell_ang: np.ndarray) -> np.ndarray:
    """Return shortest periodic image of Cartesian vector `vec` under `cell_ang`."""
    inv_cell = np.linalg.inv(cell_ang)
    frac = vec @ inv_cell
    best = None
    best_norm = float("inf")
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                cand = (frac + np.array([dx, dy, dz])) @ cell_ang
                nrm = float(np.linalg.norm(cand))
                if nrm < best_norm:
                    best_norm = nrm
                    best = cand
    assert best is not None
    return best


def render_nv_fdf(
    cell_ang: np.ndarray,
    xyz_ang: np.ndarray,
    species: list[str],
    species_idx: list[int],
    system_label: str = "nv_diamond",
    system_name: str = "diamond_nv_minus_2x2x2",
    net_charge: float = -1.0,
    mesh_cutoff_ry: float = 250.0,
    kgrid: tuple[int, int, int] = (2, 2, 2),
    energy_shift_mev: float = 150.0,
    electronic_temp_k: float = 300.0,
    dm_mixing_weight: float = 0.05,
    dm_number_pulay: int = 8,
    dm_tolerance: float = 1.0e-6,
    max_scf_iterations: int = 150,
) -> str:
    """Render SIESTA 5.4.2 FDF input file for periodic 2x2x2 diamond NV-."""
    kx, ky, kz = kgrid
    lattice_lines = "\n".join(
        f"  {row[0]: .15f}  {row[1]: .15f}  {row[2]: .15f}" for row in cell_ang
    )
    coord_lines = "\n".join(
        f"  {row[0]: .15f}  {row[1]: .15f}  {row[2]: .15f}  {sp_i}  {sp}"
        for row, sp_i, sp in zip(xyz_ang, species_idx, species)
    )
    return f"""SystemName          {system_name}
SystemLabel         {system_label}

NumberOfAtoms       {len(species)}
NumberOfSpecies     2

%block ChemicalSpeciesLabel
  1  6  C
  2  7  N
%endblock ChemicalSpeciesLabel

NetCharge           {net_charge:.6f}

PAO.BasisSize       DZP
PAO.EnergyShift     {energy_shift_mev:.1f} meV

LatticeConstant     1.0 Ang
%block LatticeVectors
{lattice_lines}
%endblock LatticeVectors

AtomicCoordinatesFormat  Ang
%block AtomicCoordinatesAndAtomicSpecies
{coord_lines}
%endblock AtomicCoordinatesAndAtomicSpecies

%block kgrid.MonkhorstPack
  {kx:2d}   0   0   0.0
   0  {ky:2d}   0   0.0
   0   0  {kz:2d}   0.0
%endblock kgrid.MonkhorstPack

XC.functional       GGA
XC.authors          PBE

MeshCutoff          {mesh_cutoff_ry:.1f} Ry
ElectronicTemperature  {electronic_temp_k:.1f} K

DM.MixingWeight     {dm_mixing_weight}
DM.NumberPulay      {dm_number_pulay}
DM.Tolerance        {dm_tolerance:.1e}
MaxSCFIterations    {max_scf_iterations}

SaveHS              true
WriteDM             true
WriteCoorStep       false
MD.NumCGsteps       0
"""


def parse_nv_siesta_output(output_text: str) -> dict[str, Any]:
    """Parse SCF convergence, electron count, energies, Fermi level, and mesh from stdout."""
    converged = (
        "SCF Convergence by DM" in output_text
        or "SCF cycle converged" in output_text
        or bool(re.search(r"scf:\s+SCF\s+Convergence", output_text, re.IGNORECASE))
    )
    m_iter = re.search(r"SCF cycle converged after\s+(\d+)\s+iterations", output_text)
    if m_iter:
        scf_iterations = int(m_iter.group(1))
    else:
        scf_rows = re.findall(r"^\s*scf:\s+(\d+)\s+", output_text, re.MULTILINE)
        scf_iterations = int(scf_rows[-1]) if scf_rows else None

    m_etot = re.search(
        r"siesta:\s+Total\s+=\s+([+-]?\d+\.\d+(?:[Ee][+-]?\d+)?)", output_text
    )
    total_energy_ev = float(m_etot.group(1)) if m_etot else None

    m_ef = re.search(
        r"siesta:\s+Fermi\s+=\s+([+-]?\d+\.\d+(?:[Ee][+-]?\d+)?)", output_text
    )
    if m_ef is None:
        m_ef = re.search(
            r"Fermi energy\s*=\s*([+-]?\d+\.\d+(?:[Ee][+-]?\d+)?)\s*eV", output_text
        )
    fermi_level_ev = float(m_ef.group(1)) if m_ef else None

    m_qt = re.search(
        r"Total number of electrons:\s+([+-]?\d+\.\d+(?:[Ee][+-]?\d+)?)", output_text
    )
    q_total_stdout = float(m_qt.group(1)) if m_qt else None

    m_no = re.search(
        r"initatomlists:\s+Number of atoms,\s+orbitals,\s+and projectors:\s+(\d+)\s+(\d+)\s+(\d+)",
        output_text,
    )
    n_atoms_stdout = int(m_no.group(1)) if m_no else None
    n_orbitals_stdout = int(m_no.group(2)) if m_no else None

    m_mesh = re.search(
        r"InitMesh:\s+Mesh cutoff \(required, used\)\s*=\s*([\d.]+)\s+([\d.]+)\s+Ry",
        output_text,
    )
    mesh_used_ry = float(m_mesh.group(2)) if m_mesh else None

    m_grid = re.search(
        r"InitMesh:\s+MESH\s*=\s*(\d+)\s*x\s*(\d+)\s*x\s*(\d+)\s*=\s*(\d+)",
        output_text,
    )
    mesh_dims = [int(m_grid.group(i)) for i in (1, 2, 3)] if m_grid else None

    m_dmax = re.search(
        r"max \|DM_out - DM_in\|\s*:\s*([+-]?\d+\.\d+(?:[Ee][+-]?\d+)?)", output_text
    )
    last_dmax = float(m_dmax.group(1)) if m_dmax else None

    return {
        "job_completed": "Job completed" in output_text,
        "scf_converged": converged,
        "scf_iterations": scf_iterations,
        "total_energy_eV": total_energy_ev,
        "fermi_level_eV": fermi_level_ev,
        "n_electrons_stdout": q_total_stdout,
        "n_atoms_stdout": n_atoms_stdout,
        "n_orbitals_stdout": n_orbitals_stdout,
        "mesh_cutoff_used_Ry": mesh_used_ry,
        "fft_mesh_dims": mesh_dims,
        "last_scf_dmax": last_dmax,
    }


def run_nv_siesta(
    run_dir: Path = DEFAULT_SIESTA_DATA_DIR,
    siesta_bin: Path = DEFAULT_SIESTA_BIN,
    c_pseudo: Path = DEFAULT_C_PSEUDO,
    n_pseudo: Path = DEFAULT_N_PSEUDO,
    system_label: str = "nv_diamond",
    overwrite: bool = True,
    a0_ang: float = DIAMOND_A0_ANG,
    mesh_cutoff_ry: float = 250.0,
    kgrid: tuple[int, int, int] = (2, 2, 2),
    energy_shift_mev: float = 150.0,
    electronic_temp_k: float = 300.0,
    dm_mixing_weight: float = 0.05,
    dm_number_pulay: int = 8,
    dm_tolerance: float = 1.0e-6,
    max_scf_iterations: int = 150,
) -> dict[str, Any]:
    """Run real Fortran SIESTA 5.4.2 SCF on periodic 2x2x2 FCC diamond NV-."""
    pseudo_checks = verify_pseudopotential_checksums(c_pseudo, n_pseudo)

    if not siesta_bin.is_file():
        raise FileNotFoundError(f"SIESTA binary not found: {siesta_bin}")

    if overwrite and run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(c_pseudo, run_dir / c_pseudo.name)
    shutil.copy2(n_pseudo, run_dir / n_pseudo.name)

    cell_ang, xyz_ang, species, species_idx = build_nv_diamond_geometry(a0_ang=a0_ang)
    fdf_text = render_nv_fdf(
        cell_ang=cell_ang,
        xyz_ang=xyz_ang,
        species=species,
        species_idx=species_idx,
        system_label=system_label,
        mesh_cutoff_ry=mesh_cutoff_ry,
        kgrid=kgrid,
        energy_shift_mev=energy_shift_mev,
        electronic_temp_k=electronic_temp_k,
        dm_mixing_weight=dm_mixing_weight,
        dm_number_pulay=dm_number_pulay,
        dm_tolerance=dm_tolerance,
        max_scf_iterations=max_scf_iterations,
    )
    fdf_path = run_dir / f"{system_label}.fdf"
    fdf_path.write_text(fdf_text, encoding="utf-8")

    meta = {
        "a0_ang": a0_ang,
        "cell_ang": cell_ang.tolist(),
        "xyz_ang": xyz_ang.tolist(),
        "species": species,
        "species_idx": species_idx,
        "vacancy_ang": [0.0, 0.0, 0.0],
        "pseudo_checks": pseudo_checks,
        "siesta_bin": str(siesta_bin),
        "mesh_cutoff_ry": mesh_cutoff_ry,
        "kgrid": list(kgrid),
        "energy_shift_mev": energy_shift_mev,
        "electronic_temp_k": electronic_temp_k,
        "dm_mixing_weight": dm_mixing_weight,
        "dm_number_pulay": dm_number_pulay,
        "dm_tolerance": dm_tolerance,
        "max_scf_iterations": max_scf_iterations,
    }
    (run_dir / "geometry.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    stdout_path = run_dir / "siesta.out"
    stderr_path = run_dir / "siesta.err"

    t0 = time.perf_counter()
    with fdf_path.open("rb") as fin:
        proc = subprocess.run(
            [str(siesta_bin)],
            stdin=fin,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(run_dir),
            check=False,
        )
    wall_s = time.perf_counter() - t0

    stdout_text = proc.stdout.decode("utf-8", errors="replace")
    stderr_text = proc.stderr.decode("utf-8", errors="replace")
    stdout_path.write_text(stdout_text, encoding="utf-8")
    stderr_path.write_text(stderr_text, encoding="utf-8")

    parsed = parse_nv_siesta_output(stdout_text)
    parsed["wall_time_s"] = wall_s
    parsed["returncode"] = proc.returncode
    parsed["run_dir"] = str(run_dir)
    parsed["fdf_path"] = str(fdf_path)
    parsed["pseudo_checks"] = pseudo_checks

    if proc.returncode != 0:
        raise RuntimeError(
            f"SIESTA NV- run failed with code {proc.returncode}. "
            f"Stderr tail: {stderr_text[-1000:]}"
        )
    if not parsed["job_completed"]:
        raise RuntimeError("SIESTA NV- run did not print 'Job completed'.")
    if not parsed["scf_converged"]:
        raise RuntimeError(
            f"SIESTA NV- run did not converge SCF in {parsed['scf_iterations']} iterations."
        )
    return parsed


def load_nv_siesta_gamma(
    run_dir: Path = DEFAULT_SIESTA_DATA_DIR,
    system_label: str = "nv_diamond",
) -> dict[str, Any]:
    """Load real SIESTA NV- Hamiltonian, Overlap, and DensityMatrix via sisl."""
    fdf_path = run_dir / f"{system_label}.fdf"
    if not fdf_path.is_file():
        raise FileNotFoundError(f"FDF file not found: {fdf_path}")

    fdf = sisl.get_sile(fdf_path)
    H = fdf.read_hamiltonian()
    DM = fdf.read_density_matrix()
    if H is None or DM is None:
        raise RuntimeError(f"sisl failed to read H or DM from {fdf_path}")
    H.finalize()
    DM.finalize()

    S_csr = H.tocsr(H.S_idx)
    DM_csr = DM.tocsr(0)
    if not np.array_equal(H.geometry.lattice.sc_off, DM.geometry.lattice.sc_off):
        raise RuntimeError("H and DM supercell offsets differ.")
    tr_dm_s_real = float(DM_csr.multiply(S_csr).sum())

    k_gamma = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    H0_raw = np.asarray(H.Hk(k_gamma, format="array", gauge="cell"), dtype=np.complex128)
    S0_raw = np.asarray(H.Sk(k_gamma, format="array", gauge="cell"), dtype=np.complex128)
    DM0_raw = np.asarray(DM.Dk(k_gamma, format="array", gauge="cell"), dtype=np.complex128)

    # Canonical Hermitian symmetrization
    H_sym = 0.5 * (H0_raw + H0_raw.conj().T)
    S_sym = 0.5 * (S0_raw + S0_raw.conj().T)
    DM_sym = 0.5 * (DM0_raw + DM0_raw.conj().T)

    h_imag_max = float(np.max(np.abs(H_sym.imag)))
    s_imag_max = float(np.max(np.abs(S_sym.imag)))
    H_sym_r = np.real(H_sym).astype(np.float64)
    S_sym_r = np.real(S_sym).astype(np.float64)

    h_sym_herm_err = float(np.max(np.abs(H_sym_r - H_sym_r.T)))
    s_sym_herm_err = float(np.max(np.abs(S_sym_r - S_sym_r.T)))
    h_raw_herm_err = float(np.max(np.abs(H0_raw - H0_raw.conj().T)))
    s_raw_herm_err = float(np.max(np.abs(S0_raw - S0_raw.conj().T)))

    s_evals = scipy.linalg.eigvalsh(S_sym_r)
    s_min_eig = float(s_evals[0])
    s_max_eig = float(s_evals[-1])
    evals, evecs = scipy.linalg.eigh(H_sym_r, S_sym_r)

    stdout_path = run_dir / "siesta.out"
    stdout_metrics = (
        parse_nv_siesta_output(stdout_path.read_text(encoding="utf-8"))
        if stdout_path.is_file()
        else {}
    )

    # Also read full k-grid eigenvalues from .EIG/.KP for gap diagnostics
    kp_path = run_dir / f"{system_label}.KP"
    eig_path = run_dir / f"{system_label}.EIG"
    kgrid_info: dict[str, Any] = {}
    if kp_path.is_file() and eig_path.is_file():
        kp_arr = np.asarray(sisl.get_sile(kp_path).read_data()[0], dtype=np.float64)
        eig_arr = np.asarray(sisl.get_sile(eig_path).read_data()[0], dtype=np.float64)
        g_idx = int(np.argmin(np.linalg.norm(kp_arr, axis=1)))
        kgrid_info = {
            "n_kpoints": int(kp_arr.shape[0]),
            "gamma_eig_max_diff_eV": float(np.max(np.abs(eig_arr[g_idx] - evals))),
            "band29_vbm_gamma_eV": float(eig_arr[g_idx, 28]),
            "band30_a1p_gamma_eV": float(eig_arr[g_idx, 29]),
            "band31_e_gamma_eV": float(eig_arr[g_idx, 30]),
            "band32_e_gamma_eV": float(eig_arr[g_idx, 31]),
            "band34_cbm_gamma_eV": float(eig_arr[g_idx, 33]),
            "host_gap_gamma_eV": float(eig_arr[g_idx, 33] - eig_arr[g_idx, 28]),
        }

    return {
        "H_sisl": H,
        "DM_sisl": DM,
        "fdf": fdf,
        "H_sym_eV": H_sym_r,
        "S_sym": S_sym_r,
        "DM_sym": np.real(DM_sym).astype(np.float64),
        "evals_eV": evals,
        "evecs": evecs,
        "n_atoms": int(H.geometry.na),
        "n_orbitals": int(H.no),
        "tr_dm_s_real": tr_dm_s_real,
        "electron_count_abs_err": float(abs(tr_dm_s_real - EXPECTED_NV_ELECTRONS)),
        "tr_dm_s_gamma": float(np.real(np.trace(DM_sym @ S_sym))),
        "h_sym_herm_err_eV": h_sym_herm_err,
        "s_sym_herm_err": s_sym_herm_err,
        "h_raw_herm_err_eV": h_raw_herm_err,
        "s_raw_herm_err": s_raw_herm_err,
        "h_imag_max_eV": h_imag_max,
        "s_imag_max": s_imag_max,
        "s_min_eig": s_min_eig,
        "s_max_eig": s_max_eig,
        "s_cond": float(s_max_eig / s_min_eig) if s_min_eig > 0 else float("inf"),
        "stdout_metrics": stdout_metrics,
        "fermi_level_eV": float(fdf.read_fermi_level()),
        "kgrid_info": kgrid_info,
    }


def detect_sisl_p_signs(atom: sisl.Atom, zeta: int = 1, probe_dist_ang: float = 0.5) -> dict[str, float]:
    """Determine Cartesian lobe sign of sisl 2p orbitals (Condon-Shortley phase check).

    In SIESTA/sisl real spherical harmonics, 2px (m=+1) and 2py (m=-1) carry the
    Condon-Shortley minus sign (`-x/r`, `-y/r`) while 2pz (m=0) is `+z/r`.
    Probing `orb.psi` directly guarantees exact vacancy-pointing sp^3 phases.
    """
    dirs = {
        "x": (1, np.array([[probe_dist_ang, 0.0, 0.0]], dtype=np.float64)),
        "y": (-1, np.array([[0.0, probe_dist_ang, 0.0]], dtype=np.float64)),
        "z": (0, np.array([[0.0, 0.0, probe_dist_ang]], dtype=np.float64)),
    }
    signs: dict[str, float] = {}
    for axis, (m_val, dr) in dirs.items():
        matches = [o for o in atom.orbitals if o.l == 1 and o.m == m_val and o.zeta == zeta]
        if len(matches) != 1:
            raise ValueError(f"Expected 1 orbital for l=1, m={m_val}, zeta={zeta} on {atom.symbol}")
        val = float(matches[0].psi(dr)[0])
        if abs(val) < 1.0e-8:
            raise RuntimeError(f"Degenerate psi probe for {matches[0].name()} along +{axis}")
        signs[axis] = 1.0 if val > 0.0 else -1.0
    return signs


def _lowdin_symmetric_ortho(vecs: np.ndarray, metric: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetrically orthogonalize columns of `vecs` in SPD metric `metric`."""
    M = 0.5 * (vecs.T @ metric @ vecs + (vecs.T @ metric @ vecs).T)
    evals, evecs = scipy.linalg.eigh(M)
    if float(evals[0]) <= 1.0e-10:
        raise ValueError(f"Linearly dependent hybrid basis: lambda_min(M)={evals[0]:.3e}")
    M_inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
    return vecs @ M_inv_sqrt, evals


def construct_nv_sp3_hybrids(
    H_sisl: sisl.Hamiltonian,
    S_sym: np.ndarray,
    vacancy_ang: tuple[float, float, float] = (0.0, 0.0, 0.0),
    zetas: tuple[int, ...] = (1, 2),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Construct C_3v-adapted orthonormal sp^3 dangling-bond basis [a1_N, a1_C, ex, ey].

    For each of the 4 vacancy neighbors (atom 0 = N, atoms 1,2,3 = C1,C2,C3):
      1. Compute minimum-image unit vector `u_a` pointing toward `vacancy_ang`.
      2. Build normalized `2s` (l=0, m=0) and `2p_u` (l=1, m=-1,0,+1) NAO vectors
         over `zeta in zetas` in the exact `S_sym` metric, correcting for SIESTA's
         Condon-Shortley phase detected directly via `sisl.AtomicOrbital.psi`.
      3. Form `|h_a> = (1/2) |2s> + (sqrt(3)/2) |2p_u>` and normalize in `S_sym`.
      4. Apply Lowdin symmetric orthogonalization across the 4 dangling bonds.
      5. Rotate by `U_SALC_C3V` into `[a1_N, a1_C, ex, ey]`.
    """
    geom = H_sisl.geometry
    cell_ang = np.asarray(geom.cell, dtype=np.float64)
    r_vac = np.asarray(vacancy_ang, dtype=np.float64)
    no = int(H_sisl.no)

    if geom.atoms[0].symbol != "N" or any(geom.atoms[i].symbol != "C" for i in (1, 2, 3)):
        raise ValueError(
            f"Expected first 4 atoms [N, C, C, C], got {[geom.atoms[i].symbol for i in range(4)]}"
        )

    B_raw = np.zeros((no, 4), dtype=np.float64)
    u_vac_list: list[np.ndarray] = []
    detected_signs: dict[str, dict[str, float]] = {}

    # Compute orbital offsets cleanly from atom orbital counts
    offsets: list[int] = []
    cursor = 0
    for ia in range(geom.na):
        offsets.append(cursor)
        cursor += len(geom.atoms[ia].orbitals)

    for a in range(4):
        atom = geom.atoms[a]
        offset = offsets[a]
        orbs = atom.orbitals
        p_signs = detect_sisl_p_signs(atom, zeta=zetas[0])
        detected_signs[f"atom_{a}_{atom.symbol}"] = p_signs

        disp = minimum_image_vector(r_vac - np.asarray(geom.xyz[a], dtype=np.float64), cell_ang)
        u_a = disp / float(np.linalg.norm(disp))
        u_vac_list.append(u_a)

        def orb_idx(l_val: int, m_val: int, z_val: int) -> int:
            for k, orb in enumerate(orbs):
                if orb.l == l_val and orb.m == m_val and orb.zeta == z_val:
                    return offset + k
            raise KeyError(f"Orbital (l={l_val}, m={m_val}, zeta={z_val}) not found on atom {a}")

        v_s = np.zeros(no, dtype=np.float64)
        v_p = np.zeros(no, dtype=np.float64)
        for z in zetas:
            v_s[orb_idx(0, 0, z)] += 1.0
            v_p[orb_idx(1, +1, z)] += p_signs["x"] * u_a[0]
            v_p[orb_idx(1, -1, z)] += p_signs["y"] * u_a[1]
            v_p[orb_idx(1, 0, z)] += p_signs["z"] * u_a[2]

        v_s /= math.sqrt(float(v_s @ S_sym @ v_s))
        v_p /= math.sqrt(float(v_p @ S_sym @ v_p))
        v_h = 0.5 * v_s + (0.5 * math.sqrt(3.0)) * v_p
        v_h /= math.sqrt(float(v_h @ S_sym @ v_h))
        B_raw[:, a] = v_h

    raw_overlap = B_raw.T @ S_sym @ B_raw
    B_lowdin, raw_ovlp_eigs = _lowdin_symmetric_ortho(B_raw, S_sym)
    B_salc = B_lowdin @ U_SALC_C3V.T

    ortho_err = float(np.max(np.abs(B_salc.T @ S_sym @ B_salc - np.eye(4))))
    if ortho_err > 1.0e-12:
        raise RuntimeError(f"SALC orthonormality violated: {ortho_err:.3e}")

    # Verify positive real-space lobe points toward vacancy on N atom
    probe_vac = (0.6 * u_vac_list[0]).reshape(1, 3)
    probe_away = (-0.6 * u_vac_list[0]).reshape(1, 3)
    atom0 = geom.atoms[0]
    p_s0 = detected_signs[f"atom_0_{atom0.symbol}"]
    u0 = u_vac_list[0]
    def _eval_h0(dr: np.ndarray) -> float:
        o = atom0.orbitals
        s_val = [orb for orb in o if orb.l == 0 and orb.m == 0 and orb.zeta == 1][0].psi(dr)[0]
        px_val = [orb for orb in o if orb.l == 1 and orb.m == 1 and orb.zeta == 1][0].psi(dr)[0]
        py_val = [orb for orb in o if orb.l == 1 and orb.m == -1 and orb.zeta == 1][0].psi(dr)[0]
        pz_val = [orb for orb in o if orb.l == 1 and orb.m == 0 and orb.zeta == 1][0].psi(dr)[0]
        return float(
            0.5 * s_val
            + 0.5 * math.sqrt(3.0) * (p_s0["x"] * u0[0] * px_val + p_s0["y"] * u0[1] * py_val + p_s0["z"] * u0[2] * pz_val)
        )

    psi_toward_vac = _eval_h0(probe_vac)
    psi_away_vac = _eval_h0(probe_away)
    if psi_toward_vac <= psi_away_vac:
        raise RuntimeError(
            f"sp^3 hybrid points away from vacancy! toward={psi_toward_vac:.4f}, away={psi_away_vac:.4f}"
        )

    diag = {
        "zetas": list(zetas),
        "u_vac": [u.tolist() for u in u_vac_list],
        "detected_sisl_p_signs": detected_signs,
        "raw_overlap_matrix": raw_overlap.tolist(),
        "raw_overlap_eigs": [float(x) for x in raw_ovlp_eigs],
        "salc_orthonormality_err": ortho_err,
        "n_hybrid_psi_toward_vac_0p6ang": psi_toward_vac,
        "n_hybrid_psi_away_vac_0p6ang": psi_away_vac,
    }
    return B_salc, diag


def extract_nv_hamiltonian(
    siesta_data: dict[str, Any],
    zetas: tuple[int, ...] = (1, 2),
) -> dict[str, Any]:
    """Project real SIESTA Gamma H_sym onto the 4 C_3v dangling-bond SALCs."""
    H_sym_eV = siesta_data["H_sym_eV"]
    S_sym = siesta_data["S_sym"]
    evals_eV = siesta_data["evals_eV"]
    evecs = siesta_data["evecs"]

    B_salc, proj_diag = construct_nv_sp3_hybrids(
        siesta_data["H_sisl"], S_sym, zetas=zetas
    )
    h1e_raw = B_salc.T @ H_sym_eV @ B_salc
    h1e_eV = 0.5 * (h1e_raw + h1e_raw.T)
    h1e_ha = h1e_eV / HARTREE_TO_EV

    h1e_evals_eV = scipy.linalg.eigvalsh(h1e_eV)
    e_splitting_eV = float(abs(h1e_eV[2, 2] - h1e_eV[3, 3]))
    a1_e_coupling_eV = float(
        np.max(np.abs([h1e_eV[0, 2], h1e_eV[0, 3], h1e_eV[1, 2], h1e_eV[1, 3]]))
    )
    ex_ey_coupling_eV = float(abs(h1e_eV[2, 3]))

    # Projection weights onto SIESTA Gamma eigenstates
    W = B_salc.T @ S_sym @ evecs  # (4, 195)
    weights = W ** 2
    band_total_w = np.sum(weights, axis=0)

    vbm_eV = float(evals_eV[28])  # band 29 (host-like VBM doublet at Gamma)
    cbm_eV = float(evals_eV[33])  # band 34 (host-like CBM doublet at Gamma)
    e_avg_eV = float(0.5 * (h1e_eV[2, 2] + h1e_eV[3, 3]))
    a1p_eig_eV = float(h1e_evals_eV[1])

    e_inside_gap = bool(vbm_eV < e_avg_eV < cbm_eV)
    a1p_inside_gap = bool(vbm_eV < a1p_eig_eV < cbm_eV)

    return {
        "B_salc": B_salc,
        "h1e_nv_eV": h1e_eV,
        "h1e_nv_ha": h1e_ha,
        "h1e_evals_eV": h1e_evals_eV,
        "nv_c3v_e_splitting_eV": e_splitting_eV,
        "nv_c3v_a1_e_coupling_eV": a1_e_coupling_eV,
        "nv_c3v_ex_ey_coupling_eV": ex_ey_coupling_eV,
        "host_vbm_gamma_eV": vbm_eV,
        "host_cbm_gamma_eV": cbm_eV,
        "host_gap_gamma_eV": float(cbm_eV - vbm_eV),
        "defect_band18_eV": float(evals_eV[17]),
        "defect_band18_sp3_weight": float(band_total_w[17]),
        "defect_band30_eV": float(evals_eV[29]),
        "defect_band30_sp3_weight": float(band_total_w[29]),
        "defect_band31_eV": float(evals_eV[30]),
        "defect_band31_sp3_weight": float(band_total_w[30]),
        "defect_band32_eV": float(evals_eV[31]),
        "defect_band32_sp3_weight": float(band_total_w[31]),
        "e_level_avg_eV": e_avg_eV,
        "e_level_inside_gap": e_inside_gap,
        "a1p_level_inside_gap": a1p_inside_gap,
        "band_projection_weights_sum": [float(x) for x in np.sum(weights, axis=1)],
        "projection_diag": proj_diag,
    }


def build_nc3h12_cluster(
    a0_ang: float = DIAMOND_A0_ANG,
    d_ch_ang: float = DEFAULT_D_CH_ANG,
    d_nh_ang: float = DEFAULT_D_NH_ANG,
) -> tuple[list[tuple[str, tuple[float, float, float]]], np.ndarray]:
    """Build exact tetrahedral NC3H12- vacancy cluster (1 N + 3 C + 12 H).

    The 4 heavy atoms match the SIESTA periodic supercell coordinates around
    r_V = (0, 0, 0); each heavy atom is capped with 3 H atoms pointing outward
    along its 3 diamond back-bond directions with d_NH = 1.01 Ang, d_CH = 1.09 Ang.
    """
    d = (
        a0_ang
        * 0.25
        * np.array(
            [
                [+1.0, +1.0, +1.0],  # N
                [+1.0, -1.0, -1.0],  # C1
                [-1.0, +1.0, -1.0],  # C2
                [-1.0, -1.0, +1.0],  # C3
            ],
            dtype=np.float64,
        )
    )
    d_hat = d / np.linalg.norm(d, axis=1, keepdims=True)
    u_vac = -d_hat

    elems = ("N", "C", "C", "C")
    d_xh = (d_nh_ang, d_ch_ang, d_ch_ang, d_ch_ang)
    atoms: list[tuple[str, tuple[float, float, float]]] = [
        (elems[a], (float(d[a, 0]), float(d[a, 1]), float(d[a, 2]))) for a in range(4)
    ]
    for a in range(4):
        for b in range(4):
            if b == a:
                continue
            r_h = d[a] + d_xh[a] * (-d_hat[b])
            atoms.append(("H", (float(r_h[0]), float(r_h[1]), float(r_h[2]))))
    return atoms, u_vac


def compute_pyscf_nc3h12_coulomb(
    a0_ang: float = DIAMOND_A0_ANG,
    d_ch_ang: float = DEFAULT_D_CH_ANG,
    d_nh_ang: float = DEFAULT_D_NH_ANG,
    basis: str = "sto-3g",
    eps_inf: float = DIAMOND_EPS_INF,
) -> dict[str, Any]:
    """Run PySCF ROHF on NC3H12- (charge=-1, spin=2) and compute (pq|rs) Coulomb integrals.

    Projects onto the 4 Lowdin-orthogonalized vacancy-pointing sp^3 dangling-bond
    SALCs [a1_N, a1_C, ex, ey] matching SIESTA's exact basis ordering, and also
    computes an ROHF 4-MO-projected sensitivity comparison (`g2e_proj_*`).
    """
    atoms, u_vac = build_nc3h12_cluster(a0_ang=a0_ang, d_ch_ang=d_ch_ang, d_nh_ang=d_nh_ang)
    mol = gto.M(atom=atoms, basis=basis, charge=-1, spin=2, unit="Ang", verbose=0)
    mf = scf.ROHF(mol).run()
    if not mf.converged:
        raise RuntimeError("PySCF ROHF on NC3H12- failed to converge.")

    S_ao = np.asarray(mol.intor("int1e_ovlp"), dtype=np.float64)
    ao_labels = mol.ao_labels(fmt=False)

    H_raw = np.zeros((mol.nao, 4), dtype=np.float64)
    for a in range(4):
        idx_2s = [i for i, l in enumerate(ao_labels) if l[0] == a and l[2] == "2s"]
        idx_px = [i for i, l in enumerate(ao_labels) if l[0] == a and l[2] == "2p" and l[3] == "x"]
        idx_py = [i for i, l in enumerate(ao_labels) if l[0] == a and l[2] == "2p" and l[3] == "y"]
        idx_pz = [i for i, l in enumerate(ao_labels) if l[0] == a and l[2] == "2p" and l[3] == "z"]
        if any(len(lst) != 1 for lst in (idx_2s, idx_px, idx_py, idx_pz)):
            raise ValueError(f"Expected unique 2s/2p AOs on atom {a} for basis='{basis}'")
        H_raw[idx_2s[0], a] = 0.5
        H_raw[idx_px[0], a] = 0.5 * math.sqrt(3.0) * u_vac[a, 0]
        H_raw[idx_py[0], a] = 0.5 * math.sqrt(3.0) * u_vac[a, 1]
        H_raw[idx_pz[0], a] = 0.5 * math.sqrt(3.0) * u_vac[a, 2]
        H_raw[:, a] /= math.sqrt(float(H_raw[:, a] @ S_ao @ H_raw[:, a]))

    H_lowdin, raw_ovlp_eigs = _lowdin_symmetric_ortho(H_raw, S_ao)
    C_salc = H_lowdin @ U_SALC_C3V.T
    ortho_err = float(np.max(np.abs(C_salc.T @ S_ao @ C_salc - np.eye(4))))
    if ortho_err > 1.0e-12:
        raise RuntimeError(f"PySCF SALC orthonormality violated: {ortho_err:.3e}")

    # Occupied MO overlap check (18 doubly + 2 singly occupied = 20 alpha MOs)
    C_mo = np.asarray(mf.mo_coeff, dtype=np.float64)
    W_mo = C_salc.T @ S_ao @ C_mo
    occ_weights = np.sum(W_mo[:, :20] ** 2, axis=1)

    # Exact 4-index Coulomb integrals in chemist's notation (pq|rs)
    g2e_bare_ha = np.asarray(
        ao2mo.general(mol, (C_salc, C_salc, C_salc, C_salc), compact=False),
        dtype=np.float64,
    ).reshape(4, 4, 4, 4)
    g2e_screened_ha = g2e_bare_ha / float(eps_inf)

    # Check 8-fold real chemist symmetry & C_3v degeneracy
    sym_err = float(
        max(
            np.max(np.abs(g2e_bare_ha - g2e_bare_ha.transpose(1, 0, 2, 3))),
            np.max(np.abs(g2e_bare_ha - g2e_bare_ha.transpose(0, 1, 3, 2))),
            np.max(np.abs(g2e_bare_ha - g2e_bare_ha.transpose(2, 3, 0, 1))),
        )
    )
    c3v_u_ee_err = float(abs(g2e_bare_ha[2, 2, 2, 2] - g2e_bare_ha[3, 3, 3, 3]))
    c3v_u_ne_err = float(abs(g2e_bare_ha[0, 0, 2, 2] - g2e_bare_ha[0, 0, 3, 3]))
    c3v_u_ce_err = float(abs(g2e_bare_ha[1, 1, 2, 2] - g2e_bare_ha[1, 1, 3, 3]))

    # Sensitivity check: project Lowdin sp^3 SALCs onto the 4 defect ROHF MOs [16,17,18,19]
    C4 = C_mo[:, 16:20]
    O4 = C4.T @ S_ao @ C_salc
    U_p, sv_p, Vt_p = np.linalg.svd(O4)
    C_proj = C4 @ (U_p @ Vt_p)
    g2e_proj_bare_ha = np.asarray(
        ao2mo.general(mol, (C_proj, C_proj, C_proj, C_proj), compact=False),
        dtype=np.float64,
    ).reshape(4, 4, 4, 4)

    return {
        "rohf_converged": bool(mf.converged),
        "rohf_energy_ha": float(mf.e_tot),
        "n_ao": int(mol.nao),
        "n_elec_cluster": int(mol.nelectron),
        "nelec_alpha_beta": [int(mol.nelec[0]), int(mol.nelec[1])],
        "basis": basis,
        "eps_inf": float(eps_inf),
        "d_ch_ang": float(d_ch_ang),
        "d_nh_ang": float(d_nh_ang),
        "rohf_mo_16_19_ha": [float(mf.mo_energy[i]) for i in range(16, 20)],
        "rohf_e_degen_err_ha": float(abs(mf.mo_energy[18] - mf.mo_energy[19])),
        "raw_overlap_eigs": [float(x) for x in raw_ovlp_eigs],
        "salc_orthonormality_err": ortho_err,
        "salc_occ_mo_weights": [float(x) for x in occ_weights],
        "g2e_bare_ha": g2e_bare_ha,
        "g2e_screened_ha": g2e_screened_ha,
        "g2e_8fold_sym_err_ha": sym_err,
        "g2e_c3v_u_ee_err_ha": c3v_u_ee_err,
        "g2e_c3v_u_ne_err_ha": c3v_u_ne_err,
        "g2e_c3v_u_ce_err_ha": c3v_u_ce_err,
        "g2e_bare_diag_ha": [float(g2e_bare_ha[p, p, p, p]) for p in range(4)],
        "g2e_screened_diag_eV": [
            float(g2e_screened_ha[p, p, p, p] * HARTREE_TO_EV) for p in range(4)
        ],
        "k_ex_ey_bare_ha": float(g2e_bare_ha[2, 3, 3, 2]),
        "k_ex_ey_screened_eV": float(g2e_screened_ha[2, 3, 3, 2] * HARTREE_TO_EV),
        "k_a1c_ex_screened_eV": float(g2e_screened_ha[1, 2, 2, 1] * HARTREE_TO_EV),
        "proj_4mo_singular_values": [float(x) for x in sv_p],
        "g2e_proj_bare_ha": g2e_proj_bare_ha,
        "g2e_proj_diag_bare_ha": [float(g2e_proj_bare_ha[p, p, p, p]) for p in range(4)],
        "g2e_proj_k_ex_ey_screened_eV": float(
            g2e_proj_bare_ha[2, 3, 3, 2] / eps_inf * HARTREE_TO_EV
        ),
    }


def run_fci_sanity_check(
    h1e_ha: np.ndarray,
    g2e_ha: np.ndarray,
    n_elec: int = NV_ACTIVE_ELEC,
) -> dict[str, Any]:
    """Exact PySCF FCI sanity check for the 4-orbital, 6-electron NV- active space."""
    norb = int(h1e_ha.shape[0])
    if norb != 4 or n_elec != 6:
        raise ValueError(f"Expected (norb=4, n_elec=6), got ({norb}, {n_elec})")

    # Triplet sector (Ms = +1: na=4, nb=2)
    solver_t = fci.direct_spin1.FCI()
    solver_t.spin = 2
    e_trip, ci_trip = solver_t.kernel(h1e_ha, g2e_ha, norb, (4, 2), nroots=5)
    e_trip = np.atleast_1d(e_trip)
    s2_trip = [float(solver_t.spin_square(c, norb, (4, 2))[0]) for c in ci_trip]

    # Ms = 0 sector (na=3, nb=3): contains S=0 singlets (1E, 1A1) and S=1, Ms=0 triplets
    solver_s0 = fci.direct_spin1.FCI()
    solver_s0.spin = 0
    e_s0, ci_s0 = solver_s0.kernel(h1e_ha, g2e_ha, norb, (3, 3), nroots=8)
    e_s0 = np.atleast_1d(e_s0)
    s2_s0 = [float(solver_s0.spin_square(c, norb, (3, 3))[0]) for c in ci_s0]

    singlets = [
        (float(e), float(s2)) for e, s2 in zip(e_s0, s2_s0) if s2 < 0.1
    ]
    if len(singlets) < 3:
        raise RuntimeError(f"Expected >= 3 singlet roots (1E doublet + 1A1), got {len(singlets)}")

    e_3a2 = float(e_trip[0])
    e_1e_1, s2_1e_1 = singlets[0]
    e_1e_2, s2_1e_2 = singlets[1]
    e_1a1, s2_1a1 = singlets[2]
    e_3e_1 = float(e_trip[1])
    e_3e_2 = float(e_trip[2])

    return {
        "e_3A2_ha": e_3a2,
        "e_1E_ha": e_1e_1,
        "e_1A1_ha": e_1a1,
        "e_3E_ha": e_3e_1,
        "s2_3A2": float(s2_trip[0]),
        "s2_1E": [s2_1e_1, s2_1e_2],
        "s2_1A1": s2_1a1,
        "fci_vertical_gap_1E_minus_3A2_eV": float((e_1e_1 - e_3a2) * HARTREE_TO_EV),
        "fci_vertical_gap_1A1_minus_3A2_eV": float((e_1a1 - e_3a2) * HARTREE_TO_EV),
        "fci_vertical_gap_1A1_minus_1E_eV": float((e_1a1 - e_1e_1) * HARTREE_TO_EV),
        "fci_vertical_gap_3E_minus_3A2_eV": float((e_3e_1 - e_3a2) * HARTREE_TO_EV),
        "fci_1E_degeneracy_err_eV": float(abs(e_1e_2 - e_1e_1) * HARTREE_TO_EV),
        "fci_3E_degeneracy_err_eV": float(abs(e_3e_2 - e_3e_1) * HARTREE_TO_EV),
        "fci_sz0_triplet_match_err_eV": float(abs(e_s0[0] - e_3a2) * HARTREE_TO_EV),
        "triplet_roots_rel_eV": [float((e - e_3a2) * HARTREE_TO_EV) for e in e_trip],
        "sz0_roots_rel_eV": [
            {"rel_eV": float((e - e_3a2) * HARTREE_TO_EV), "s2": s2}
            for e, s2 in zip(e_s0, s2_s0)
        ],
    }


def build_nv_active_space(
    siesta_run_dir: Path = DEFAULT_SIESTA_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    run_siesta_if_missing: bool = False,
    force_run_siesta: bool = False,
    eps_inf: float = DIAMOND_EPS_INF,
    zetas: tuple[int, ...] = (1, 2),
) -> dict[str, Any]:
    """End-to-end Phase 4 P4-T01a builder: SIESTA bath + PySCF Coulomb + FCI + artifacts."""
    pseudo_checks = verify_pseudopotential_checksums()

    hsx_path = siesta_run_dir / "nv_diamond.HSX"
    if force_run_siesta or (run_siesta_if_missing and not hsx_path.is_file()):
        siesta_run_info = run_nv_siesta(run_dir=siesta_run_dir, overwrite=True)
    else:
        if not hsx_path.is_file():
            raise FileNotFoundError(
                f"SIESTA HSX output not found: {hsx_path}. Pass run_siesta_if_missing=True."
            )
        stdout_path = siesta_run_dir / "siesta.out"
        siesta_run_info = parse_nv_siesta_output(stdout_path.read_text(encoding="utf-8"))
        siesta_run_info["run_dir"] = str(siesta_run_dir)

    siesta_data = load_nv_siesta_gamma(run_dir=siesta_run_dir)
    proj = extract_nv_hamiltonian(siesta_data, zetas=zetas)
    coul = compute_pyscf_nc3h12_coulomb(eps_inf=eps_inf)

    fci_screened = run_fci_sanity_check(proj["h1e_nv_ha"], coul["g2e_screened_ha"])
    fci_bare = run_fci_sanity_check(proj["h1e_nv_ha"], coul["g2e_bare_ha"])
    fci_proj_screened = run_fci_sanity_check(
        proj["h1e_nv_ha"], coul["g2e_proj_bare_ha"] / eps_inf
    )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    npz_path = artifacts_dir / "nv_active_space.npz"
    np.savez(
        npz_path,
        h1e_nv_ha=proj["h1e_nv_ha"],
        h1e_nv_eV=proj["h1e_nv_eV"],
        g2e_screened_ha=coul["g2e_screened_ha"],
        g2e_bare_ha=coul["g2e_bare_ha"],
        orbital_labels=np.array(ORBITAL_LABELS),
        n_elec=np.int64(NV_ACTIVE_ELEC),
        n_orb=np.int64(4),
        eps_inf=np.float64(eps_inf),
        E_core_ha=np.float64(0.0),
        hartree_to_eV=np.float64(HARTREE_TO_EV),
        # SIESTA bath diagnostics
        siesta_n_atoms=np.int64(siesta_data["n_atoms"]),
        siesta_n_orbitals=np.int64(siesta_data["n_orbitals"]),
        siesta_tr_dm_s=np.float64(siesta_data["tr_dm_s_real"]),
        siesta_fermi_level_eV=np.float64(siesta_data["fermi_level_eV"]),
        siesta_s_min_eig=np.float64(siesta_data["s_min_eig"]),
        siesta_s_max_eig=np.float64(siesta_data["s_max_eig"]),
        siesta_h_sym_herm_err_eV=np.float64(siesta_data["h_sym_herm_err_eV"]),
        siesta_s_sym_herm_err=np.float64(siesta_data["s_sym_herm_err"]),
        siesta_gamma_evals_eV=siesta_data["evals_eV"],
        siesta_host_vbm_gamma_eV=np.float64(proj["host_vbm_gamma_eV"]),
        siesta_host_cbm_gamma_eV=np.float64(proj["host_cbm_gamma_eV"]),
        B_salc=proj["B_salc"],
        double_counting_note=np.array(DOUBLE_COUNTING_NOTE),
    )

    metrics: dict[str, Any] = {
        "task_id": "P4-T01a",
        "hypothesis_id": "H-401",
        "parent_commit": PARENT_COMMIT,
        "pseudopotential_checks": pseudo_checks,
        # Top-level acceptance metrics
        "siesta_nv_scf_converged": bool(siesta_run_info["scf_converged"]),
        "siesta_job_completed": bool(siesta_run_info["job_completed"]),
        "siesta_scf_iterations": siesta_run_info.get("scf_iterations"),
        "siesta_last_dmax": siesta_run_info.get("last_scf_dmax"),
        "siesta_total_energy_eV": siesta_run_info.get("total_energy_eV"),
        "siesta_fermi_level_eV": siesta_data["fermi_level_eV"],
        "siesta_fft_mesh_dims": siesta_run_info.get("fft_mesh_dims"),
        "siesta_mesh_cutoff_used_Ry": siesta_run_info.get("mesh_cutoff_used_Ry"),
        "n_atoms": siesta_data["n_atoms"],
        "n_orbitals": siesta_data["n_orbitals"],
        "tr_dm_s_real": siesta_data["tr_dm_s_real"],
        "electron_count_abs_err": siesta_data["electron_count_abs_err"],
        "h_sym_herm_err_eV": siesta_data["h_sym_herm_err_eV"],
        "s_sym_herm_err": siesta_data["s_sym_herm_err"],
        "h_raw_herm_err_eV": siesta_data["h_raw_herm_err_eV"],
        "s_raw_herm_err": siesta_data["s_raw_herm_err"],
        "s_min_eig_gamma": siesta_data["s_min_eig"],
        "s_max_eig_gamma": siesta_data["s_max_eig"],
        "s_cond_gamma": siesta_data["s_cond"],
        "kgrid_info": siesta_data["kgrid_info"],
        # Defect manifold C_3v & band-gap metrics
        "orbital_labels": list(ORBITAL_LABELS),
        "h1e_nv_eV": proj["h1e_nv_eV"].tolist(),
        "h1e_nv_ha": proj["h1e_nv_ha"].tolist(),
        "h1e_evals_eV": [float(x) for x in proj["h1e_evals_eV"]],
        "nv_c3v_e_splitting_eV": proj["nv_c3v_e_splitting_eV"],
        "nv_c3v_a1_e_coupling_eV": proj["nv_c3v_a1_e_coupling_eV"],
        "nv_c3v_ex_ey_coupling_eV": proj["nv_c3v_ex_ey_coupling_eV"],
        "host_vbm_gamma_eV": proj["host_vbm_gamma_eV"],
        "host_cbm_gamma_eV": proj["host_cbm_gamma_eV"],
        "host_gap_gamma_eV": proj["host_gap_gamma_eV"],
        "e_level_avg_eV": proj["e_level_avg_eV"],
        "e_level_inside_gap": proj["e_level_inside_gap"],
        "a1p_level_inside_gap": proj["a1p_level_inside_gap"],
        "defect_band18_eV": proj["defect_band18_eV"],
        "defect_band18_sp3_weight": proj["defect_band18_sp3_weight"],
        "defect_band30_eV": proj["defect_band30_eV"],
        "defect_band30_sp3_weight": proj["defect_band30_sp3_weight"],
        "defect_band31_eV": proj["defect_band31_eV"],
        "defect_band31_sp3_weight": proj["defect_band31_sp3_weight"],
        "defect_band32_eV": proj["defect_band32_eV"],
        "defect_band32_sp3_weight": proj["defect_band32_sp3_weight"],
        "projection_diag": proj["projection_diag"],
        # PySCF NC3H12- Coulomb integrals (without bulky 4D tensors in JSON)
        "pyscf_nc3h12": {
            k: v
            for k, v in coul.items()
            if k not in ("g2e_bare_ha", "g2e_screened_ha", "g2e_proj_bare_ha")
        },
        # FCI sanity checks
        "fci_vertical_gap_1E_minus_3A2_eV": fci_screened["fci_vertical_gap_1E_minus_3A2_eV"],
        "fci_screened": fci_screened,
        "fci_bare_sensitivity": {
            "fci_vertical_gap_1E_minus_3A2_eV": fci_bare["fci_vertical_gap_1E_minus_3A2_eV"],
            "fci_vertical_gap_1A1_minus_3A2_eV": fci_bare["fci_vertical_gap_1A1_minus_3A2_eV"],
            "fci_vertical_gap_3E_minus_3A2_eV": fci_bare["fci_vertical_gap_3E_minus_3A2_eV"],
        },
        "fci_4mo_proj_screened_sensitivity": {
            "fci_vertical_gap_1E_minus_3A2_eV": fci_proj_screened[
                "fci_vertical_gap_1E_minus_3A2_eV"
            ],
            "fci_vertical_gap_1A1_minus_3A2_eV": fci_proj_screened[
                "fci_vertical_gap_1A1_minus_3A2_eV"
            ],
            "fci_vertical_gap_3E_minus_3A2_eV": fci_proj_screened[
                "fci_vertical_gap_3E_minus_3A2_eV"
            ],
        },
        "double_counting_note": DOUBLE_COUNTING_NOTE,
        "active_space_npz": str(npz_path),
    }

    config = {
        "task_id": "P4-T01a",
        "hypothesis_id": "H-401",
        "parent_commit": PARENT_COMMIT,
        "siesta": {
            "a0_ang": DIAMOND_A0_ANG,
            "supercell": "2x2x2 primitive FCC diamond (15 atoms: C14 N1)",
            "net_charge": -1.0,
            "expected_electrons": EXPECTED_NV_ELECTRONS,
            "pao_basis_size": "DZP",
            "pao_energy_shift_mev": 150.0,
            "xc": "GGA-PBE",
            "mesh_cutoff_ry": 250.0,
            "kgrid": [2, 2, 2],
            "electronic_temp_k": 300.0,
            "dm_mixing_weight": 0.05,
            "dm_number_pulay": 8,
            "dm_tolerance": 1.0e-6,
            "max_scf_iterations": 150,
            "spin": "non-polarized",
            "projection_zetas": list(zetas),
            "c_pseudo": str(DEFAULT_C_PSEUDO),
            "n_pseudo": str(DEFAULT_N_PSEUDO),
        },
        "pyscf_coulomb": {
            "cluster": "tetrahedral NC3H12-",
            "basis": "sto-3g",
            "charge": -1,
            "spin": 2,
            "method": "ROHF",
            "d_ch_ang": DEFAULT_D_CH_ANG,
            "d_nh_ang": DEFAULT_D_NH_ANG,
            "eps_inf": eps_inf,
            "integral_notation": "chemist (pq|rs)",
            "double_counting_note": DOUBLE_COUNTING_NOTE,
        },
        "active_space": {
            "orbital_labels": list(ORBITAL_LABELS),
            "n_orb": 4,
            "n_elec": NV_ACTIVE_ELEC,
            "E_core_ha": 0.0,
            "bundle_path": str(npz_path),
        },
    }

    (artifacts_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    (artifacts_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    (artifacts_dir / "git_sha.txt").write_text(PARENT_COMMIT + "\n", encoding="utf-8")

    return metrics


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Run/build Phase 4 P4-T01a SIESTA NV- bath & PySCF active space."
    )
    parser.add_argument("--run-siesta", action="store_true", help="Force re-run SIESTA SCF.")
    parser.add_argument(
        "--run-siesta-if-missing",
        action="store_true",
        help="Run SIESTA SCF only if HSX is missing.",
    )
    args = parser.parse_args()
    metrics = build_nv_active_space(
        run_siesta_if_missing=args.run_siesta_if_missing,
        force_run_siesta=args.run_siesta,
    )
    summary = {
        "siesta_nv_scf_converged": metrics["siesta_nv_scf_converged"],
        "siesta_scf_iterations": metrics["siesta_scf_iterations"],
        "tr_dm_s_real": metrics["tr_dm_s_real"],
        "electron_count_abs_err": metrics["electron_count_abs_err"],
        "s_min_eig_gamma": metrics["s_min_eig_gamma"],
        "nv_c3v_e_splitting_eV": metrics["nv_c3v_e_splitting_eV"],
        "nv_c3v_a1_e_coupling_eV": metrics["nv_c3v_a1_e_coupling_eV"],
        "e_level_avg_eV": metrics["e_level_avg_eV"],
        "e_level_inside_gap": metrics["e_level_inside_gap"],
        "a1p_level_inside_gap": metrics["a1p_level_inside_gap"],
        "h1e_evals_eV": metrics["h1e_evals_eV"],
        "fci_vertical_gap_1E_minus_3A2_eV": metrics["fci_vertical_gap_1E_minus_3A2_eV"],
        "fci_vertical_gap_1A1_minus_1E_eV": metrics["fci_screened"]["fci_vertical_gap_1A1_minus_1E_eV"],
        "fci_vertical_gap_3E_minus_3A2_eV": metrics["fci_screened"]["fci_vertical_gap_3E_minus_3A2_eV"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _main()
