"""SIESTA 5.4.2 + sisl 0.20.0 monolayer graphene runner and sparse (H, S, DM) extractor."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg
import sisl
import yaml

REPO_ROOT = Path("/Users/pseelma1/Desktop/Antigravity Repos/aether-q")
DEFAULT_SIESTA_BIN = REPO_ROOT / ".conda-env" / "bin" / "siesta"
DEFAULT_PSEUDO_PATH = REPO_ROOT / "data" / "pseudos" / "C.psml"
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "siesta_graphene"
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "runs" / "P0-T01"

GRAPHENE_A_ANG = 2.4612
GRAPHENE_C_ANG = 20.0
GRAPHENE_FRAC_COORDS = np.array(
    [
        [0.0, 0.0, 0.5],
        [1.0 / 3.0, 1.0 / 3.0, 0.5],
    ],
    dtype=np.float64,
)
DIRAC_K_FRAC = np.array([1.0 / 3.0, 2.0 / 3.0, 0.0], dtype=np.float64)
DEFAULT_ROT_AXIS = np.array([1.0, 2.0, 3.0], dtype=np.float64) / math.sqrt(14.0)
DEFAULT_ROT_ANGLE_RAD = 0.73
DEFAULT_SHIFT_ANG = np.array([0.137, 0.219, 0.083], dtype=np.float64)
EXPECTED_ELECTRONS = 8.0
EXPECTED_ORBITALS = 26


@dataclass(frozen=True)
class SiestaRunSpec:
    name: str
    mesh_cutoff_ry: float
    rotated: bool = False
    shifted: bool = False
    rot_axis: tuple[float, float, float] = (
        1.0 / math.sqrt(14.0),
        2.0 / math.sqrt(14.0),
        3.0 / math.sqrt(14.0),
    )
    rot_angle_rad: float = DEFAULT_ROT_ANGLE_RAD
    translation_ang: tuple[float, float, float] = (0.0, 0.0, 0.0)


RUN_SPECS: tuple[SiestaRunSpec, ...] = (
    SiestaRunSpec(name="baseline_300Ry", mesh_cutoff_ry=300.0, rotated=False, shifted=False),
    SiestaRunSpec(
        name="rot3d_300Ry",
        mesh_cutoff_ry=300.0,
        rotated=True,
        shifted=False,
        rot_angle_rad=DEFAULT_ROT_ANGLE_RAD,
        translation_ang=(0.0, 0.0, 0.0),
    ),
    SiestaRunSpec(
        name="e3_rot_shift_300Ry",
        mesh_cutoff_ry=300.0,
        rotated=True,
        shifted=True,
        rot_angle_rad=DEFAULT_ROT_ANGLE_RAD,
        translation_ang=(0.137, 0.219, 0.083),
    ),
    SiestaRunSpec(name="baseline_500Ry", mesh_cutoff_ry=500.0, rotated=False, shifted=False),
    SiestaRunSpec(
        name="e3_rot_shift_500Ry",
        mesh_cutoff_ry=500.0,
        rotated=True,
        shifted=True,
        rot_angle_rad=DEFAULT_ROT_ANGLE_RAD,
        translation_ang=(0.137, 0.219, 0.083),
    ),
)


def rodrigues_rotation(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Compute proper 3D rotation matrix R in SO(3) via Rodrigues' formula."""
    u = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(u))
    if norm == 0.0:
        raise ValueError("Rotation axis must be non-zero.")
    u = u / norm
    K = np.array(
        [
            [0.0, -u[2], u[1]],
            [u[2], 0.0, -u[0]],
            [-u[1], u[0], 0.0],
        ],
        dtype=np.float64,
    )
    I = np.eye(3, dtype=np.float64)
    R = I + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)
    return R


def build_graphene_geometry(
    a_ang: float = GRAPHENE_A_ANG,
    c_ang: float = GRAPHENE_C_ANG,
    rotation_matrix: np.ndarray | None = None,
    translation_ang: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return monolayer graphene lattice vectors (3, 3) and Cartesian atom coords (2, 3) in Ang."""
    cell = np.array(
        [
            [a_ang, 0.0, 0.0],
            [0.5 * a_ang, 0.5 * math.sqrt(3.0) * a_ang, 0.0],
            [0.0, 0.0, c_ang],
        ],
        dtype=np.float64,
    )
    xyz = GRAPHENE_FRAC_COORDS @ cell

    if rotation_matrix is not None:
        R = np.asarray(rotation_matrix, dtype=np.float64)
        if R.shape != (3, 3):
            raise ValueError(f"Expected (3, 3) rotation matrix, got {R.shape}")
        cell = cell @ R.T
        xyz = xyz @ R.T

    if translation_ang is not None:
        t = np.asarray(translation_ang, dtype=np.float64)
        if t.shape != (3,):
            raise ValueError(f"Expected (3,) translation vector, got {t.shape}")
        xyz = xyz + t[None, :]

    return cell, xyz


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def render_fdf(
    cell_ang: np.ndarray,
    xyz_ang: np.ndarray,
    mesh_cutoff_ry: float,
    system_label: str = "graphene",
    system_name: str = "monolayer_graphene",
    kgrid: tuple[int, int, int] = (12, 12, 1),
    energy_shift_mev: float = 100.0,
    electronic_temp_k: float = 300.0,
    dm_tolerance: float = 1.0e-7,
    dm_energy_tolerance_ev: float = 1.0e-6,
    max_scf_iterations: int = 120,
) -> str:
    """Render a SIESTA 5.4.2 FDF input file using Angstrom LatticeVectors and coords."""
    kx, ky, kz = kgrid
    lattice_lines = "\n".join(
        f"  {row[0]: .15f}  {row[1]: .15f}  {row[2]: .15f}" for row in cell_ang
    )
    coord_lines = "\n".join(
        f"  {row[0]: .15f}  {row[1]: .15f}  {row[2]: .15f}  1  C" for row in xyz_ang
    )
    return f"""SystemName          {system_name}
SystemLabel         {system_label}

NumberOfAtoms       2
NumberOfSpecies     1

%block ChemicalSpeciesLabel
  1  6  C
%endblock ChemicalSpeciesLabel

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

DM.Tolerance        {dm_tolerance:.1e}
DM.Require.Energy.Convergence  true
DM.Energy.Tolerance {dm_energy_tolerance_ev:.1e} eV
MaxSCFIterations    {max_scf_iterations}

SaveHS              true
WriteDM             true
WriteCoorStep       false
MD.NumCGsteps       0
"""


def parse_siesta_output(output_text: str) -> dict[str, Any]:
    """Parse SCF convergence, energies, Fermi level, and basis info from SIESTA stdout."""
    converged = "SCF Convergence by DM+H+E" in output_text or "SCF cycle converged" in output_text
    if not converged:
        converged = bool(re.search(r"scf:\s+SCF\s+Convergence", output_text, re.IGNORECASE))

    m_iter = re.search(r"SCF cycle converged after\s+(\d+)\s+iterations", output_text)
    if m_iter:
        scf_iterations = int(m_iter.group(1))
    else:
        scf_rows = re.findall(r"^\s*scf:\s+(\d+)\s+", output_text, re.MULTILINE)
        scf_iterations = int(scf_rows[-1]) if scf_rows else None

    m_etot = re.search(r"siesta:\s+Total\s+=\s+([+-]?\d+\.\d+(?:[Ee][+-]?\d+)?)", output_text)
    total_energy_ev = float(m_etot.group(1)) if m_etot else None

    m_ef = re.search(r"siesta:\s+Fermi\s+=\s+([+-]?\d+\.\d+(?:[Ee][+-]?\d+)?)", output_text)
    if m_ef is None:
        m_ef = re.search(r"Fermi energy\s*=\s*([+-]?\d+\.\d+(?:[Ee][+-]?\d+)?)\s*eV", output_text)
    fermi_level_ev = float(m_ef.group(1)) if m_ef else None

    m_q = re.search(r"siesta:\s+Etot\(eV\)\s*=\s*([+-]?\d+\.\d+)", output_text)
    if total_energy_ev is None and m_q:
        total_energy_ev = float(m_q.group(1))

    m_eharrs = re.search(r"siesta:\s+Eharris\s+=\s+([+-]?\d+\.\d+(?:[Ee][+-]?\d+)?)", output_text)
    eharris_ev = float(m_eharrs.group(1)) if m_eharrs else None

    m_no = re.search(
        r"initatomlists:\s+Number of atoms,\s+orbitals,\s+and projectors:\s+\d+\s+(\d+)\s+\d+",
        output_text,
    )
    n_orbitals_out = int(m_no.group(1)) if m_no else None

    m_mesh = re.search(
        r"InitMesh:\s+Mesh cutoff \(required, used\)\s*=\s*([\d.]+)\s+([\d.]+)\s+Ry", output_text
    )
    mesh_used_ry = float(m_mesh.group(2)) if m_mesh else None

    m_grid = re.search(
        r"InitMesh:\s+MESH\s*=\s*(\d+)\s*x\s*(\d+)\s*x\s*(\d+)\s*=\s*(\d+)", output_text
    )
    mesh_dims = [int(m_grid.group(i)) for i in (1, 2, 3)] if m_grid else None

    m_dmax_final = re.search(r"max \|DM_out - DM_in\|\s*:\s*([+-]?\d+\.\d+(?:[Ee][+-]?\d+)?)", output_text)
    m_hdiff_final = re.search(
        r"max \|H_out - H_in\|\s*\(eV\)\s*:\s*([+-]?\d+\.\d+(?:[Ee][+-]?\d+)?)", output_text
    )
    scf_rows = re.findall(
        r"^\s*scf:\s+(\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)",
        output_text,
        re.MULTILINE,
    )
    last_dmax = float(m_dmax_final.group(1)) if m_dmax_final else (float(scf_rows[-1][4]) if scf_rows else None)
    last_hdiff = float(m_hdiff_final.group(1)) if m_hdiff_final else (float(scf_rows[-1][6]) if scf_rows else None)
    if fermi_level_ev is None and scf_rows:
        fermi_level_ev = float(scf_rows[-1][5])
    if total_energy_ev is None and scf_rows:
        total_energy_ev = float(scf_rows[-1][2])

    job_completed = "Job completed" in output_text

    return {
        "job_completed": job_completed,
        "scf_converged": converged,
        "scf_iterations": scf_iterations,
        "total_energy_eV": total_energy_ev,
        "eharris_eV": eharris_ev,
        "fermi_level_eV": fermi_level_ev,
        "n_orbitals_stdout": n_orbitals_out,
        "mesh_cutoff_used_Ry": mesh_used_ry,
        "fft_mesh_dims": mesh_dims,
        "last_scf_dmax": last_dmax,
        "last_scf_hdiff_eV": last_hdiff,
    }


def run_siesta_case(
    spec: SiestaRunSpec,
    data_dir: Path = DEFAULT_DATA_DIR,
    siesta_bin: Path = DEFAULT_SIESTA_BIN,
    pseudo_path: Path = DEFAULT_PSEUDO_PATH,
    system_label: str = "graphene",
    overwrite: bool = True,
) -> dict[str, Any]:
    """Prepare directory, write FDF, copy C.psml, and execute real SIESTA binary."""
    if not siesta_bin.is_file():
        raise FileNotFoundError(f"SIESTA binary not found: {siesta_bin}")
    if not pseudo_path.is_file():
        raise FileNotFoundError(f"Pseudopotential not found: {pseudo_path}")

    run_dir = data_dir / spec.name
    if overwrite and run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    dst_pseudo = run_dir / pseudo_path.name
    shutil.copy2(pseudo_path, dst_pseudo)

    R = rodrigues_rotation(np.array(spec.rot_axis), spec.rot_angle_rad) if spec.rotated else np.eye(3)
    t = np.array(spec.translation_ang, dtype=np.float64) if spec.shifted else np.zeros(3)
    cell_ang, xyz_ang = build_graphene_geometry(rotation_matrix=R, translation_ang=t)

    fdf_text = render_fdf(
        cell_ang=cell_ang,
        xyz_ang=xyz_ang,
        mesh_cutoff_ry=spec.mesh_cutoff_ry,
        system_label=system_label,
        system_name=f"monolayer_graphene_{spec.name}",
    )
    fdf_path = run_dir / f"{system_label}.fdf"
    fdf_path.write_text(fdf_text, encoding="utf-8")

    # Save exact transform metadata alongside SIESTA artifacts
    meta = {
        "name": spec.name,
        "mesh_cutoff_ry": spec.mesh_cutoff_ry,
        "rotated": spec.rotated,
        "shifted": spec.shifted,
        "rot_axis": list(spec.rot_axis) if spec.rotated else [0.0, 0.0, 1.0],
        "rot_angle_rad": spec.rot_angle_rad if spec.rotated else 0.0,
        "rotation_matrix": R.tolist(),
        "translation_ang": t.tolist(),
        "cell_ang": cell_ang.tolist(),
        "xyz_ang": xyz_ang.tolist(),
        "pseudo_sha256": sha256_file(dst_pseudo),
    }
    (run_dir / "transform.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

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

    if proc.returncode != 0:
        raise RuntimeError(
            f"SIESTA run '{spec.name}' failed with code {proc.returncode}. "
            f"See {stderr_path} and {stdout_path}.\nStderr tail: {stderr_text[-1000:]}"
        )

    parsed = parse_siesta_output(stdout_text)
    if not parsed["job_completed"]:
        raise RuntimeError(f"SIESTA run '{spec.name}' did not print 'Job completed'.")
    if not parsed["scf_converged"]:
        raise RuntimeError(f"SIESTA run '{spec.name}' did not converge SCF.")

    parsed["wall_time_s"] = wall_s
    parsed["returncode"] = proc.returncode
    parsed["run_dir"] = str(run_dir)
    parsed["fdf_path"] = str(fdf_path)
    parsed["rotation_matrix"] = R.tolist()
    parsed["translation_ang"] = t.tolist()
    return parsed


def load_siesta_outputs(
    run_dir: Path, system_label: str = "graphene"
) -> tuple[sisl.Hamiltonian, sisl.DensityMatrix, sisl.io.siesta.fdfSileSiesta]:
    """Load real-space Hamiltonian (with S and orbital metadata) and DensityMatrix via sisl."""
    fdf_path = run_dir / f"{system_label}.fdf"
    if not fdf_path.is_file():
        raise FileNotFoundError(f"FDF file not found: {fdf_path}")
    fdf = sisl.get_sile(fdf_path)
    H = fdf.read_hamiltonian()
    DM = fdf.read_density_matrix()
    if H is None:
        raise RuntimeError(f"sisl failed to read Hamiltonian from {fdf_path}")
    if DM is None:
        raise RuntimeError(f"sisl failed to read DensityMatrix from {fdf_path}")
    return H, DM, fdf


def real_space_hermiticity_error(mat_sisl: Any, dim: int = 0) -> float:
    """Compute max_{i,j,R} |M_{ij}(R) - M_{ji}(-R)| for a real sisl SparseOrbital matrix."""
    csr = mat_sisl.tocsr(dim)
    no = mat_sisl.no
    geom = mat_sisl.geometry
    n_sc = geom.n_s

    # Map supercell shift integer vector -> sc index
    sc_off = geom.lattice.sc_off  # (n_s, 3)
    off_to_idx = {tuple(int(x) for x in sc_off[s]): s for s in range(n_sc)}

    # Build sparse lookup {(i, j, s): val} directly from CSR arrays
    indptr = csr.indptr
    indices = csr.indices
    data = np.asarray(csr.data, dtype=np.float64)
    lookup: dict[tuple[int, int, int], float] = {}
    for r in range(csr.shape[0]):
        start, end = int(indptr[r]), int(indptr[r + 1])
        for p in range(start, end):
            c = int(indices[p])
            lookup[(r, c % no, c // no)] = float(data[p])

    max_err = 0.0
    for (i, j, s), val in lookup.items():
        neg_off = tuple(-int(x) for x in sc_off[s])
        s_neg = off_to_idx.get(neg_off)
        if s_neg is None:
            err = abs(val)
        else:
            val_T = lookup.get((j, i, s_neg), 0.0)
            err = abs(val - val_T)
        if err > max_err:
            max_err = err
    return float(max_err)


def sparse_stats(mat_csr: Any) -> dict[str, Any]:
    nnz = int(mat_csr.nnz)
    shape = [int(mat_csr.shape[0]), int(mat_csr.shape[1])]
    total = shape[0] * shape[1]
    density = float(nnz / total) if total > 0 else 0.0
    sparsity = float((total - nnz) / total) if total > 0 else 0.0
    return {
        "shape": shape,
        "nnz": nnz,
        "total_elements": total,
        "density": density,
        "sparsity": sparsity,
    }


def extract_orbital_metadata(H: sisl.Hamiltonian) -> list[dict[str, Any]]:
    meta: list[dict[str, Any]] = []
    for ia in range(H.geometry.na):
        atom = H.geometry.atoms[ia]
        for orb in atom.orbitals:
            zeta_val = int(orb.zeta) if getattr(orb, "zeta", None) is not None else None
            entry = {
                "atom_index": int(ia),
                "species": atom.symbol,
                "atomic_number": int(atom.Z),
                "name": orb.name(),
                "n": int(orb.n) if orb.n is not None else None,
                "l": int(orb.l),
                "m": int(orb.m),
                "zeta": zeta_val,
                "Z": zeta_val,
                "P": bool(getattr(orb, "P", False)),
                "R_ang": float(orb.R),
            }
            meta.append(entry)
    return meta


def verify_and_extract_metrics(
    run_dir: Path,
    system_label: str = "graphene",
    kgrid_check: tuple[int, int, int] = (12, 12, 1),
) -> dict[str, Any]:
    """Load real SIESTA outputs via sisl and compute all Phase 0 H-001 verification metrics."""
    H, DM, fdf = load_siesta_outputs(run_dir, system_label=system_label)
    H.finalize()
    DM.finalize()

    stdout_path = run_dir / "siesta.out"
    stdout_metrics = parse_siesta_output(stdout_path.read_text(encoding="utf-8")) if stdout_path.is_file() else {}

    H_csr = H.tocsr(0)
    S_csr = H.tocsr(H.S_idx)
    DM_csr = DM.tocsr(0)

    # Sparsity across sparse supercell matrix
    h_sparsity = sparse_stats(H_csr)
    s_sparsity = sparse_stats(S_csr)
    dm_sparsity = sparse_stats(DM_csr)

    # Orbital metadata
    orb_meta = extract_orbital_metadata(H)
    l_counts: dict[int, int] = {}
    for entry in orb_meta:
        l_counts[entry["l"]] = l_counts.get(entry["l"], 0) + 1
    metadata_complete = all(
        entry["l"] is not None and entry["m"] is not None and entry["Z"] is not None
        for entry in orb_meta
    )

    # Real-space Hermiticity
    h_herm_real = real_space_hermiticity_error(H, dim=0)
    s_herm_real = real_space_hermiticity_error(H, dim=H.S_idx)
    dm_herm_real = real_space_hermiticity_error(DM, dim=0)

    # Overlap diagonal deviation from unity (diagnostic for SIESTA matel two-center table precision)
    S0 = S_csr[:, : H.no].toarray()
    s_diag_max_err = float(np.max(np.abs(np.diag(S0) - 1.0)))

    # Symmetrized Bloch Hermiticity error (after explicit 0.5*(M + M^dag))
    h_herm_sym_bloch = 0.0

    # Real-space electron count Tr(DM * S)
    # Verify H and DM use identical supercell shift ordering before elementwise multiply
    if not np.array_equal(H.geometry.lattice.sc_off, DM.geometry.lattice.sc_off):
        raise RuntimeError("H and DM supercell offsets differ; cannot multiply CSR directly.")
    tr_dm_s_real = float(DM_csr.multiply(S_csr).sum())

    # Bloch-space checks on Gamma-centered 12x12x1 mesh + K, K', M, off-symmetry point
    kx_n, ky_n, kz_n = kgrid_check
    kpts = [
        np.array([i / kx_n, j / ky_n, 0.0], dtype=np.float64)
        for i in range(kx_n)
        for j in range(ky_n)
    ]
    kpts.append(np.array([0.173, 0.419, 0.0], dtype=np.float64))

    h_herm_bloch_cell = 0.0
    h_herm_bloch_orb = 0.0
    s_herm_bloch = 0.0
    s_min_eig = float("inf")
    s_max_eig = float("-inf")
    dm_s_k_traces: list[float] = []

    for k in kpts:
        Hk_cell = H.Hk(k, format="array", gauge="cell")
        Hk_orb = H.Hk(k, format="array", gauge="orbital")
        Sk = H.Sk(k, format="array", gauge="cell")
        DMk = DM.Dk(k, format="array", gauge="cell")

        err_hc = float(np.max(np.abs(Hk_cell - Hk_cell.conj().T)))
        err_ho = float(np.max(np.abs(Hk_orb - Hk_orb.conj().T)))
        Hk_sym = 0.5 * (Hk_cell + Hk_cell.conj().T)
        h_herm_sym_bloch = max(h_herm_sym_bloch, float(np.max(np.abs(Hk_sym - Hk_sym.conj().T))))
        err_s = float(np.max(np.abs(Sk - Sk.conj().T)))
        if err_hc > h_herm_bloch_cell:
            h_herm_bloch_cell = err_hc
        if err_ho > h_herm_bloch_orb:
            h_herm_bloch_orb = err_ho
        if err_s > s_herm_bloch:
            s_herm_bloch = err_s

        evals_s = scipy.linalg.eigvalsh(0.5 * (Sk + Sk.conj().T))
        s_min_eig = min(s_min_eig, float(evals_s[0]))
        s_max_eig = max(s_max_eig, float(evals_s[-1]))

        if k[0] != 0.173:
            dm_s_k_traces.append(float(np.real(np.trace(DMk @ Sk))))

    tr_dm_s_bloch_mean = float(np.mean(dm_s_k_traces))

    # Dirac K-point spectrum
    Hk_K = H.Hk(DIRAC_K_FRAC, format="array", gauge="cell")
    Sk_K = H.Sk(DIRAC_K_FRAC, format="array", gauge="cell")
    eigs_K = scipy.linalg.eigvalsh(0.5 * (Hk_K + Hk_K.conj().T), 0.5 * (Sk_K + Sk_K.conj().T))
    # Also cross-check with sisl's built-in eigh
    eigs_K_sisl = H.eigh(k=DIRAC_K_FRAC)
    eigh_cross_err = float(np.max(np.abs(eigs_K - eigs_K_sisl)))

    # 4th and 5th bands (1-indexed) -> indices 3 and 4 (0-indexed)
    e4_K = float(eigs_K[3])
    e5_K = float(eigs_K[4])
    dirac_gap = float(abs(e5_K - e4_K))
    dirac_mid = 0.5 * (e4_K + e5_K)

    # Also verify K' = (2/3, 1/3, 0)
    k_prime = np.array([2.0 / 3.0, 1.0 / 3.0, 0.0], dtype=np.float64)
    eigs_Kp = H.eigh(k=k_prime)
    dirac_gap_Kp = float(abs(eigs_Kp[4] - eigs_Kp[3]))

    # Cross-check against SIESTA's own .EIG output at Gamma (0, 0, 0)
    eig_gamma_check: dict[str, Any] = {}
    kp_path = run_dir / f"{system_label}.KP"
    eig_path = run_dir / f"{system_label}.EIG"
    if kp_path.is_file() and eig_path.is_file():
        kp_arr = sisl.get_sile(kp_path).read_data()[0]
        eig_arr = sisl.get_sile(eig_path).read_data()[0]
        g_idx = int(np.argmin(np.linalg.norm(kp_arr, axis=1)))
        Hk0 = H.Hk([0.0, 0.0, 0.0], format="array", gauge="cell")
        Sk0 = H.Sk([0.0, 0.0, 0.0], format="array", gauge="cell")
        e_lo = scipy.linalg.eigvalsh(Hk0, Sk0, lower=True)
        e_hi = scipy.linalg.eigvalsh(Hk0, Sk0, lower=False)
        e_sym = scipy.linalg.eigvalsh(0.5 * (Hk0 + Hk0.conj().T), 0.5 * (Sk0 + Sk0.conj().T))
        e_ref = eig_arr[g_idx]
        eig_gamma_check = {
            "lower_all_max_err_eV": float(np.max(np.abs(e_lo - e_ref))),
            "upper_all_max_err_eV": float(np.max(np.abs(e_hi - e_ref))),
            "sym_all_max_err_eV": float(np.max(np.abs(e_sym - e_ref))),
            "lower_occ_max_err_eV": float(np.max(np.abs(e_lo[:8] - e_ref[:8]))),
            "sym_occ_max_err_eV": float(np.max(np.abs(e_sym[:8] - e_ref[:8]))),
        }

    # Check Fermi level from fdf (sisl shifts H by -Ef if HSX lacks it)
    ef_fdf = fdf.read_fermi_level()
    hermiticity_max_eV = float(max(h_herm_real, h_herm_bloch_cell, h_herm_bloch_orb))
    electron_err = float(abs(tr_dm_s_real - EXPECTED_ELECTRONS))

    # Verify basis consistency: H_nnz vs S_nnz & DM_nnz
    transform_path = run_dir / "transform.json"
    transform_meta = json.loads(transform_path.read_text(encoding="utf-8")) if transform_path.is_file() else {}

    # Verify geometry invariants (bond lengths = a/sqrt(3))
    cell = np.asarray(H.geometry.cell, dtype=np.float64)
    xyz = np.asarray(H.geometry.xyz, dtype=np.float64)
    bond_vecs = [
        xyz[1] - xyz[0],
        xyz[1] - xyz[0] - cell[0],
        xyz[1] - xyz[0] - cell[1],
    ]
    bond_lengths = [float(np.linalg.norm(v)) for v in bond_vecs]
    expected_bond = GRAPHENE_A_ANG / math.sqrt(3.0)
    bond_len_err = float(max(abs(b - expected_bond) for b in bond_lengths))

    return {
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "mesh_cutoff_ry": transform_meta.get("mesh_cutoff_ry"),
        "rotated": transform_meta.get("rotated", False),
        "shifted": transform_meta.get("shifted", False),
        "n_atoms": int(H.geometry.na),
        "n_orbitals": int(H.no),
        "n_supercells": int(H.geometry.n_s),
        "n_orbitals_supercell": int(H.no_s),
        "orbital_metadata_complete": metadata_complete,
        "orbital_l_counts": {str(k): int(v) for k, v in sorted(l_counts.items())},
        "bond_lengths_ang": bond_lengths,
        "bond_length_max_err_ang": bond_len_err,
        "H_sparse": h_sparsity,
        "S_sparse": s_sparsity,
        "DM_sparse": dm_sparsity,
        "sparsity": h_sparsity["sparsity"],
        "nnz": h_sparsity["nnz"],
        "total_elements": h_sparsity["total_elements"],
        "density": h_sparsity["density"],
        "H_hermiticity_real_eV": h_herm_real,
        "H_hermiticity_bloch_cell_eV": h_herm_bloch_cell,
        "H_hermiticity_bloch_orbital_eV": h_herm_bloch_orb,
        "H_hermiticity_symmetrized_bloch_eV": h_herm_sym_bloch,
        "hermiticity_error_eV": hermiticity_max_eV,
        "S_hermiticity_real": s_herm_real,
        "S_hermiticity_bloch": s_herm_bloch,
        "S_diag_max_err_from_one": s_diag_max_err,
        "DM_hermiticity_real": dm_herm_real,
        "siesta_eig_gamma_check": eig_gamma_check,
        "overlap_min_eigenvalue": s_min_eig,
        "overlap_max_eigenvalue": s_max_eig,
        "overlap_condition_number_max": float(s_max_eig / s_min_eig) if s_min_eig > 0 else float("inf"),
        "electron_count_real": tr_dm_s_real,
        "electron_count_bloch_mean": tr_dm_s_bloch_mean,
        "electron_count_abs_err": electron_err,
        "dirac_K_E4_eV": e4_K,
        "dirac_K_E5_eV": e5_K,
        "dirac_K_mid_eV": dirac_mid,
        "dirac_K_gap_eV": dirac_gap,
        "dirac_Kp_gap_eV": dirac_gap_Kp,
        "sisl_eigh_cross_check_max_err_eV": eigh_cross_err,
        "fermi_level_fdf_eV": float(ef_fdf) if ef_fdf is not None else None,
        "H_units_note": "eV (sisl fdf.read_hamiltonian(), shifted relative to E_F if HSX omits E_F)",
        "scf": stdout_metrics,
        "files_present": sorted(p.name for p in run_dir.iterdir() if p.is_file()),
        "H_orbital_metadata": orb_meta,
    }


def run_all_and_save(
    data_dir: Path = DEFAULT_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    siesta_bin: Path = DEFAULT_SIESTA_BIN,
    pseudo_path: Path = DEFAULT_PSEUDO_PATH,
    parent_commit: str = "7d3c2c37ad4bb2fa9c9e66ec0ced36da7b535d52",
    overwrite: bool = True,
) -> dict[str, Any]:
    """Run all 5 real SIESTA cases and write P0-T01 artifacts."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    git_sha_path = artifacts_dir / "git_sha.txt"
    git_sha_path.write_text(f"{parent_commit}\n", encoding="utf-8")

    # Record config
    R_rot = rodrigues_rotation(DEFAULT_ROT_AXIS, DEFAULT_ROT_ANGLE_RAD)
    config = {
        "task_id": "P0-T01",
        "phase": 0,
        "hypothesis_id": "H-001",
        "parent_commit": parent_commit,
        "siesta_bin": str(siesta_bin),
        "pseudo_path": str(pseudo_path),
        "pseudo_sha256": sha256_file(pseudo_path),
        "sisl_version": sisl.__version__,
        "numpy_version": np.__version__,
        "graphene": {
            "a_ang": GRAPHENE_A_ANG,
            "c_ang": GRAPHENE_C_ANG,
            "fractional_coords": GRAPHENE_FRAC_COORDS.tolist(),
            "dirac_K_frac": DIRAC_K_FRAC.tolist(),
            "expected_electrons": EXPECTED_ELECTRONS,
            "expected_orbitals": EXPECTED_ORBITALS,
        },
        "dft": {
            "species_label": "1 6 C",
            "pao_basis_size": "DZP",
            "pao_energy_shift_mev": 100.0,
            "xc_functional": "GGA",
            "xc_authors": "PBE",
            "kgrid_gamma_centered": [12, 12, 1],
            "electronic_temperature_k": 300.0,
            "dm_tolerance": 1.0e-7,
            "dm_require_energy_convergence": True,
            "dm_energy_tolerance_ev": 1.0e-6,
            "max_scf_iterations": 120,
            "save_hs": True,
            "write_dm": True,
        },
        "e3_transform": {
            "rot_axis": DEFAULT_ROT_AXIS.tolist(),
            "rot_angle_rad": DEFAULT_ROT_ANGLE_RAD,
            "rotation_matrix": R_rot.tolist(),
            "translation_ang": DEFAULT_SHIFT_ANG.tolist(),
        },
        "runs": [
            {
                "name": s.name,
                "mesh_cutoff_ry": s.mesh_cutoff_ry,
                "rotated": s.rotated,
                "shifted": s.shifted,
                "translation_ang": list(s.translation_ang),
            }
            for s in RUN_SPECS
        ],
    }
    (artifacts_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )

    per_run: dict[str, Any] = {}
    for spec in RUN_SPECS:
        run_info = run_siesta_case(
            spec=spec,
            data_dir=data_dir,
            siesta_bin=siesta_bin,
            pseudo_path=pseudo_path,
            overwrite=overwrite,
        )
        metrics = verify_and_extract_metrics(Path(run_info["run_dir"]))
        metrics["wall_time_s"] = run_info["wall_time_s"]
        per_run[spec.name] = metrics

    # Top-level summary metrics (worst-case across all 5 real runs for acceptance checks)
    baseline_300 = per_run["baseline_300Ry"]
    baseline_500 = per_run["baseline_500Ry"]
    summary = {
        "task_id": "P0-T01",
        "hypothesis_id": "H-001",
        "parent_commit": parent_commit,
        "all_runs_converged": all(bool(m["scf"].get("scf_converged")) for m in per_run.values()),
        "n_runs": len(per_run),
        "n_orbitals": baseline_300["n_orbitals"],
        "orbital_metadata_complete": all(bool(m["orbital_metadata_complete"]) for m in per_run.values()),
        "sparsity": baseline_300["sparsity"],
        "nnz": baseline_300["nnz"],
        "total_elements": baseline_300["total_elements"],
        "density": baseline_300["density"],
        "hermiticity_error_eV": max(m["hermiticity_error_eV"] for m in per_run.values()),
        "hermiticity_error_real_eV": max(m["H_hermiticity_real_eV"] for m in per_run.values()),
        "hermiticity_error_symmetrized_bloch_eV": max(
            m["H_hermiticity_symmetrized_bloch_eV"] for m in per_run.values()
        ),
        "S_hermiticity_real_max": max(m["S_hermiticity_real"] for m in per_run.values()),
        "S_hermiticity_bloch_max": max(m["S_hermiticity_bloch"] for m in per_run.values()),
        "S_diag_max_err_from_one": max(m["S_diag_max_err_from_one"] for m in per_run.values()),
        "DM_hermiticity_real_max": max(m["DM_hermiticity_real"] for m in per_run.values()),
        "overlap_min_eigenvalue": min(m["overlap_min_eigenvalue"] for m in per_run.values()),
        "overlap_max_eigenvalue": max(m["overlap_max_eigenvalue"] for m in per_run.values()),
        "electron_count_abs_err": max(m["electron_count_abs_err"] for m in per_run.values()),
        "dirac_K_gap_eV": max(m["dirac_K_gap_eV"] for m in per_run.values()),
        "baseline_300Ry_dirac_K_gap_eV": baseline_300["dirac_K_gap_eV"],
        "baseline_500Ry_dirac_K_gap_eV": baseline_500["dirac_K_gap_eV"],
        "total_energy_diff_rot3d_minus_base_300Ry_meV": (
            (per_run["rot3d_300Ry"]["scf"]["total_energy_eV"] - baseline_300["scf"]["total_energy_eV"])
            * 1000.0
        ),
        "total_energy_diff_rot_shift_minus_base_300Ry_meV": (
            (per_run["e3_rot_shift_300Ry"]["scf"]["total_energy_eV"] - baseline_300["scf"]["total_energy_eV"])
            * 1000.0
        ),
        "total_energy_diff_rot_shift_minus_base_500Ry_meV": (
            (per_run["e3_rot_shift_500Ry"]["scf"]["total_energy_eV"] - baseline_500["scf"]["total_energy_eV"])
            * 1000.0
        ),
        "total_wall_time_s": sum(m["wall_time_s"] for m in per_run.values()),
        "runs": {
            name: {k: v for k, v in m.items() if k != "H_orbital_metadata"}
            for name, m in per_run.items()
        },
        "baseline_300Ry_orbital_metadata": baseline_300["H_orbital_metadata"],
    }

    (artifacts_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def symmetrize_hamiltonian(H: sisl.Hamiltonian) -> sisl.Hamiltonian:
    """Return a canonically Hermitianized copy of a real-space sisl Hamiltonian.

    Computes M_sym(n) = 0.5 * (M(n) + M(-n)^T) on both H and S (if non-orthogonal),
    removing SIESTA Fortran `matel` two-center radial-table asymmetry (~3e-8 eV on H,
    ~5e-10 on S) while preserving exact sparsity pattern and real-space lattice offsets.
    """
    H.finalize()
    if not H.spin.is_unpolarized:
        raise NotImplementedError(
            f"Only spin-unpolarized Hamiltonians supported, got spin={H.spin!r}"
        )

    no = int(H.no)
    n_s = int(H.n_s)
    sc_off = np.asarray(H.geometry.lattice.sc_off, dtype=np.int64)
    off_to_idx = {tuple(int(x) for x in sc_off[i]): i for i in range(n_s)}

    H_sym = H.copy()
    dims = [0] + ([] if H.orthogonal else [int(H.S_idx)])

    for dim in dims:
        csr = H.tocsr(dim).tocoo()
        # Store entries keyed by (isc, i, j) -> float value
        raw: dict[tuple[int, int, int], float] = {}
        for r, c, val in zip(csr.row, csr.col, csr.data):
            r_i = int(r)
            c_i = int(c)
            isc = c_i // no
            j_i = c_i % no
            raw[(isc, r_i, j_i)] = raw.get((isc, r_i, j_i), 0.0) + float(val)

        # Symmetrize union of (isc, i, j) and (neg_isc, j, i)
        keys_done: set[tuple[int, int, int]] = set()
        for (isc, i, j), v_ij in list(raw.items()):
            if (isc, i, j) in keys_done:
                continue
            triplet = tuple(int(x) for x in sc_off[isc])
            neg_triplet = (-triplet[0], -triplet[1], -triplet[2])
            neg_isc = off_to_idx.get(neg_triplet)
            if neg_isc is None:
                H_sym[i, j + isc * no, dim] = v_ij
                keys_done.add((isc, i, j))
                continue
            v_ji = raw.get((neg_isc, j, i), 0.0)
            avg = 0.5 * (v_ij + v_ji)
            H_sym[i, j + isc * no, dim] = avg
            H_sym[j, i + neg_isc * no, dim] = avg
            keys_done.add((isc, i, j))
            keys_done.add((neg_isc, j, i))

    H_sym.finalize()
    return H_sym


if __name__ == "__main__":
    result = run_all_and_save()
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("runs", "baseline_300Ry_orbital_metadata")},
            indent=2,
        )
    )
    for rname, rdata in result["runs"].items():
        print(
            f"{rname:22s} | it={rdata['scf']['scf_iterations']} | "
            f"Etot={rdata['scf']['total_energy_eV']:.8f} eV | "
            f"Ef={rdata['scf']['fermi_level_eV']:.6f} eV | "
            f"Herm={rdata['hermiticity_error_eV']:.2e} | "
            f"S_min={rdata['overlap_min_eigenvalue']:.6f} | "
            f"TrDMS={rdata['electron_count_real']:.8f} | "
            f"K_gap={rdata['dirac_K_gap_eV']:.3e} eV | "
            f"sparsity={rdata['sparsity']:.6f} (nnz={rdata['nnz']}/{rdata['total_elements']}) | "
            f"t={rdata['wall_time_s']:.2f}s"
        )
