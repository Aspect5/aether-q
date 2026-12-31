"""Run VerifySdpCert.lean on the committed certificates and on forged ones.

Needs a Lean 4.37.1 binary: on PATH, or named by AETHER_LEAN_BIN. Skipped otherwise.
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from lean_forgeries import FORGERIES, RUNS, write_all

LEAN = os.environ.get("AETHER_LEAN_BIN") or shutil.which("lean")
VERIFIER = Path(__file__).resolve().parents[1] / "lean_verifier/VerifySdpCert.lean"
CERTS = [
    "P2-T03/hubbard4_s0_lean_cert.json", "P4-T01b/nv_3A2_lean_cert.json",
    "P4-T01b/nv_1E_lean_cert.json", "P3-T01/wedge2_grpo_cut_lean_cert.json",
]


def run_lean(path):
    return subprocess.run([LEAN, "--run", str(VERIFIER), str(path)], capture_output=True, text=True, timeout=120)


def test_forgeries_are_generated(tmp_path):
    assert len(write_all(tmp_path)) == len(FORGERIES)


@pytest.mark.skipif(LEAN is None, reason="Lean not installed")
@pytest.mark.parametrize("cert", CERTS)
def test_real_certificates_pass(cert):
    r = run_lean(RUNS / cert)
    assert r.returncode == 0 and "STATUS: VERIFIED (PASS)" in r.stdout, r.stderr


@pytest.mark.skipif(LEAN is None, reason="Lean not installed")
def test_forgeries_are_rejected_by_the_physics_check(tmp_path):
    for path in write_all(tmp_path):
        r = run_lean(path)
        assert r.returncode == 1 and "physics:" in r.stderr, f"{path.name}: {r.stdout}{r.stderr}"
