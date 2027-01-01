"""The proved checker in lean_sos: real certificates, forged ones, and the meaning of the problem files.

Set CARSOS_BIN to the built checker (`cd lean_sos && lake build carsos`); those tests skip without it.
"""
import gzip
import os
import re
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

CERTS = Path(__file__).resolve().parents[1] / "lean_sos" / "certificates"
BIN = os.environ.get("CARSOS_BIN")
needs_lean = pytest.mark.skipif(not BIN, reason="CARSOS_BIN is not set")
CASES = {"2x2_N4_U8": -4.329947088067, "4x4_N14_U8": -15.627076127446, "6x6_N32_U8": -35.098244659765}


def read(case, name):
    return gzip.decompress((CERTS / case / f"{name}.txt.gz").read_bytes()).decode().splitlines()


def run(tmp_path, problem, certificate):
    for name, lines in (("p", problem), ("c", certificate)):
        (tmp_path / name).write_text("\n".join(lines) + "\n")
    return subprocess.run([BIN, tmp_path / "p", tmp_path / "c"], capture_output=True, text=True, timeout=600)


def bound(result):
    assert result.returncode == 0, result.stderr
    return Fraction(re.search(r"lower_bound_exact (\S+)", result.stdout)[1])


def terms(problem):
    n, particles, den, _ = map(int, problem[0].split())
    return n, particles, [(int(x[0]) / den, [int(o) for o in x[1:]]) for x in map(str.split, problem[1:])]


def ground_energy(problem):
    """exact diagonalisation over all states with N particles"""
    n, particles, ham = terms(problem)
    states = [s for s in range(1 << n) if bin(s).count("1") == particles]
    at = {s: i for i, s in enumerate(states)}
    h = np.zeros((len(states), len(states)))
    for value, word in ham:
        for start in states:
            s, sign = start, 1
            for o in reversed(word):
                bit = 1 << (o // 2)
                if bool(o & 1) == bool(s & bit):
                    break
                sign *= -1 if bin(s & (bit - 1)).count("1") % 2 else 1
                s ^= bit
            else:
                h[at[s], at[start]] += value * sign
    return np.linalg.eigvalsh(h)[0]


@pytest.mark.parametrize("case", CASES)
def test_problem_file_is_the_periodic_hubbard_model(case):
    """Fourier transform back to sites: hopping -1 to neighbours and U on each site, nothing else."""
    size = int(case[0])
    m, u = size * size, 8
    n, _, ham = terms(read(case, "problem"))
    assert n == 2 * m
    k = np.array([(a, b) for a in range(size) for b in range(size)])
    wave = np.exp(2j * np.pi * (k @ k.T) / size) / m**0.5
    want = np.zeros((m, m))
    for a, (x, y) in enumerate(k):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            want[a, (x + dx) % size * size + (y + dy) % size] -= 1  # size 2 has two bonds per pair
    eps, seen = np.zeros((2, m)), set()
    for value, w in ham:
        if len(w) == 2:
            assert w[0] == w[1] + 1
            eps[w[1] // 2 % 2, w[1] // 4] += value
        else:
            (p, q, s, r), spins = [o // 4 for o in w], [o // 2 % 2 for o in w]
            assert [o % 2 for o in w] == [1, 1, 0, 0] and spins == [0, 1, 1, 0]
            assert ((k[p] + k[q] - k[r] - k[s]) % size == 0).all() and abs(value - u / m) < 1e-15
            seen.add((p, q, r))
    assert len(seen) == m**3  # every momentum-conserving term once: the transform of U n_up n_dn
    for spin in (0, 1):
        assert np.abs(wave @ np.diag(eps[spin]) @ wave.conj().T - want).max() < 1e-12


@needs_lean
@pytest.mark.parametrize("case", CASES)
def test_real_certificates(case, tmp_path):
    value = bound(run(tmp_path, read(case, "problem"), read(case, "certificate")))
    assert abs(float(value) - CASES[case]) < 1e-9


def forgeries(c):
    head = c[0].split()
    first = 2 + int(c[1].split()[1])
    edit = lambda i, line: c[:i] + [line] + c[i + 1:]
    yield "raise the claimed bound by 1", edit(0, f"{head[0]} {int(head[1]) + 4 * (int(head[0]) + 1)} {head[2]} {head[3]}")
    yield "drop a square", [f"{head[0]} {head[1]} {int(head[2]) - 1} {head[3]}"] + c[first:]
    yield "double a weight", edit(1, f"{2 * int(c[1].split()[0])} {c[1].split()[1]}")
    yield "flip a sign", edit(2, c[2][1:] if c[2][0] == "-" else "-" + c[2])
    yield "remove the multiplier", [f"{head[0]} {head[1]} {head[2]} 0"] + c[1:len(c) - int(head[3])]
    yield "shrink the denominator", edit(0, f"{int(head[0]) // 2} {head[1]} {head[2]} {head[3]}")


@needs_lean
def test_forgeries_never_beat_the_exact_energy(tmp_path):
    problem, c = read("2x2_N4_U8", "problem"), read("2x2_N4_U8", "certificate")
    exact, honest = ground_energy(problem), bound(run(tmp_path, problem, c))
    assert honest < exact
    for name, forged in forgeries(c):
        value = bound(run(tmp_path, problem, forged))
        assert value <= honest, name  # raising the claim is cancelled exactly, so equality is possible


@needs_lean
def test_certificate_for_another_hamiltonian(tmp_path):
    problem, c = read("2x2_N4_U8", "problem"), read("2x2_N4_U8", "certificate")
    other = [problem[0]] + [x if len(x.split()) == 3 else "-" + x for x in problem[1:]]  # U = -8
    assert bound(run(tmp_path, other, c)) < ground_energy(other)


@needs_lean
@pytest.mark.parametrize("line", ["-1 1", "1 999999"])
def test_malformed_squares_are_refused(line, tmp_path):
    c = read("2x2_N4_U8", "certificate")
    assert run(tmp_path, read("2x2_N4_U8", "problem"), c[:1] + [line] + c[2:]).returncode != 0
