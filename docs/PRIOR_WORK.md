# Prior work on checked ground-state energy bounds

Searched 2026-12-31: arXiv API (five queries), three web searches, one GitHub search. This is a first pass,
not a systematic review. "Read" says how much of each source was actually opened.

| Source | What it has | What it lacks | Read |
|---|---|---|---|
| [arXiv:2612.41007](https://arxiv.org/abs/2612.41007) (2026-12-24) | FeMoco, 76 orbitals, 113 electrons. States that Lean 4 certifies a sum-of-squares lower bound (-213.348005 Ha) and an upper bound (-208.695044 Ha) as exact rationals, using only Lean's three standard axioms | Bracket is 4.65 Ha wide. Spin-free one-body squares only, no D/Q/G/T1/T2. Replay takes 6.5-12.7 h and 82-105 GiB. The bounds serve a phase-estimation circuit proof | HTML text, in excerpts |
| [wjw12/openrsi-hubbard-2rdm-sdp-bounds](https://github.com/wjw12/openrsi-hubbard-2rdm-sdp-bounds) | Exact definition and rational checker for PQG and PQG+T1+T2' certificates, derived from the anticommutation rules. PQG certificates for 4x4 and 6x6 Hubbard | Checker is Python, with no proof assistant | First part of README |
| [physics-commons issue 6844](https://github.com/OpenRSI-Foundation/physics-commons/issues/6844) (2026-12-24) | 6x6 Hubbard, 32 electrons, U=8: PQG+T1+T2' optimum certified to under 6e-6 per site, with a second independent rational checker | Best ground-state bracket is still 0.155 per site wide (0.167 at t'=-1/5). Not peer reviewed; not re-run here | Issue text |
| [arXiv:2602.05069](https://arxiv.org/abs/2602.05069) | Weighted sum-of-squares as the dual of v2RDM; Hubbard and iron-sulfur examples | Formal checking is not mentioned | Abstract |
| [arXiv:2610.30278](https://arxiv.org/abs/2610.30278) | Automated v2RDM programs; FeMoco with two-particle conditions in about 25 h on one H100; four-particle conditions on H10 | Formal checking is not mentioned | Abstract |
| [arXiv:2611.14319](https://arxiv.org/abs/2611.14319) | Spin-free sum-of-squares bounds up to 10,080 orbitals | Formal checking is not mentioned | Abstract |
| [arXiv:2610.20737](https://arxiv.org/abs/2610.20737) | Explicit weighted sum-of-squares hierarchy with higher-body terms cancelled, open source | Formal checking is not mentioned | Abstract |
| [arXiv:2607.26413](https://arxiv.org/abs/2607.26413) | Pattern to copy: a certificate checker proved sound in Lean 4 (different problem) | Not about energies | Abstract |

## What this rules out
- "First Lean-certified energy bound beyond exact diagonalization." 2612.41007 reports one.
- "First exact certificates with T2 conditions beyond exact diagonalization." The 6x6 Hubbard work has them.

## What may still be open
No source found here combines both: a checker **proved sound in Lean** for **D/Q/G/T1/T2-level** certificates
on a system beyond exact diagonalization. A tight certified bracket on such a system also looks open. Both
statements are "not found in this search", not "nobody has done it".

## Status here
`lean_sos/` has a checker proved sound in Lean and a P/Q/G certificate for 6x6 Hubbard made with our own solver.
T1/T2 certificates and a tight upper bound are still to do.

The wjw12 repository has a custom licence that restricts reuse and excludes Anthropic and those acting for it.
None of its code or certificates are used here. Issue 6844's own files are offered under Apache-2.0 and CC BY 4.0.
