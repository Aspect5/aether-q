"""GRPO policy vs Greedy-Coupled-T2 on Hamiltonians neither was chosen on.

Seeds 300-315 are outside the train and test sets. The policy weights are the committed ones
(artifacts/runs/P3-T01/config.yaml); nothing is retrained.
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SEEDS = range(300, 316)
KS = (1, 2, 4, 8)
METHODS = ("Greedy-Coupled-T2", "GRPO-T12-Policy", "Greedy-Spectral-T12")
ROOT = Path(__file__).resolve().parents[2]


def run(task):
    import yaml
    from aether_q import grpo_cuts as g
    method, seed = task
    if method == "GRPO-T12-Policy":
        raw = yaml.safe_load((ROOT / "artifacts/runs/P3-T01/config.yaml").read_text())["params"]
        params = {k: np.asarray(v) for k, v in raw.items()}
        select = lambda pool, _s, _r: pool[g.select_grpo_action(params, pool, temperature=1.0, greedy=True)[0]]
    else:
        select = lambda pool, _s, r: g._select_baseline_cut(method, pool, r)
    t = g._run_cut_trajectory(
        inst=g.generate_hubbard_instance(seed, split="test"), method=method, max_k=max(KS),
        t12_blocks=g.build_t12_blocks(4), trace_bounds=g.compute_t12_trace_bounds(4, 2, 2),
        selector=select, cut_width=g.DEFAULT_CUT_WIDTH, time_limit=g.DEFAULT_TIME_LIMIT)
    st = t["steps"]
    return method, seed, {k: {"gap_recovery": st[k]["gap_recovery_frac"], "block": st[k]["source_block"],
                              "stationarity": st[k]["dual_stationarity_err"]} for k in range(1, max(KS) + 1)}


if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(run, [(m, s) for m in METHODS for s in SEEDS]))
    got = {(m, s): d for m, s, d in res}
    summary = {}
    for k in KS:
        v = {m: np.array([got[m, s][k]["gap_recovery"] for s in SEEDS]) for m in METHODS}
        diff = v["GRPO-T12-Policy"] - v["Greedy-Coupled-T2"]
        summary[k] = {**{m: float(x.mean()) for m, x in v.items()},
                      "grpo_minus_coupled_mean": float(diff.mean()),
                      "grpo_minus_coupled_se": float(diff.std(ddof=1) / len(diff) ** 0.5),
                      "grpo_wins": int((diff > 1e-4).sum()), "coupled_wins": int((diff < -1e-4).sum())}
        print(k, {a: round(b, 4) for a, b in summary[k].items()}, flush=True)
    blocks = sorted({d[k]["block"] for (m, _), d in got.items() if m == "GRPO-T12-Policy" for k in d})
    print("blocks GRPO picks:", blocks, "| seconds:", round(time.time() - t0))
    out = {"seeds": list(SEEDS), "summary": summary, "grpo_blocks": blocks, "runs": [[m, s, d] for m, s, d in res]}
    Path(__file__).with_name("fresh_seed_baseline.json").write_text(json.dumps(out, indent=1))
