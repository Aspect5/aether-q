"""Does the GRPO policy beat a one-line rule? Same solver, pool and test seeds as P3-T01.

Primary rule (fixed before running): coupled-greedy = the repo's own greedy score,
restricted to the coupled blocks t2_aa_b / t2_bb_a that GRPO always selects.
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

COUPLED = ("t2_aa_b", "t2_bb_a")
score = lambda c: (c.sum_neg_before, -c.min_eig_before)

def coupled(pool): return [c for c in pool if c.source_block in COUPLED] or pool

RULES = {
    "greedy_original": lambda pool, s, r: max(pool, key=score),
    "coupled_greedy": lambda pool, s, r: max(coupled(pool), key=score),
    "coupled_random": lambda pool, s, r: (lambda q: q[int(r.integers(len(q)))])(coupled(pool)),
}

def run(task):
    from aether_q import grpo_cuts as g
    rule, seed = task
    inst = g.generate_hubbard_instance(seed, split="test")
    t = g._run_cut_trajectory(inst=inst, method=rule, max_k=8, t12_blocks=g.build_t12_blocks(4),
        trace_bounds=g.compute_t12_trace_bounds(4, 2, 2), selector=RULES[rule],
        rng_seed=777 + seed, cut_width=6, time_limit=30.0)
    st = t["steps"]
    return rule, seed, {k: [st[k]["gap_recovery_frac"], st[k]["dual_stationarity_err"], st[k]["source_block"]] for k in range(1, 9)}

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    seeds = range(200, 208)
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(run, [(r, s) for r in RULES for s in seeds]))
    grpo = {t["seed"]: t["steps"] for t in json.load(open(root / "artifacts/runs/P3-T01/metrics.json"))["trajectories"]["GRPO-T12-Policy"]}
    out = {"per_run": [[r, s, d] for r, s, d in res], "summary": {}}
    for k in (1, 2, 4, 8):
        g = np.array([grpo[s][str(k)]["gap_recovery_frac"] for s in seeds])
        row = {"grpo_committed": float(g.mean())}
        for r in RULES:
            v = np.array([d[k][0] for rr, s, d in res if rr == r])
            row[r] = float(v.mean()); row[r + "_minus_grpo_per_seed"] = (v - g).round(4).tolist()
        out["summary"][k] = row
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in row.items()}, flush=True)
    json.dump(out, open(Path(__file__).with_name("ablate_cut_rules.json"), "w"), indent=1)
