"""Dense DQG+T1+T2 on all eight P3-T01 test seeds with a 5 min limit instead of 15 s."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

def run(seed):
    from aether_q import grpo_cuts as g
    i = g.generate_hubbard_instance(seed, split="test")
    r = g.solve_dense_dqgt2_timed(i, g.build_t12_blocks(4), g.compute_t12_trace_bounds(4, 2, 2), time_limit=300.0)
    r = {k: v for k, v in r.items() if isinstance(v, (int, float, str, bool, type(None)))}
    r["gap_to_fci_ha"] = r["E_fci"] - r["E_certified"]
    return r

if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex: res = list(ex.map(run, range(200, 208)))
    json.dump(res, open(Path(__file__).with_name("dense_t2_longer.json"), "w"), indent=1)
    for r in res: print(r["seed"], r["status"], "%.0fs" % r["solve_time_s"], "gap %.2e" % r["gap_to_fci_ha"], "stat %.1e" % r["dual_stationarity_err"])
