"""Run one or more schedulers on the same workload and print a comparison.

Examples
    python run_sim.py                                  # all schedulers, default load
    python run_sim.py --rate 1.4 --seed 3
    python run_sim.py --schedulers fcfs fair_mlfq --arrival gamma --burst-cv 3
    python run_sim.py --config my_config.json --per-user
    python run_sim.py --trace my_trace.csv             # replay arrival_s,user,prompt_len,output_len
"""
from __future__ import annotations

import argparse
import json
import time

from llmsim import SimConfig, Simulator, per_user_table, summarize, with_changes
from llmsim.scheduler import SCHEDULERS

COLUMNS = [
    ("light_short_ttft_p50", "light short TTFT p50 (s)"),
    ("light_short_ttft_p99", "light short TTFT p99 (s)"),
    ("heavy_e2e_p99", "heavy user e2e p99 (s)"),
    ("ttft_p99", "all TTFT p99 (s)"), ("wait_mean", "mean wait (s)"),
    ("wait_p99", "p99 wait (s)"), ("throughput_tok_s", "throughput (tok/s)"),
    ("jain_maxmin", "Jain (max-min share)"), ("jain_slowdown", "Jain (slowdown)"),
    ("preemptions", "preemptions"), ("overhead_frac", "swap+recompute frac"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--schedulers", nargs="+", default=list(SCHEDULERS), choices=list(SCHEDULERS))
    ap.add_argument("--config", help="JSON file with hardware/scheduler/workload overrides")
    ap.add_argument("--rate", type=float, help="total request rate (req/s)")
    ap.add_argument("--duration", type=float, help="arrival window (s)")
    ap.add_argument("--arrival", choices=["poisson", "gamma"])
    ap.add_argument("--burst-cv", type=float)
    ap.add_argument("--gpu-blocks", type=int)
    ap.add_argument("--chunked-prefill", action="store_true")
    ap.add_argument("--trace", help="CSV trace to replay")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--per-user", action="store_true", help="also print the per-user table")
    ap.add_argument("--json", help="write the summaries to this JSON file")
    a = ap.parse_args()

    cfg = SimConfig()
    if a.config:
        with open(a.config) as f:
            cfg = SimConfig.from_dict(json.load(f))
    wl = {k: v for k, v in dict(rate=a.rate, duration_s=a.duration, arrival=a.arrival,
                                 burst_cv=a.burst_cv, trace_csv=a.trace).items() if v is not None}
    hw = {"num_gpu_blocks": a.gpu_blocks} if a.gpu_blocks else {}
    sc = {"chunked_prefill": True} if a.chunked_prefill else {}
    cfg = with_changes(cfg, hardware=hw, scheduler=sc, workload=wl, seed=a.seed)

    results = []
    for name in a.schedulers:
        t = time.time()
        sim = Simulator(cfg, name).run()
        s = summarize(sim)
        s["wall_s"] = time.time() - t
        results.append((sim, s))

    w = 26
    print(f"\nWorkload: {results[0][1]['requests']} requests, rate={cfg.workload.rate} req/s, "
          f"{cfg.workload.arrival} arrivals, GPU KV blocks={cfg.hardware.num_gpu_blocks}, seed={cfg.seed}\n")
    print("metric".ljust(w) + "".join(s["scheduler"][:22].rjust(24) for _, s in results))
    for key, label in COLUMNS:
        print(label.ljust(w) + "".join(f"{s[key]:24.3f}" if isinstance(s[key], float)
                                       else f"{s[key]:24d}" for _, s in results))
    print("wall-clock (s)".ljust(w) + "".join(f"{s['wall_s']:24.1f}" for _, s in results))

    if a.per_user:
        for sim, s in results:
            print(f"\n[{s['scheduler']}] per-user results")
            print(f"{'user':10}{'reqs':>6}{'long%':>7}{'TTFT mean':>11}{'TTFT p99':>10}"
                  f"{'slowdown':>10}{'tokens':>10}{'mem-time':>11}")
            for u in per_user_table(sim):
                print(f"{u['user']:10}{u['requests']:6d}{100*u['long_frac']:7.0f}{u['ttft_mean']:11.2f}"
                      f"{u['ttft_p99']:10.2f}{u['slowdown_mean']:10.2f}{u['tokens']:10.0f}"
                      f"{u['mem_time_block_s']:11.0f}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump([s for _, s in results], f, indent=2)


if __name__ == "__main__":
    main()
