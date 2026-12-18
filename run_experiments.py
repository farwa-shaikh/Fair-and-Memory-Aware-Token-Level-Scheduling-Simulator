"""Output layer: run every experiment of the paper and save tables + figures.

    python run_experiments.py              # all experiments, 3 seeds (about 5-10 min)
    python run_experiments.py --quick      # 1 seed, shorter runs (smoke test)
    python run_experiments.py --only E1 E5 # a subset

Results go to results/*.csv (+ results/summary.json); figures to figures/*.png
(made by plots.py, which can be re-run alone: python plots.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np

from llmsim import SimConfig, Simulator, UserProfile, per_user_table, request_rows, summarize, with_changes

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SCHEDS = ["fcfs", "vtc", "mlfq", "fair_mlfq"]

MEMHOG_USERS = [UserProfile("chat1", 1.0, 0.0), UserProfile("chat2", 1.0, 0.0),
                UserProfile("chat3", 1.0, 0.0),
                UserProfile("heavy_ctx", 0.20, 1.0, long_prompt=3000, long_output=800)]


# ---------------------------------------------------------------------------
def class_metrics(sim) -> dict:
    """P99 TTFT / e2e for light vs heavy users and short vs long requests."""
    rows = [r for r in request_rows(sim) if r["finished"]]
    out = {}
    for who in ("light", "heavy"):
        for cat in ("short", "long"):
            rs = [r for r in rows if r["category"] == cat
                  and (r["user"].startswith("heavy") == (who == "heavy"))]
            for k in ("ttft", "e2e"):
                vals = [r[k] for r in rs]
                out[f"{who}_{cat}_{k}_p99"] = float(np.percentile(vals, 99)) if vals else float("nan")
                out[f"{who}_{cat}_{k}_p50"] = float(np.percentile(vals, 50)) if vals else float("nan")
    return out


def worker(job: dict) -> dict:
    cfg = SimConfig.from_dict(job["cfg"])
    t = time.time()
    sim = Simulator(cfg, job["scheduler"]).run()
    row = {"exp": job["exp"], "label": job["label"], "scheduler_key": job["scheduler"],
           "seed": cfg.seed, **job.get("tags", {})}
    row.update(summarize(sim))
    row.update(class_metrics(sim))
    row["wall_s"] = time.time() - t
    if job.get("detail"):
        row["_per_user"] = per_user_table(sim)
        row["_samples"] = [{"t": s["t"], "gpu_used": s["gpu_used"], "levels": s["levels"],
                            "user_tokens": s["user_tokens"], "user_memtime": s["user_memtime"]}
                           for s in sim.samples]
        row["_window_tokens"] = sim.window_tokens
    return row


def job(exp, label, scheduler, cfg, tags=None, detail=False):
    return {"exp": exp, "label": label, "scheduler": scheduler, "cfg": asdict(cfg),
            "tags": tags or {}, "detail": detail}


# ---------------------------------------------------------------------------
def experiments(seeds, duration, only):
    base = with_changes(SimConfig(), workload=dict(duration_s=duration))
    J = []
    want = lambda e: not only or e in only

    # E1  load sweep on the main mix (5 light users + 1 heavy user)
    if want("E1"):
        for rate in (0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0):
            for s in seeds:
                cfg = with_changes(base, workload=dict(rate=rate), seed=s)
                J += [job("E1", k, k, cfg, {"rate": rate}) for k in SCHEDS]

    # E2  per-user detail at high load (time series and per-user tables)
    if want("E2"):
        cfg = with_changes(base, workload=dict(rate=1.6), seed=seeds[0])
        J += [job("E2", k, k, cfg, {"rate": 1.6}, detail=True) for k in SCHEDS]

    # E3  memory-hog user: same kind of token demand, much more KV memory-time
    if want("E3"):
        for rate in (2.4, 3.0, 3.6):
            for s in seeds:
                cfg = with_changes(base, workload=dict(rate=rate, users=MEMHOG_USERS), seed=s)
                J += [job("E3", k, k, cfg, {"rate": rate}, detail=(s == seeds[0])) for k in SCHEDS]
                J.append(job("E3", "fair_mlfq_tokens_only", "fair_mlfq",
                             with_changes(cfg, scheduler=dict(memory_cost=False)), {"rate": rate},
                             detail=(s == seeds[0])))

    # E4  bursty arrivals (Gamma, CV = 3) vs Poisson
    if want("E4"):
        for rate in (0.8, 1.0, 1.2, 1.4):
            for s in seeds:
                cfg = with_changes(base, workload=dict(rate=rate, arrival="gamma", burst_cv=3.0), seed=s)
                J += [job("E4", k, k, cfg, {"rate": rate, "arrival": "gamma"}) for k in SCHEDS]

    # E5  ablation at high load
    if want("E5"):
        variants = [
            ("Full design", {}),
            ("- fair picker", dict(fair_picker=False)),
            ("- memory-time cost", dict(memory_cost=False)),
            ("- victim selector (vLLM rule)", dict(victim_policy="lifo", eviction_mode="recompute")),
            ("- boost", dict(boost_period_s=None)),
            ("- futile-preemption check", dict(futile_check=False)),
            ("- residency window", dict(min_residency_s=0.0)),
            ("- fresh-only eviction", dict(fresh_only_evict=False)),
            ("- all three guards", dict(futile_check=False, min_residency_s=0.0,
                                         fresh_only_evict=False, victim_memory="big")),
        ]
        for rate in (1.6,):
            for s in seeds:
                cfg = with_changes(base, workload=dict(rate=rate), seed=s)
                for label, sc in variants:
                    J.append(job("E5", label, "fair_mlfq", with_changes(cfg, scheduler=sc), {"rate": rate}))
                for k in ("fcfs", "vtc", "mlfq"):
                    J.append(job("E5", k, k, cfg, {"rate": rate}))

    # E6  victim selection and swap-vs-recompute under memory pressure (RQ2)
    if want("E6"):
        variants = [
            ("vLLM rule: newest + recompute", dict(victim_policy="lifo", eviction_mode="recompute")),
            ("lowest priority + swap", dict(victim_policy="lowest_priority", eviction_mode="swap")),
            ("score + always recompute", dict(eviction_mode="recompute")),
            ("score + always swap", dict(eviction_mode="swap")),
            ("score + cost model (proposed)", {}),
        ]
        for blocks in (600, 900, 1500):
            for s in seeds:
                cfg = with_changes(base, hardware=dict(num_gpu_blocks=blocks), workload=dict(rate=1.4), seed=s)
                for label, sc in variants:
                    J.append(job("E6", label, "fair_mlfq", with_changes(cfg, scheduler=sc),
                                 {"gpu_blocks": blocks, "rate": 1.4}))
                J.append(job("E6", "fcfs", "fcfs", cfg, {"gpu_blocks": blocks, "rate": 1.4}))

    # E7  sensitivity of the proposed scheduler
    if want("E7"):
        sweeps = {
            "min_residency_s": [0.0, 0.5, 1.0, 2.0, 4.0],
            "boost_period_s": [2.0, 4.0, 8.0, 16.0, None],
            "w_mem": [0.0, 0.01, 0.02, 0.05, 0.1],
        }
        for rate in (1.2, 1.6):
            for s in seeds:
                cfg = with_changes(base, workload=dict(rate=rate), seed=s)
                for param, values in sweeps.items():
                    for v in values:
                        J.append(job("E7", f"{param}={v}", "fair_mlfq",
                                     with_changes(cfg, scheduler={param: v}),
                                     {"rate": rate, "param": param, "value": "off" if v is None else v}))

    # E8  chunked prefill (Sarathi-style) is orthogonal to the scheduler
    if want("E8"):
        for s in seeds:
            cfg = with_changes(base, workload=dict(rate=1.6), seed=s)
            for k in SCHEDS:
                J.append(job("E8", k, k, cfg, {"chunked": False, "rate": 1.6}))
                J.append(job("E8", k, k, with_changes(cfg, scheduler=dict(chunked_prefill=True)),
                             {"chunked": True, "rate": 1.6}))
    # E9  does the swap-or-recompute cost model adapt to the hardware? (PCIe sweep)
    if want("E9"):
        modes = [("always recompute", "recompute"), ("always swap", "swap"), ("cost model (proposed)", "cost")]
        for bw in (6.0, 12.0, 20.0, 32.0):
            for s in seeds:
                cfg = with_changes(base, hardware=dict(pcie_gbps=bw), workload=dict(rate=1.4), seed=s)
                for label, mode in modes:
                    J.append(job("E9", label, "fair_mlfq", with_changes(cfg, scheduler=dict(eviction_mode=mode)),
                                 {"pcie_gbps": bw, "rate": 1.4}))
    return J


def save(rows, path):
    keys = sorted({k for r in rows for k in r if not k.startswith("_")})
    first = ["exp", "label", "scheduler", "scheduler_key", "seed"]
    keys = [k for k in first if k in keys] + [k for k in keys if k not in first]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    seeds = [1] if a.quick else [1, 2, 3]
    duration = 120.0 if a.quick else 300.0
    os.makedirs(RES, exist_ok=True)

    jobs = experiments(seeds, duration, set(a.only or []))
    print(f"{len(jobs)} simulation runs on {a.workers} worker processes ...", flush=True)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, row in enumerate(ex.map(worker, jobs, chunksize=1), 1):
            rows.append(row)
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} done ({time.time() - t0:.0f} s)", flush=True)

    by_exp = {}
    for r in rows:
        by_exp.setdefault(r["exp"], []).append(r)
    for exp, rs in by_exp.items():
        save(rs, os.path.join(RES, f"{exp}.csv"))
        detail = [{"label": r["label"], "tags": {k: r[k] for k in ("rate",) if k in r},
                   "seed": r["seed"], "scheduler": r["scheduler"],
                   "per_user": r["_per_user"], "samples": r["_samples"],
                   "window_tokens": r["_window_tokens"]} for r in rs if "_per_user" in r]
        if detail:
            with open(os.path.join(RES, f"{exp}_detail.json"), "w") as f:
                json.dump(detail, f)
    with open(os.path.join(RES, "config_default.json"), "w") as f:
        json.dump(asdict(SimConfig()), f, indent=2)
    print(f"finished in {time.time() - t0:.0f} s; results in {RES}")

    import plots
    plots.main()


if __name__ == "__main__":
    main()
