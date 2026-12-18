"""Output layer: Plots & Tables. Reads results/*.csv and writes figures/*.png
plus results/tables.md (the numbers quoted in the paper)."""
from __future__ import annotations

import csv
import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from llmsim.config import HardwareConfig
from llmsim.cost_model import CostModel

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")

# Validated categorical palette (light surface); fixed entity -> colour mapping.
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
STYLE = {   # scheduler -> (label, colour, marker, linestyle)
    "fair_mlfq": ("Fair-MLFQ (proposed)", SERIES[0], "o", "-"),
    "fcfs": ("vLLM-FCFS", SERIES[1], "s", "--"),
    "vtc": ("VTC", SERIES[2], "^", "-."),
    "mlfq": ("MLFQ (FastServe-like)", SERIES[3], "D", ":"),
}
ORDER = ["fair_mlfq", "fcfs", "vtc", "mlfq"]

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 9.5,
    "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "lines.markersize": 5, "legend.frameon": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "axes.titleweight": "bold", "axes.titlecolor": INK,
})


def load(exp):
    path = os.path.join(RES, f"{exp}.csv")
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            for k, v in r.items():
                if v in ("True", "False"):
                    r[k] = 1.0 if v == "True" else 0.0
                    continue
                try:
                    r[k] = float(v)
                except (TypeError, ValueError):
                    pass
            rows.append(r)
    return rows


def agg(rows, key_fields, metric):
    """(mean, std, n, min, max) of `metric` over seeds, grouped by key_fields."""
    g = defaultdict(list)
    for r in rows:
        v = r.get(metric)
        if isinstance(v, float) and not math.isnan(v):
            g[tuple(r[k] for k in key_fields)].append(v)
    return {k: (float(np.mean(v)), float(np.std(v)), len(v), float(np.min(v)), float(np.max(v)))
            for k, v in g.items()}


def line(ax, xs, stats, sched, logy=False):
    label, color, marker, ls = STYLE[sched]
    m = np.array([stats[x][0] for x in xs])
    lo = np.array([stats[x][3] for x in xs])     # band: min-max over seeds
    hi = np.array([stats[x][4] for x in xs])
    ax.plot(xs, m, color=color, marker=marker, ls=ls, label=label, zorder=3,
            markeredgecolor="white", markeredgewidth=0.8)
    ax.fill_between(xs, lo, hi, color=color, alpha=0.12, lw=0, zorder=2)
    if logy:
        ax.set_yscale("log")


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  wrote figures/" + name)


# ---------------------------------------------------------------------------
def fig_cost_model():
    hw = HardwareConfig()
    cm = CostModel(hw)
    ctx = np.arange(16, 4097, 16)
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.plot(ctx, [cm.recompute_ms(c) for c in ctx], color=SERIES[1], ls="--", label="Recompute (prefill of the context)")
    for bw, col, ls in ((20.0, SERIES[0], "-"), (8.0, SERIES[2], "-.")):
        hw2 = HardwareConfig(pcie_gbps=bw)
        cm2 = CostModel(hw2)
        ax.plot(ctx, [cm2.swap_roundtrip_ms(-(-c // hw.block_size)) for c in ctx], color=col, ls=ls,
                label=f"Swap out + in, PCIe {bw:.0f} GB/s")
    ax.set_xlabel("Context length of the preempted request (tokens)")
    ax.set_ylabel("Cost of one preemption (ms)")
    ax.set_title("Swap or recompute? Cost model (13B model, A100-40GB)")
    ax.legend(loc="upper left")
    save(fig, "fig_cost_model.png")


def fig_load_sweep(rows):
    if not rows:
        return
    rates = sorted({r["rate"] for r in rows})
    panels = [("light_short_ttft_p99", "(a) Light users, short requests: P99 TTFT (s)", True),
              ("throughput_tok_s", "(b) Throughput (output tokens/s)", False),
              ("jain_maxmin", "(c) Fairness: Jain's index on max-min share", False),
              ("heavy_long_e2e_p99", "(d) Heavy user, long requests: P99 latency (s)", True)]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    for ax, (metric, title, logy) in zip(axes.flat, panels):
        st = agg(rows, ("scheduler_key", "rate"), metric)
        for k in ORDER:
            line(ax, rates, {x: st[(k, x)] for x in rates}, k, logy)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Request rate (req/s)")
    axes[0, 0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig_load_sweep.png")


def fig_per_user(detail):
    if not detail:
        return
    classes = [("light_short", "Light users\nshort"), ("light_long", "Light users\nlong"),
               ("heavy_short", "Heavy user\nshort"), ("heavy_long", "Heavy user\nlong")]
    rows = {r["scheduler_key"]: r for r in load("E2")}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1.25, 1]})
    w = 0.2
    x = np.arange(len(classes))
    for i, k in enumerate(ORDER):
        label, color, _, _ = STYLE[k]
        vals = [rows[k][f"{c}_ttft_p99"] for c, _ in classes]
        ax1.bar(x + (i - 1.5) * w, vals, w * 0.92, color=color, label=label, zorder=3)
    ax1.set_xticks(x, [c for _, c in classes])
    ax1.set_yscale("log")
    ax1.set_ylabel("P99 TTFT (s), log scale")
    ax1.set_title("(a) P99 time to first token by user class", loc="left")
    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
    # heavy user's share of the served tokens over time
    for d in detail:
        k = {v[0]: kk for kk, v in STYLE.items()}.get(d["scheduler"])
        if k is None:
            continue
        t, share = [], []
        for s in d["samples"]:
            tot = sum(s["user_tokens"].values())
            if tot > 0:
                t.append(s["t"])
                share.append(100 * s["user_tokens"].get("heavy", 0) / tot)
        label, color, _, ls = STYLE[k]
        ax2.plot(t, share, color=color, ls=ls, label=label, lw=1.4)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Heavy user's share of tokens (%)")
    ax2.set_title("(b) Share of service taken by the heavy user", loc="left")
    fig.tight_layout()
    save(fig, "fig_per_user.png")


def fig_queues(detail):
    d = next((d for d in detail if d["scheduler"].startswith("Fair-MLFQ")), None)
    if not d:
        return
    t = [s["t"] for s in d["samples"]]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 3.8), sharex=True)
    for lvl, col in zip(("0", "1", "2"), (SERIES[0], SERIES[2], SERIES[3])):
        ax1.plot(t, [s["levels"].get(lvl, s["levels"].get(int(lvl), 0)) for s in d["samples"]],
                 color=col, lw=1.2, label=f"Q{lvl}")
    ax1.set_ylabel("Requests in queue")
    ax1.set_title("(a) Fair-MLFQ queue occupancy (Q0 top priority)", loc="left")
    ax1.legend(loc="upper left", ncol=3)
    ax2.plot(t, [100 * s["gpu_used"] / 900 for s in d["samples"]], color=SERIES[0], lw=1.2)
    ax2.set_ylabel("KV blocks used (%)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylim(0, 105)
    ax2.set_title("(b) GPU KV-cache occupancy", loc="left")
    fig.tight_layout()
    save(fig, "fig_queues.png")


def fig_memhog(rows):
    if not rows:
        return
    det = [d for d in json.load(open(os.path.join(RES, "E3_detail.json")))
           if d["tags"].get("rate") == 3.0 and d["scheduler"] == "vLLM-FCFS"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0))
    if det:
        pu = det[0]["per_user"]
        tok = sum(u["tokens"] for u in pu)
        mt = sum(u["mem_time_block_s"] for u in pu)
        x = np.arange(len(pu))
        ax1.bar(x - 0.2, [100 * u["tokens"] / tok for u in pu], 0.38, color=SERIES[0], label="Tokens served", zorder=3)
        ax1.bar(x + 0.2, [100 * u["mem_time_block_s"] / mt for u in pu], 0.38, color=SERIES[1],
                label="KV memory-time", zorder=3)
        ax1.set_xticks(x, [u["user"] for u in pu])
        ax1.set_ylabel("Share of the total (%)")
        ax1.set_title("(a) Token share vs memory-time share", loc="left")
        ax1.legend(loc="upper left")
    rates = sorted({r["rate"] for r in rows})
    st = agg([r for r in rows if r["label"] in STYLE], ("scheduler_key", "rate"), "light_short_ttft_p99")
    for k in ORDER:
        line(ax2, rates, {x: st[(k, x)] for x in rates}, k, logy=True)
    st2 = agg([r for r in rows if r["label"] == "fair_mlfq_tokens_only"], ("rate",), "light_short_ttft_p99")
    ax2.plot(rates, [st2[(x,)][0] for x in rates], color=SERIES[4], marker="v", ls="-",
             label="Fair-MLFQ, token-only cost", markeredgecolor="white")
    ax2.set_xlabel("Request rate (req/s)")
    ax2.set_ylabel("P99 TTFT of chat users (s)")
    ax2.set_title("(b) Chat users' P99 TTFT", loc="left")
    ax2.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    save(fig, "fig_memhog.png")


def fig_bursty(rows, e1):
    if not rows:
        return
    rates = sorted({r["rate"] for r in rows})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    st = agg(rows, ("scheduler_key", "rate"), "light_short_ttft_p99")
    for k in ORDER:
        line(ax1, rates, {x: st[(k, x)] for x in rates}, k, logy=True)
    ax1.set_title("(a) Light-user P99 TTFT (s)", loc="left")
    ax1.set_xlabel("Request rate (req/s)")
    ax1.legend(loc="upper left", fontsize=7)
    st = agg(rows, ("scheduler_key", "rate"), "throughput_tok_s")
    for k in ORDER:
        line(ax2, rates, {x: st[(k, x)] for x in rates}, k)
    ax2.set_title("(b) Throughput (tokens/s)", loc="left")
    ax2.set_xlabel("Request rate (req/s)")
    fig.tight_layout()
    save(fig, "fig_bursty.png")


def fig_ablation(rows):
    if not rows:
        return
    labels = [l for l in dict.fromkeys(r["label"] for r in rows)]
    names = {"fcfs": "vLLM-FCFS (baseline)", "vtc": "VTC (baseline)", "mlfq": "MLFQ FastServe-like (baseline)"}
    metrics = [("light_short_ttft_p99", "Light-user P99 TTFT (s)"), ("throughput_tok_s", "Throughput (tokens/s)"),
               ("overhead_frac", "Swap + recompute time (% of GPU time)")]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.4), sharey=True)
    y = np.arange(len(labels))[::-1]
    for ax, (m, title) in zip(axes, metrics):
        st = agg(rows, ("label",), m)
        vals = [st[(l,)][0] * (100 if m == "overhead_frac" else 1) for l in labels]
        cols = [SERIES[0] if l == "Full design" else (STYLE[l][1] if l in STYLE else "#9a9994") for l in labels]
        ax.barh(y, vals, color=cols, height=0.7, zorder=3)
        for yy, v in zip(y, vals):
            ax.text(v, yy, f" {v:.1f}" if v < 100 else f" {v:.0f}", va="center", fontsize=7, color=INK2)
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.margins(x=0.25)
    axes[0].set_yticks(y, [names.get(l, l) for l in labels])
    fig.tight_layout()
    save(fig, "fig_ablation.png")


def fig_victim(rows):
    if not rows:
        return
    blocks = sorted({r["gpu_blocks"] for r in rows})
    labels = [l for l in dict.fromkeys(r["label"] for r in rows) if l != "fcfs"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0))
    styles = ["--", "-.", ":", (0, (5, 1)), "-"]
    markers = ["s", "^", "D", "v", "o"]
    cols = [SERIES[1], SERIES[3], SERIES[4], SERIES[2], SERIES[0]]
    for (m, ax, title, scale) in (("overhead_frac", ax1, "(a) Preemption overhead (% of GPU time)", 100),
                                  ("light_short_ttft_p99", ax2, "(b) Light-user P99 TTFT (s)", 1)):
        st = agg(rows, ("label", "gpu_blocks"), m)
        for l, ls, mk, c in zip(labels, styles, markers, cols):
            ax.plot(blocks, [st[(l, b)][0] * scale for b in blocks], ls=ls, marker=mk, color=c, label=l,
                    markeredgecolor="white")
        ax.set_xlabel("GPU KV-cache size (blocks of 16 tokens)")
        ax.set_title(title, loc="left")
    ax1.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    save(fig, "fig_victim.png")


def fig_sensitivity(rows):
    if not rows:
        return
    params = [("min_residency_s", "Residency window (s)"), ("boost_period_s", "Boost period (s)"),
              ("w_mem", "Memory weight $w_{mem}$")]
    fig, axes = plt.subplots(3, 3, figsize=(7.6, 6.2))
    for j, (p, xl) in enumerate(params):
        sub = [r for r in rows if r["param"] == p]
        vals = list(dict.fromkeys(r["value"] for r in sub))
        xs = np.arange(len(vals))
        for i, (m, yl) in enumerate((("light_short_ttft_p99", "Light-user\nP99 TTFT (s)"),
                                      ("heavy_long_e2e_p99", "Heavy user, long\nP99 latency (s)"),
                                      ("throughput_tok_s", "Throughput (tok/s)"))):
            ax = axes[i, j]
            for rate, col, mk in ((1.2, SERIES[2], "^"), (1.6, SERIES[0], "o")):
                st = agg([r for r in sub if r["rate"] == rate], ("value",), m)
                ax.plot(xs, [st[(v,)][0] for v in vals], color=col, marker=mk, label=f"{rate} req/s",
                        markeredgecolor="white")
            ax.set_xticks(xs, [("off" if v == "off" else f"{v:g}") for v in vals])
            if j == 0:
                ax.set_ylabel(yl)
            if i == 2:
                ax.set_xlabel(xl)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    save(fig, "fig_sensitivity.png")


def fig_chunked(rows):
    if not rows:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    x = np.arange(len(ORDER))
    for ax, m, title in ((ax1, "light_short_ttft_p99", "(a) Light-user P99 TTFT (s)"),
                         (ax2, "throughput_tok_s", "(b) Throughput (tokens/s)")):
        st = agg(rows, ("scheduler_key", "chunked"), m)
        for i, (ch, lab, alpha) in enumerate(((0.0, "Whole prefill", 0.45), (1.0, "Chunked prefill (512)", 1.0))):
            vals = [st[(k, ch)][0] for k in ORDER]
            ax.bar(x + (i - 0.5) * 0.38, vals, 0.36, color=[STYLE[k][1] for k in ORDER], alpha=alpha,
                   label=lab, zorder=3, edgecolor="white")
        ax.set_xticks(x, [STYLE[k][0].replace(" (", "\n(") for k in ORDER], fontsize=7)
        ax.set_title(title, loc="left")
    ax1.set_yscale("log")
    ax1.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    save(fig, "fig_chunked.png")


def fig_pcie(rows):
    if not rows:
        return
    bws = sorted({r["pcie_gbps"] for r in rows})
    labels = list(dict.fromkeys(r["label"] for r in rows))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    look = {"always recompute": (SERIES[1], "s", "--"), "always swap": (SERIES[2], "^", "-."),
            "cost model (proposed)": (SERIES[0], "o", "-")}
    for ax, m, title, scale in ((ax1, "overhead_frac", "(a) Preemption overhead (% of GPU time)", 100),
                                (ax2, "throughput_tok_s", "(b) Throughput (tokens/s)", 1)):
        st = agg(rows, ("label", "pcie_gbps"), m)
        for l in labels:
            c, mk, ls = look[l]
            ax.plot(bws, [st[(l, b)][0] * scale for b in bws], color=c, marker=mk, ls=ls, label=l,
                    markeredgecolor="white")
        ax.set_xlabel("Effective PCIe bandwidth (GB/s)")
        ax.set_title(title, loc="left")
    ax1.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    save(fig, "fig_pcie.png")


# ---------------------------------------------------------------------------
def fmt(m, s=None, d=2):
    if m is None or (isinstance(m, float) and math.isnan(m)):
        return "-"
    return f"{m:.{d}f}" if s is None else f"{m:.{d}f} ± {s:.{d}f}"


def tables():
    out = []
    e1 = load("E1")
    if e1:
        out.append("## T1. Main mix, 1.6 req/s (mean ± std over seeds)\n")
        cols = [("light_short_ttft_p50", 2), ("light_short_ttft_p99", 2), ("heavy_long_e2e_p99", 1),
                ("wait_mean", 2), ("throughput_tok_s", 1), ("jain_maxmin", 3), ("jain_slowdown", 3),
                ("preemptions", 0), ("overhead_frac", 3)]
        out.append("| scheduler | " + " | ".join(c for c, _ in cols) + " |")
        out.append("|" + "---|" * (len(cols) + 1))
        for rate in (1.0, 1.6, 2.0):
            for k in ORDER:
                cells = []
                for c, d in cols:
                    st = agg([r for r in e1 if r["rate"] == rate], ("scheduler_key",), c)
                    cells.append(fmt(*st[(k,)][:2], d=d))
                out.append(f"| {STYLE[k][0]} @ {rate} | " + " | ".join(cells) + " |")
        out.append("")
    for exp, key, title in (("E5", "label", "T2. Ablation at 1.6 req/s"),
                            ("E8", "label", "T5. Chunked prefill")):
        rows = load(exp)
        if not rows:
            continue
        out.append(f"## {title}\n")
        cols = ["light_short_ttft_p99", "heavy_long_e2e_p99", "throughput_tok_s", "jain_maxmin",
                "preemptions", "overhead_frac"]
        out.append("| variant | " + " | ".join(cols) + " |")
        out.append("|" + "---|" * (len(cols) + 1))
        groups = ("label", "chunked") if exp == "E8" else ("label",)
        stats = {c: agg(rows, groups, c) for c in cols}
        for g in dict.fromkeys(tuple(r[f] for f in groups) for r in rows):
            out.append(f"| {' / '.join(str(x) for x in g)} | "
                       + " | ".join(fmt(*stats[c][g][:2], d=3 if c in ("jain_maxmin", "overhead_frac") else 2)
                                    for c in cols) + " |")
        out.append("")
    rows = load("E6")
    if rows:
        out.append("## T3. Victim selection and eviction mode (rate 1.4)\n")
        cols = ["light_short_ttft_p99", "throughput_tok_s", "preemptions", "swaps", "recomputes", "overhead_frac"]
        out.append("| GPU blocks | variant | " + " | ".join(cols) + " |")
        out.append("|" + "---|" * (len(cols) + 2))
        stats = {c: agg(rows, ("gpu_blocks", "label"), c) for c in cols}
        for g in dict.fromkeys((r["gpu_blocks"], r["label"]) for r in rows):
            out.append(f"| {g[0]:.0f} | {g[1]} | " + " | ".join(
                fmt(*stats[c][g][:2], d=3 if c == "overhead_frac" else 2) for c in cols) + " |")
        out.append("")
    rows = load("E9")
    if rows:
        out.append("## T8. Swap vs recompute vs cost model across PCIe bandwidth (900 blocks, 1.4 req/s)\n")
        cols = ["light_short_ttft_p99", "throughput_tok_s", "swaps", "recomputes", "overhead_frac"]
        out.append("| PCIe GB/s | variant | " + " | ".join(cols) + " |")
        out.append("|" + "---|" * (len(cols) + 2))
        stats = {c: agg(rows, ("pcie_gbps", "label"), c) for c in cols}
        for g in sorted(dict.fromkeys((r["pcie_gbps"], r["label"]) for r in rows)):
            out.append(f"| {g[0]:.0f} | {g[1]} | " + " | ".join(
                fmt(*stats[c][g][:2], d=3 if c == "overhead_frac" else 2) for c in cols) + " |")
        out.append("")
    rows = load("E7")
    if rows:
        out.append("## T9. Sensitivity of Fair-MLFQ\n")
        cols = ["light_short_ttft_p99", "heavy_long_e2e_p99", "throughput_tok_s", "preemptions", "overhead_frac"]
        out.append("| rate | parameter | value | " + " | ".join(cols) + " |")
        out.append("|" + "---|" * (len(cols) + 3))
        stats = {c: agg(rows, ("rate", "param", "value"), c) for c in cols}
        for g in dict.fromkeys((r["rate"], r["param"], r["value"]) for r in rows):
            out.append(f"| {g[0]} | {g[1]} | {g[2]} | " + " | ".join(
                fmt(*stats[c][g][:2], d=3 if c == "overhead_frac" else 2) for c in cols) + " |")
        out.append("")
    for exp, title in (("E3", "T4. Memory-hog scenario"), ("E4", "T6. Bursty arrivals (Gamma CV=3)")):
        rows = load(exp)
        if not rows:
            continue
        out.append(f"## {title}\n")
        cols = ["light_short_ttft_p99", "light_short_e2e_p99", "heavy_e2e_p99", "throughput_tok_s",
                "jain_maxmin", "preemptions", "overhead_frac"]
        out.append("| rate | variant | " + " | ".join(cols) + " |")
        out.append("|" + "---|" * (len(cols) + 2))
        stats = {c: agg(rows, ("rate", "label"), c) for c in cols}
        for g in sorted(dict.fromkeys((r["rate"], r["label"]) for r in rows)):
            out.append(f"| {g[0]} | {g[1]} | " + " | ".join(
                fmt(*stats[c][g][:2], d=3 if c in ("jain_maxmin", "overhead_frac") else 2) for c in cols) + " |")
        out.append("")
    det = os.path.join(RES, "E2_detail.json")
    if os.path.exists(det):
        out.append("## T7. Per-user results at 1.6 req/s (seed 1)\n")
        out.append("| scheduler | user | requests | long % | TTFT mean | TTFT p99 | slowdown | tokens | mem-time (block-s) |")
        out.append("|---|---|---|---|---|---|---|---|---|")
        for d in json.load(open(det)):
            for u in d["per_user"]:
                out.append(f"| {d['scheduler']} | {u['user']} | {u['requests']} | {100*u['long_frac']:.0f} | "
                           f"{u['ttft_mean']:.2f} | {u['ttft_p99']:.2f} | {u['slowdown_mean']:.2f} | "
                           f"{u['tokens']:.0f} | {u['mem_time_block_s']:.0f} |")
        out.append("")
    with open(os.path.join(RES, "tables.md"), "w", encoding="utf8") as f:
        f.write("\n".join(out))
    print("  wrote results/tables.md")


def main():
    print("making figures ...")
    fig_cost_model()
    fig_load_sweep(load("E1"))
    det2 = json.load(open(os.path.join(RES, "E2_detail.json"))) if os.path.exists(os.path.join(RES, "E2_detail.json")) else []
    fig_per_user(det2)
    fig_queues(det2)
    if os.path.exists(os.path.join(RES, "E3_detail.json")):
        fig_memhog(load("E3"))
    fig_bursty(load("E4"), load("E1"))
    fig_ablation(load("E5"))
    fig_victim(load("E6"))
    fig_sensitivity(load("E7"))
    fig_chunked(load("E8"))
    fig_pcie(load("E9"))
    tables()


if __name__ == "__main__":
    main()
