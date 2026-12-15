"""Camera-ready versions of the three call-rate figures with 95% intervals.

Same data, layout and palette as plot_fig1.py (left panel), plot_fig56.py (fig5)
and plot_fig7.py; only the uncertainty display is new.

  paper Fig 2 (F2_headline): left  = call rate vs alpha, Wilson 95% bands (n=200/point)
                             right = live-search frontier, mean +- std over 3 seeds (unchanged)
  paper Fig 3 (F6_models):   any-tool and per-tool call rates, Wilson 95% bands (n=150/point)
  paper Fig 5 (F5_knowledge_selective):
                             left  = decile mean log p(<tool_call>); a 95% t-interval
                                     is drawn only if results/fig7_left_perq.json with
                                     per-question values exists (the paper shows means)
                             right = tail/mid/head call rate, Wilson 95% error bars
Outputs to results/*_ci.{pdf,png}.
"""
import json
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import plot_fig1  # noqa: E402  (reuse series definitions, palette, despine)
import plot_fig56  # noqa: E402
import plot_fig7  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent.parent
Z = 1.96


def wilson(p, n):
    """95% Wilson score interval for a proportion p observed on n trials."""
    if n == 0:
        return (0.0, 0.0)
    den = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / den
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def save(fig, stem):
    for ext in ("pdf", "png"):
        out = HERE / f"results/{stem}_ci.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"saved {out}")


# ---------------------------------------------------------------- paper Fig 2
def fig_headline():
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(12, 4.3))
    for fname, label, color, marker in plot_fig1.LEFT_SERIES:
        d = json.loads((HERE / "results" / fname).read_text())
        n = d["n"]
        rates = {float(k): v for k, v in d["call_rate"].items()}
        xs = sorted(rates)
        ys = [rates[a] for a in xs]
        lo, hi = zip(*[wilson(y, n) for y in ys])
        axl.fill_between(xs, lo, hi, color=color, alpha=0.15, linewidth=0, zorder=2)
        axl.plot(xs, ys, marker=marker, color=color, label=label, linewidth=2,
                 markersize=7, markeredgecolor="white", markeredgewidth=0.8, zorder=3)
    axl.set_xlabel(r"steering strength $\alpha$  (layer 22)", fontsize=11)
    axl.set_ylabel("tool-call rate", fontsize=11)
    axl.set_ylim(-0.03, 1.03)
    axl.legend(fontsize=10, loc="upper left", frameon=False)
    plot_fig1.despine(axl)

    # right panel: identical to plot_fig1.py
    from collections import defaultdict
    # strict patterns: later runs (_full, _bias, _scope*, _a3, ...) share the
    # prefix but are not part of this figure
    right_series = [("fig1_right_neutral_seed[0-9].json", "neutral", plot_fig1.C_NEUTRAL, "o"),
                    ("fig1_right_heavy_seed[0-9].json", "search-heavy", plot_fig1.C_HEAVY, "s")]
    for pattern, label, color, marker in right_series:
        per_alpha = defaultdict(list)
        for f in sorted((HERE / "results").glob(pattern)):
            d = json.loads(f.read_text())
            for a, r in d["results"].items():
                per_alpha[float(a)].append((r["searches_per_q"], r["acc"]))
        pts = []
        for a in sorted(per_alpha):
            xy = per_alpha[a]
            mx = sum(p[0] for p in xy) / len(xy)
            my = sum(p[1] for p in xy) / len(xy)
            sx = (sum((p[0] - mx) ** 2 for p in xy) / len(xy)) ** 0.5
            sy = (sum((p[1] - my) ** 2 for p in xy) / len(xy)) ** 0.5
            pts.append((a, mx, my, sx, sy))
        axr.errorbar([p[1] for p in pts], [p[2] for p in pts],
                     xerr=[p[3] for p in pts], yerr=[p[4] for p in pts],
                     fmt=marker + "-", color=color, label=label, linewidth=2,
                     markersize=7, markeredgecolor="white", markeredgewidth=0.8,
                     capsize=2.5, elinewidth=1, zorder=3)
        for cond, a, dx, dy, text in plot_fig1.ANNOT:
            if cond != label:
                continue
            match = [p for p in pts if p[0] == a]
            if match:
                _, mx, my, _, _ = match[0]
                axr.annotate(text, (mx, my), xytext=(dx, dy),
                             textcoords="offset points", fontsize=8.5,
                             color=plot_fig1.INK)
    axr.set_xlabel("cost  (searches / question)", fontsize=11)
    axr.set_ylabel("answer accuracy", fontsize=11)
    axr.legend(fontsize=10, loc="lower right", frameon=False)
    plot_fig1.despine(axr)
    fig.tight_layout()
    save(fig, "F2_headline")


# ---------------------------------------------------------------- paper Fig 3
def fig_models():
    TOOLS = [("search", "#0072B2", "o"), ("calculator", "#009E73", "s"),
             ("python", "#C28200", "^")]
    fig, axgrid = plt.subplots(2, 3, figsize=(11, 6.4), sharey=True, sharex=True)
    axes = axgrid.ravel()
    for ax, (key, name, _c) in zip(axes, plot_fig56.MODELS):
        d = plot_fig56.load(key)
        n = d["n_eval"]
        xs = sorted(float(k) for k in d["call_rate"])
        key_of = lambda tbl, a: f"{a:g}" if f"{a:g}" in tbl else str(a)  # noqa: E731
        total = [d["call_rate"][key_of(d["call_rate"], a)] for a in xs]
        lo, hi = zip(*[wilson(y, n) for y in total])
        ax.fill_between(xs, lo, hi, color="#888888", alpha=0.15, linewidth=0)
        ax.plot(xs, total, "--", color="#888888", linewidth=1.6, label="any tool")
        for tool, c, mark in TOOLS:
            ys = [d["tool_rates"][key_of(d["tool_rates"], a)].get(tool, 0.0) for a in xs]
            lo, hi = zip(*[wilson(y, n) for y in ys])
            ax.fill_between(xs, lo, hi, color=c, alpha=0.13, linewidth=0)
            ax.plot(xs, ys, mark + "-", color=c, linewidth=2.2, markersize=7,
                    markeredgecolor="white", markeredgewidth=0.8, label=tool)
        ax.set_title(name, fontsize=13)
        ax.grid(alpha=0.25, linewidth=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=11)
    axes[2].tick_params(labelbottom=True)
    for ax in axes[2:5]:
        ax.set_xlabel(r"$\alpha$", fontsize=13)
    for ax in axgrid[:, 0]:
        ax.set_ylabel("tool-call rate", fontsize=13)
    axes[0].set_ylim(-0.04, 1.04)
    axes[5].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[5].legend(handles, labels, loc="center", frameon=False, fontsize=14,
                   handlelength=2.4, labelspacing=0.9)
    fig.tight_layout()
    save(fig, "F6_models")


# ---------------------------------------------------------------- paper Fig 5
def fig_knowledge():
    d = json.loads((HERE / "results/fig7_knowledge.json").read_text())
    perq_f = HERE / "results/fig7_left_perq.json"
    perq = json.loads(perq_f.read_text())["per_question_logp"] if perq_f.exists() else None
    per_dec = d["per_decile"]
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(11, 4.1))

    xs = sorted(int(k) for k in d["baseline_logp"])
    if perq is not None:
        means, half = [], []
        for x in xs:
            v = np.asarray(perq[str(x)], dtype=float)
            means.append(v.mean())
            half.append(2.023 * v.std(ddof=1) / math.sqrt(len(v)))  # t_{0.975, 39}
        axl.errorbar(xs, means, yerr=half, fmt="o-", color=plot_fig7.C2,
                     linewidth=2.2, markersize=7, markeredgecolor="white",
                     markeredgewidth=0.8, capsize=2.5, elinewidth=1)
    else:
        print("WARNING: fig7_left_perq.json missing; left panel without intervals")
        axl.plot(xs, [d["baseline_logp"][str(x)] for x in xs], "o-",
                 color=plot_fig7.C2, linewidth=2.2, markersize=7,
                 markeredgecolor="white", markeredgewidth=0.8)
    axl.set_xlabel("PopQA popularity decile  (0 = rarest)", fontsize=11)
    axl.set_ylabel(r"baseline $\log P(\langle$tool_call$\rangle)$", fontsize=11)
    axl.set_xticks(xs)

    w = 0.36
    for j, (alpha, color) in enumerate([("1.0", plot_fig7.C1), ("2.0", plot_fig7.C2)]):
        rates = d["steered"][alpha]
        ys, err_lo, err_hi = [], [], []
        for _, decs in plot_fig7.GROUPS:
            n = per_dec * len(decs)
            p = float(np.mean([rates[str(dec)] for dec in decs]))
            lo, hi = wilson(p, n)
            ys.append(p)
            err_lo.append(p - lo)
            err_hi.append(hi - p)
        axr.bar(np.arange(len(plot_fig7.GROUPS)) + (j - 0.5) * w, ys, width=w,
                color=color, label=fr"$\alpha=+{alpha[0]}$",
                yerr=[err_lo, err_hi], capsize=3,
                error_kw=dict(elinewidth=1, ecolor="#444444"))
    axr.set_xticks(range(len(plot_fig7.GROUPS)))
    axr.set_xticklabels([g for g, _ in plot_fig7.GROUPS], fontsize=10)
    axr.set_ylabel("induced tool-call rate", fontsize=11)
    axr.legend(fontsize=10, frameon=False)

    for ax in (axl, axr):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#999999")
        ax.tick_params(colors="#666666", labelsize=10)
        ax.grid(alpha=0.25, linewidth=0.6, axis="y")
        ax.set_axisbelow(True)
    axl.grid(alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    save(fig, "F5_knowledge_selective")


if __name__ == "__main__":
    fig_headline()
    fig_models()
    fig_knowledge()
