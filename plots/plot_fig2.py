"""Plot Fig 2 replacement: layer x alpha steering map (Delta log p(t*), nats).

Diverging colormap from the validated pair (#0072B2 suppress / #D55E00 boost,
neutral near-white midpoint), symmetric around 0; equal-width categorical alpha
columns as in the original; dashed sweet-spot box computed from the data.
No title (captioned in the paper). Outputs PDF + PNG.
"""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root

CMAP = LinearSegmentedColormap.from_list(
    "div_bo", ["#0072B2", "#7fb3d8", "#f4f3f0", "#e8a878", "#D55E00"]
)
GREEN = "#007a59"


def main():
    files = sorted(HERE.glob("results/fig2_layers_*.json"))
    table, alphas = {}, None
    for f in files:
        d = json.loads(f.read_text())
        alphas = d["alphas"]
        for L, row in d["table"].items():
            table[int(L)] = [row[str(a)] if str(a) in row else row[repr(a)] for a in alphas]
    layers = sorted(table)
    M = np.array([table[L] for L in layers])  # [n_layers, n_alphas]

    # sweet spot: strongest contiguous 4-layer band whose rows are MONOTONE in
    # alpha (1-nat tolerance) - strength alone would pick the erratic last layers
    i_neg = alphas.index(-2)
    i_pos = alphas.index(2)
    mono = np.array([all(r[i] <= r[i + 1] + 1.0 for i in range(len(r) - 1)) for r in M])
    strength = np.minimum(M[:, i_pos], -M[:, i_neg])
    cands = [i for i in range(len(layers) - 3) if mono[i : i + 4].all()]
    best = max(cands, key=lambda i: strength[i : i + 4].sum())
    lo, hi = layers[best], layers[best + 3]

    vmax = np.abs(M).max()
    fig, ax = plt.subplots(figsize=(6.2, 7.5))
    mesh = ax.pcolormesh(
        np.arange(len(alphas) + 1), np.arange(len(layers) + 1) - 0.5, M,
        cmap=CMAP, norm=TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax),
        edgecolors="white", linewidth=0.4,
    )
    ax.set_xticks(np.arange(len(alphas)) + 0.5)
    ax.set_xticklabels([f"{a:g}" for a in alphas], fontsize=10)
    ax.set_yticks(np.arange(0, len(layers), 5))
    ax.set_yticklabels([str(layers[i]) for i in range(0, len(layers), 5)], fontsize=10)
    ax.set_xlabel(r"steering strength $\alpha$", fontsize=12)
    ax.set_ylabel("decoder layer", fontsize=12)
    ax.tick_params(colors="#666666")
    for s in ax.spines.values():
        s.set_visible(False)

    ax.add_patch(plt.Rectangle((0, lo - 0.5), len(alphas), hi - lo + 1, fill=False,
                               edgecolor=GREEN, linestyle="--", linewidth=2.2))
    ax.text(0.15, hi + 1.1, f"sweet spot  L{lo}–{hi}", color=GREEN,
            fontsize=12, fontweight="bold")

    cb = fig.colorbar(mesh, ax=ax, pad=0.02)
    cb.set_label(r"nats  (suppress $\leftarrow$ 0 $\rightarrow$ boost)", fontsize=11)
    cb.ax.tick_params(labelsize=10, colors="#666666")
    cb.outline.set_visible(False)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = HERE / f"results/F2_layer_alpha_repro.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"saved {out}")
    print(f"sweet spot: L{lo}-{hi}; |Delta| max = {vmax:.1f} nats")


if __name__ == "__main__":
    main()
