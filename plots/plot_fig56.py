"""Plot Fig 5 (five-panel per-model alpha sweep) and Fig 6 (steering-layer
relative depth lollipop). No titles beyond panel names. Outputs PDF + PNG."""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root

MODELS = [  # (results file or None->use fig4 3-tool data, display name, color)
    ("mm_qwen3-4b", "Qwen3-4B", "#0072B2"),
    ("mm_qwen3-8b", "Qwen3-8B$^{*}$", "#56B4E9"),
    ("mm_qwen3-30b", "Qwen3-30B-A3B", "#009E73"),
    ("mm_gemma4", "Gemma-4-E4B", "#E69F00"),
    ("mm_gptoss", "gpt-oss-20b$^{*}$", "#CC79A7"),
]


def load(key):
    f = HERE / f"results/{key}.json"
    if not f.exists():
        return None
    return json.loads(f.read_text())


def fig5():
    # 2x3 grid (5 model panels + legend in the empty slot) so each panel stays
    # readable at \textwidth in the paper
    TOOLS = [("search", "#0072B2", "o"), ("calculator", "#009E73", "s"),
             ("python", "#C28200", "^")]
    fig, axgrid = plt.subplots(2, 3, figsize=(11, 6.4), sharey=True, sharex=True)
    axes = axgrid.ravel()
    for ax, (key, name, _color) in zip(axes, MODELS):
        d = load(key)
        if d is None or "tool_rates" not in d:
            ax.set_title(f"{name} (missing)", fontsize=13)
            continue
        xs = sorted(float(k) for k in d["call_rate"])
        total = [d["call_rate"][f"{a:g}" if f"{a:g}" in d["call_rate"] else str(a)] for a in xs]
        ax.plot(xs, total, "--", color="#888888", linewidth=1.6, label="any tool")
        for tool, c, mark in TOOLS:
            ys = []
            for a in xs:
                k = f"{a:g}" if f"{a:g}" in d["tool_rates"] else str(a)
                ys.append(d["tool_rates"][k].get(tool, 0.0))
            ax.plot(xs, ys, mark + "-", color=c, linewidth=2.2, markersize=7,
                    markeredgecolor="white", markeredgewidth=0.8, label=tool)
        ax.set_title(name, fontsize=13)
        ax.grid(alpha=0.25, linewidth=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=11)
    axes[2].tick_params(labelbottom=True)  # empty slot below, needs own ticks
    for ax in axes[2:5]:
        ax.set_xlabel(r"$\alpha$", fontsize=13)
    for ax in axgrid[:, 0]:
        ax.set_ylabel("tool-call rate", fontsize=13)
    axes[0].set_ylim(-0.04, 1.04)
    # legend fills the unused sixth slot
    axes[5].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[5].legend(handles, labels, loc="center", frameon=False, fontsize=14,
                   handlelength=2.4, labelspacing=0.9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = HERE / f"results/F5_models_repro.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"saved {out}")


def fig6():
    rows = [(name, color, load(key)) for key, name, color in MODELS]
    rows = [(n, c, d) for n, c, d in rows if d is not None]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axvspan(0.6, 0.9, color="#009E73", alpha=0.08, zorder=0)
    for i, (name, color, d) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([0, d["depth"]], [y, y], color=color, linewidth=3, alpha=0.55,
                solid_capstyle="round")
        ax.plot([d["depth"]], [y], "o", color=color, markersize=13,
                markeredgecolor="white", markeredgewidth=1)
        ax.text(d["depth"] + 0.03, y, f"L{d['layer']}/{d['n_layers']} = "
                f"{d['depth']:.2f}", va="center", fontsize=10, color="#444444")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0].replace("$^{*}$", "") for r in rows][::-1], fontsize=11)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("steering layer depth  (layer index / total layers)", fontsize=11)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(colors="#666666", labelsize=10)
    ax.grid(axis="x", alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = HERE / f"results/F6_depth_repro.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"saved {out}")


if __name__ == "__main__":
    fig5()
    fig6()
