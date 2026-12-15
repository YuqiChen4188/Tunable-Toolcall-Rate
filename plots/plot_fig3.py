"""Plot Fig 3 replacement: norm-matched suppression strength |Delta log P| at
alpha=-2 for v_menu vs each held-out tool's own vector. Horizontal grouped bars,
no title (captioned in the paper). Outputs PDF + PNG."""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root

ORDER = ["translate", "get_weather", "unit_converter", "send_email",
         "run_sql", "stock_price"]
LABEL = {"translate": "translate", "get_weather": "get weather",
         "unit_converter": "unit converter", "send_email": "send email",
         "run_sql": "run sql", "stock_price": "stock price"}
C_MENU, C_OWN = "#009E73", "#595959"


def main():
    menu, own = [], []
    for tool in ORDER:
        d = json.loads((HERE / f"results/fig3_{tool}.json").read_text())
        menu.append(abs(d["menu_delta_-2"]))
        own.append(abs(d["own_delta_-2"]))

    y = np.arange(len(ORDER))
    h = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.barh(y - h / 2, menu, height=h, color=C_MENU,
            label=r"$v_{\mathrm{menu}}$ (from the 3-tool menu)")
    ax.barh(y + h / 2, own, height=h, color=C_OWN,
            label=r"$v_{\mathrm{own}}$ (tool's own vector)")
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[t] for t in ORDER], fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel(r"suppression strength  $|\Delta \log P|$ at $\alpha=-2$  (nats)",
                  fontsize=11)
    ax.tick_params(colors="#666666", labelsize=10)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.grid(axis="x", alpha=0.3, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 30)
    fig.legend(fontsize=10, frameon=False, loc="upper center", ncol=2,
               bbox_to_anchor=(0.56, 1.02))

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("pdf", "png"):
        out = HERE / f"results/F3_held_out_tools_repro.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"saved {out}")


if __name__ == "__main__":
    main()
