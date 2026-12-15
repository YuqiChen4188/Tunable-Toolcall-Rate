"""Compare tool-call knobs on Qwen3-4B (CPU only, from saved results).

Knobs: steering at every position (paper setting), steering only at the last
prompt position of each turn ("last"), steering only on prompt prefills
("prefill"), and a first-position logit bias on <tool_call>.
  PopQA full (live search; seeds 0-1 shared by all knobs)
  GSM8K / BBH (local calculator / python; seed 0)
For each operating point: call rate, searches (calls) per called question,
accuracy, accuracy on called / direct questions, the change in direct-answer
accuracy versus the same questions unsteered (answer damage), and P(base wrong |
called). Writes results/knobs_compare.{png,json}.
"""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
R = HERE / "results"
KNOBS = {  # label: (color, popqa file pattern, local file pattern)
    "steer (all positions)": ("#0072B2", "fig1_right_neutral_seed{s}_full.json", "fig8_{e}_steer_seed0.json"),
    "steer (last prompt pos.)": ("#009E73", "fig1_right_neutral_seed{s}_full_scopelast.json",
                                 "fig8_{e}_steer_scopelast_seed0.json"),
    "steer (prompt prefill)": ("#CC79A7", "fig1_right_neutral_seed{s}_full_scopeprefill.json", None),
    "logit bias (first pos.)": ("#D55E00", "fig1_right_neutral_seed{s}_full_bias.json", "fig8_{e}_bias_seed0.json"),
}


def points(runs, calls_key):
    """Pool records over runs (same questions per run index); one row per grid position."""
    base = [list(r["results"].values())[[float(k) for k in r["results"]].index(0.0)]["records"]
            for r in runs]
    n_pts = min(len(r["results"]) for r in runs)
    rows = []
    for j in range(n_pts):
        recs = [(rec, b) for r, bb in zip(runs, base)
                for rec, b in zip(list(r["results"].values())[j]["records"], bb)]
        keys = [list(r["results"])[j] for r in runs]
        called = [(x, b) for x, b in recs if x[calls_key] > 0]
        direct = [(x, b) for x, b in recs if x[calls_key] == 0]
        mean = lambda xs: sum(xs) / len(xs) if xs else None
        rows.append({
            "point": keys,
            "call_rate": len(called) / len(recs),
            "cost": mean([x[calls_key] for x, _ in recs]),
            "calls_per_called": mean([x[calls_key] for x, _ in called]),
            "acc": mean([x["correct"] for x, _ in recs]),
            "acc_called": mean([x["correct"] for x, _ in called]),
            "acc_direct": mean([x["correct"] for x, _ in direct]),
            # same direct questions, unsteered: negative = steering damaged plain answers
            "direct_damage": (mean([x["correct"] for x, _ in direct]) -
                              mean([b["correct"] for _, b in direct])) if len(direct) >= 20 else None,
            "P(base_wrong|called)": mean([not b["correct"] for _, b in called]) if len(called) >= 10 else None,
        })
    return sorted(rows, key=lambda r: r["call_rate"])


def show(title, table):
    print(f"\n== {title}")
    print(f"  {'knob':26s} {'point':>12s} {'call':>5s} {'cost':>5s} {'c/called':>8s} {'acc':>6s} "
          f"{'acc|call':>8s} {'acc|dir':>7s} {'dir.dmg':>7s} {'Pwrong|c':>8s}")
    f = lambda v, w=6, d=3: f"{v:{w}.{d}f}" if v is not None else " " * (w - 1) + "-"
    for knob, rows in table.items():
        for r in rows:
            print(f"  {knob:26s} {'/'.join(str(p) for p in r['point'])[:12]:>12s} {r['call_rate']:5.2f} "
                  f"{r['cost']:5.2f} {f(r['calls_per_called'], 8, 2)} {r['acc']:6.3f} "
                  f"{f(r['acc_called'], 8)} {f(r['acc_direct'], 7)} {f(r['direct_damage'], 7)} "
                  f"{f(r['P(base_wrong|called)'], 8, 2)}")


def main():
    out = {}
    popqa = {}
    for knob, (_, pat, _) in KNOBS.items():
        runs = [json.loads((R / pat.format(s=s)).read_text()) for s in (0, 1)]
        popqa[knob] = points(runs, "searches")
    show("PopQA full (live search, seeds 0-1, n=400)", popqa)
    out["popqa"] = popqa
    local = {}
    for env in ("calc", "python"):
        local[env] = {}
        for knob, (_, _, pat) in KNOBS.items():
            if pat:
                local[env][knob] = points([json.loads((R / pat.format(e=env)).read_text())], "calls")
        show(f"{'GSM8K' if env == 'calc' else 'BBH'} (local {env}, seed 0, n=200)", local[env])
    out["local"] = local

    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    panels = [(axes[0], popqa, "cost", "PopQA full: searches / question", "accuracy"),
              (axes[1], popqa, "call_rate", "PopQA full: call rate", "P(base wrong | called)"),
              (axes[2], local["calc"], "call_rate", "GSM8K: call rate", "accuracy"),
              (axes[3], local["python"], "call_rate", "BBH: call rate", "accuracy")]
    for ax, table, x, xl, yl in panels:
        ykey = "P(base_wrong|called)" if yl.startswith("P(") else "acc"
        for knob, rows in table.items():
            pts = sorted((r[x], r[ykey]) for r in rows if r[ykey] is not None)
            if pts:
                ax.plot(*zip(*pts), "o-", color=KNOBS[knob][0], label=knob, lw=1.8, ms=4)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(R / "knobs_compare.png", dpi=200)
    (R / "knobs_compare.json").write_text(json.dumps(out, indent=1))
    print(f"\nsaved {R / 'knobs_compare.png'} and .json")


if __name__ == "__main__":
    main()
