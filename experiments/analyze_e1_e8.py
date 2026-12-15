"""Steering vs first-position logit bias on <tool_call>, Qwen3-4B.

Questions answered (CPU only, from saved results):
  Q1 cost-accuracy: at matched searches/question, which knob is more accurate?
     (tail pool: Fig 2 steering runs vs E8 tail; full PopQA: E1 vs E8 full)
  Q2 selectivity: at matched call rate, which questions get the calls? Uses
     per-question labels on full PopQA (seeds where both methods exist, same
     questions per seed):
       wrong0  = answered wrong by the unsteered model (alpha = beta = 0 run)
       helpful = wrong0 and answered correctly at the max-beta point (search
                 forced on ~all questions), i.e. a search would have fixed it
       tail / mid / head = popularity deciles 0-4 / 5-7 / 8-9
  Q3 overlap: do the two knobs call the same questions (Jaccard, and how well
     each question's first-token gap predicts each knob's calls, AUC)?
Writes results/E1_E8_compare.{png,json} and prints a summary.
"""
import json
import pathlib
import random
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
R = HERE / "results"
STEER_C, BIAS_C = "#0072B2", "#D55E00"
GROUPS = {"tail": range(0, 5), "mid": range(5, 8), "head": range(8, 10)}


def load(name):
    return json.loads((R / name).read_text())


def curve(runs):
    """Seed-mean (cost, acc, call_rate) per grid position (betas differ by seed)."""
    keyed = [list(r["results"].values()) for r in runs]
    n = min(len(k) for k in keyed)
    pts = []
    for j in range(n):
        rows = [k[j] for k in keyed]
        pts.append(tuple(statistics.mean(x[m] for x in rows)
                         for m in ("searches_per_q", "acc", "call_rate")))
    return pts


def interp(pts, x, xi=0, yi=1):
    pts = sorted(pts, key=lambda p: p[xi])
    for a, b in zip(pts, pts[1:]):
        if a[xi] <= x <= b[xi] and b[xi] > a[xi]:
            return a[yi] + (b[yi] - a[yi]) * (x - a[xi]) / (b[xi] - a[xi])
    return None


def auc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def selectivity_points(seeds, e1, e8):
    """Per operating point: call rate and who gets called, pooled over seeds."""
    labels = {}
    for s in seeds:
        base = e1[s]["results"]["0.0"]["records"]
        forced = list(e8[s]["results"].values())[-1]["records"]
        for b, f in zip(base, forced):
            labels[(s, b["i"])] = {"wrong0": not b["correct"],
                                   "helpful": (not b["correct"]) and f["correct"]
                                   and f["searches"] > 0,
                                   "decile": b["decile"]}
    out = {"steer": [], "bias": []}
    for method, runs in (("steer", e1), ("bias", e8)):
        n_pts = min(len(runs[s]["results"]) for s in seeds)
        for j in range(1, n_pts):  # skip the shared unsteered point
            called, pts_meta = [], []
            for s in seeds:
                key, res = list(runs[s]["results"].items())[j]
                pts_meta.append(key)
                called += [((s, r["i"]), r["searches"] > 0) for r in res["records"]]
            n = len(called)
            c = [k for k, v in called if v]
            row = {"point": pts_meta, "call_rate": len(c) / n}
            for lab in ("wrong0", "helpful"):
                base_rate = sum(labels[k][lab] for k, _ in called) / n
                row[f"P({lab}|called)"] = (sum(labels[k][lab] for k in c) / len(c)) if c else None
                row[f"base_{lab}"] = base_rate
            for g, ds in GROUPS.items():
                grp = [(k, v) for k, v in called if labels[k]["decile"] in ds]
                row[f"rate_{g}"] = sum(v for _, v in grp) / len(grp)
                # within-stratum need enrichment: P(wrong0|called) - P(wrong0) inside the group
                gc = [k for k, v in grp if v]
                row[f"enrich_{g}"] = (sum(labels[k]["wrong0"] for k in gc) / len(gc)
                                      - sum(labels[k]["wrong0"] for k, _ in grp) / len(grp)
                                      ) if len(gc) >= 5 else None
            row["_called"] = set(c)
            out[method].append(row)
    return out, labels


def main():
    # ---------- Q1: cost-accuracy ----------
    tail_steer = curve([load(f"fig1_right_neutral_seed{s}.json") for s in (0, 1, 2)])
    tail_bias = curve([load(f"fig1_right_neutral_seed{s}_bias.json") for s in (0, 1, 2)])
    e1 = {s: load(f"fig1_right_neutral_seed{s}_full.json") for s in (0, 1, 2)}
    e8 = {s: load(f"fig1_right_neutral_seed{s}_full_bias.json") for s in (0, 1)}
    full_steer_all = curve([e1[s] for s in (0, 1, 2)])
    paired = (0, 1)
    full_steer = curve([e1[s] for s in paired])
    full_bias = curve([e8[s] for s in paired])

    q1 = {}
    print("Q1  accuracy at matched searches/question (steer - bias)")
    for name, st, bi in (("tail", tail_steer, tail_bias), ("full", full_steer, full_bias)):
        rows = []
        for x in (0.2, 0.4, 0.6, 0.8, 1.0):
            a, b = interp(st, x), interp(bi, x)
            if a is not None and b is not None:
                rows.append({"cost": x, "steer": a, "bias": b, "diff": a - b})
                print(f"  {name:4s} cost={x:.1f}  steer={a:.3f}  bias={b:.3f}  diff={a - b:+.3f}")
        q1[name] = {"steer": st, "bias": bi, "matched": rows}
    q1["full_steer_3seeds"] = full_steer_all

    # ---------- Q2: selectivity (full PopQA, paired seeds) ----------
    sel, labels = selectivity_points(paired, e1, e8)
    n = len(labels)
    print(f"\nQ2  who gets called (full PopQA, seeds {paired}, n={n}); "
          f"base P(wrong0)={sum(l['wrong0'] for l in labels.values()) / n:.2f}, "
          f"P(helpful)={sum(l['helpful'] for l in labels.values()) / n:.2f}")
    hdr = f"  {'method':6s} {'point':>14s} {'call':>5s} {'P(wrong0|c)':>11s} {'P(help|c)':>9s} " \
          f"{'tail':>5s} {'mid':>5s} {'head':>5s} {'enr_tail':>8s} {'enr_mid':>7s} {'enr_head':>8s}"
    print(hdr)
    fmt = lambda v: "   -" if v is None else f"{v:+.2f}"
    for m in ("steer", "bias"):
        for r in sel[m]:
            if r["call_rate"] < 0.02:  # too few calls to say who gets them
                continue
            print(f"  {m:6s} {'/'.join(r['point']):>14s} {r['call_rate']:5.2f} "
                  f"{r['P(wrong0|called)']:11.2f} {r['P(helpful|called)']:9.2f} "
                  f"{r['rate_tail']:5.2f} {r['rate_mid']:5.2f} {r['rate_head']:5.2f} "
                  f"{fmt(r['enrich_tail']):>8s} {fmt(r['enrich_mid']):>7s} {fmt(r['enrich_head']):>8s}")

    def at(method, metric, rate):
        pts = [(r["call_rate"], r[metric]) for r in sel[method] if r[metric] is not None]
        return interp(pts, rate)

    print("\n  matched call rate (interpolated):")
    q2_matched = []
    for rate in (0.3, 0.5, 0.7, 0.9):
        row = {"call_rate": rate}
        for metric in ("P(wrong0|called)", "P(helpful|called)", "rate_tail", "rate_head"):
            row[metric] = {m: at(m, metric, rate) for m in ("steer", "bias")}
        q2_matched.append(row)
        s, b = row["P(wrong0|called)"]["steer"], row["P(wrong0|called)"]["bias"]
        hs, hb = row["rate_head"]["steer"], row["rate_head"]["bias"]
        if None not in (s, b, hs, hb):
            print(f"  rate={rate:.1f}  P(wrong0|called) steer={s:.3f} bias={b:.3f} | "
                  f"head call rate steer={hs:.2f} bias={hb:.2f}")

    # ---------- Q3: overlap ----------
    print("\nQ3  overlap of called sets at the closest call rates")
    gaps = {(s, i): g for s in paired for i, g in enumerate(e8[s]["first_token_gaps"])}
    keys = list(labels)
    q3 = []
    for rs in sel["steer"]:
        rb = min(sel["bias"], key=lambda r: abs(r["call_rate"] - rs["call_rate"]))
        if rs["call_rate"] < 0.1:
            continue
        a, b = rs["_called"], rb["_called"]
        jac = len(a & b) / len(a | b)
        # expected Jaccard if the two sets were independent at these rates
        pa, pb = len(a) / n, len(b) / n
        jac_ind = pa * pb / (pa + pb - pa * pb)
        auc_s = auc([-gaps[k] for k in keys], [k in a for k in keys])
        auc_b = auc([-gaps[k] for k in keys], [k in b for k in keys])
        q3.append({"steer": rs["point"], "steer_rate": rs["call_rate"], "bias": rb["point"],
                   "bias_rate": rb["call_rate"], "jaccard": jac, "jaccard_if_independent": jac_ind,
                   "auc_gap_steer": auc_s, "auc_gap_bias": auc_b})
        print(f"  steer {'/'.join(rs['point'])} ({rs['call_rate']:.2f}) vs bias "
              f"{'/'.join(rb['point'])} ({rb['call_rate']:.2f}): Jaccard={jac:.2f} "
              f"(independent {jac_ind:.2f}); AUC(-gap -> called) steer={auc_s:.2f} bias={auc_b:.2f}")

    # ---------- figure ----------
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (title, st, bi) in zip(axes[:2], (("PopQA tail 10% (3 seeds)", tail_steer, tail_bias),
                                              ("PopQA full (seeds 0-1)", full_steer, full_bias))):
        for pts, c, lab in ((st, STEER_C, "steering (α)"), (bi, BIAS_C, "logit bias (β)")):
            xs, ys, _ = zip(*sorted(pts))
            ax.plot(xs, ys, "o-", color=c, label=lab, lw=2, ms=5)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("searches / question")
        ax.set_ylabel("accuracy")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    ax = axes[2]
    for m, c, lab in (("steer", STEER_C, "steering"), ("bias", BIAS_C, "logit bias")):
        pts = sorted((r["call_rate"], r["P(wrong0|called)"]) for r in sel[m]
                     if r["call_rate"] >= 0.02)
        ax.plot(*zip(*pts), "o-", color=c, label=lab, lw=2, ms=5)
    base = sum(l["wrong0"] for l in labels.values()) / n
    ax.axhline(base, color="#888", ls="--", lw=1, label="all questions")
    ax.set_title("calls on questions the base model gets wrong", fontsize=10)
    ax.set_xlabel("call rate")
    ax.set_ylabel("P(base wrong | called)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(R / "E1_E8_compare.png", dpi=200)
    for m in sel.values():
        for r in m:
            r.pop("_called")
    (R / "E1_E8_compare.json").write_text(json.dumps(
        {"q1": q1, "q2_points": sel, "q2_matched": q2_matched, "q3": q3}, indent=1))
    print(f"\nsaved {R / 'E1_E8_compare.png'} and .json")


if __name__ == "__main__":
    random.seed(0)
    main()
