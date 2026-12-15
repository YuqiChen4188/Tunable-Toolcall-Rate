"""Suppression frontiers, steering vs token ban (and first-position bias).

Instead of comparing single settings (e.g. alpha=-2 vs beta=-100), compare each
knob's whole suppression curve. For every model and task, the operating points with
alpha <= 0 (steering) or beta <= 0 (ban, bias) give (call rate, accuracy) pairs.
  1. matched call rate: accuracy interpolated along each curve at target call
     rates c below the unsteered rate; steering - ban with paired bootstrap 95% CIs
     (B = 2000 resamples of (seed, question) units)
  2. best setting under a call-rate cap: each knob picks the setting with the best
     accuracy among those whose call rate <= cap on a validation half, scored on the
     other half (500 random splits), so neither knob gets a post-hoc selection bonus
Data: results/mmagent/<model>_<env>_{steer,ban,bias}_seed{0,1,2}.json (tail PopQA,
GSM8K, BBH). Writes results/suppression_compare.json.
"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
R = HERE / "results"
RNG = np.random.default_rng(0)
B = 2000
MODELS = ["qwen3-4b", "qwen3-8b", "qwen3-30b", "gemma4", "gptoss"]
ENVS = {"gsm8k": "calc", "bbh": "python", "popqa": "search"}
TARGETS = (0.10, 0.05, 0.02)
CAPS = (0.10, 0.05, 0.02)


def load(model, env, knob):
    """values (<= 0), correct [n_v, n_units], called [n_v, n_units]."""
    runs = []
    for s in (0, 1, 2):
        f = R / f"mmagent/{model}_{env}_{knob}_seed{s}.json"
        if not f.exists():
            return None
        d = json.loads(f.read_text())
        if d.get("partial"):
            return None
        runs.append({float(k): v["records"] for k, v in d["results"].items()})
    if knob == "bias":  # betas are calibrated per seed; only 0 and -20 are shared and <= 0
        keys = [k for k in (0.0, -20.0) if all(k in r for r in runs)]
    else:
        keys = sorted((k for k in set.intersection(*(set(r) for r in runs)) if k <= 0), reverse=True)
    corr = np.array([[x["correct"] for r in runs for x in r[k]] for k in keys], float)
    call = np.array([[x["calls"] > 0 for r in runs for x in r[k]] for k in keys], float)
    return keys, corr, call


def acc_at_rate(call_rates, accs, c):
    """Accuracy at call rate c, interpolating along the curve ordered by call rate."""
    o = np.argsort(call_rates)
    r, a = call_rates[o], accs[o]
    if c < r[0] - 1e-9 or c > r[-1] + 1e-9:
        return np.nan
    return float(np.interp(c, r, a))


def matched(st, bn, c):
    n = st[1].shape[1]
    vals = []
    for _ in range(B):
        idx = RNG.integers(0, n, n)
        d = (acc_at_rate(st[2][:, idx].mean(1), st[1][:, idx].mean(1), c)
             - acc_at_rate(bn[2][:, idx].mean(1), bn[1][:, idx].mean(1), c))
        if not np.isnan(d):
            vals.append(d)
    if len(vals) < B * 0.8:
        return None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(np.mean(vals)), float(lo), float(hi)


def best_under_cap(knob, cap, reps=500):
    keys, corr, call = knob
    n = corr.shape[1]
    accs, picks = [], []
    for _ in range(reps):
        perm = RNG.permutation(n)
        val, test = perm[: n // 2], perm[n // 2:]
        ok = [i for i in range(len(keys)) if call[i, val].mean() <= cap]
        if not ok:
            return None
        i = max(ok, key=lambda j: corr[j, val].mean())
        accs.append(corr[i, test].mean())
        picks.append(keys[i])
    vals, counts = np.unique(picks, return_counts=True)
    return float(np.mean(accs)), float(vals[np.argmax(counts)])


def main():
    out = {}
    print("steering - token ban, accuracy at matched call rate (95% CI; * excludes 0); base = unsteered")
    for m in MODELS:
        for task, env in ENVS.items():
            st, bn, bi = load(m, env, "steer"), load(m, env, "ban"), load(m, env, "bias")
            if st is None or bn is None:
                continue
            base_rate, base_acc = st[2][st[0].index(0.0)].mean(), st[1][st[0].index(0.0)].mean()
            row = {"base": (float(base_rate), float(base_acc)), "matched": {}, "cap": {}}
            parts = []
            for c in TARGETS:
                if c >= base_rate:
                    continue
                r = matched(st, bn, c)
                row["matched"][c] = r
                if r:
                    parts.append(f"c={c}: {r[0]:+.3f} [{r[1]:+.3f},{r[2]:+.3f}]{' *' if r[1] > 0 or r[2] < 0 else ''}")
            for cap in CAPS:
                if cap >= base_rate:
                    continue
                s, b = best_under_cap(st, cap), best_under_cap(bn, cap)
                fb = best_under_cap(bi, cap) if bi else None
                row["cap"][cap] = {"steer": s, "ban": b, "bias": fb}
            out[f"{m}/{task}"] = row
            print(f"  {m:9s} {task:6s} base call={base_rate:.2f} acc={base_acc:.3f} | " + ("  ".join(parts) or "(base call rate too low)"))
    print("\nbest setting under a call-rate cap, chosen on a validation half (test accuracy; most-picked value)")
    for k, row in out.items():
        if not row["cap"]:
            continue
        fmt = lambda x: "  infeasible " if x is None else f"{x[0]:.3f} ({x[1]:+g})"
        print(f"  {k:16s} " + "  ".join(
            f"cap {cap}: steer {fmt(v['steer'])} ban {fmt(v['ban'])} bias {fmt(v['bias'])}" for cap, v in row["cap"].items()))
    (R / "suppression_compare.json").write_text(json.dumps(out, indent=1, default=str))
    print(f"\nsaved {R / 'suppression_compare.json'}")


if __name__ == "__main__":
    main()
