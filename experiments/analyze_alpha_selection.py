"""How should alpha be chosen in practice?  CPU only.

1. Within-task selection: pool (seed, question) units of one task, draw a
   validation set of k units (k = 25, 50, 100), pick the alpha with the highest
   validation accuracy (ties -> fewer calls), and score it on the remaining units
   against the best alpha chosen with hindsight on those same units. Reported:
   mean regret (accuracy points) and how often the hindsight-best alpha is picked,
   over 500 random splits.
2. Call-budget calibration: find the alpha that reaches a target call
   rate c* (0.25 / 0.5 / 0.75) by interpolating the call-rate curve
     (a) on a 50-question validation half of the same task, applied to the other
         half (within-task), and
     (b) on PopQA, applied unchanged to GSM8K and BBH (cross-task transfer);
   reported as the absolute error |achieved call rate - c*|.
Data: steering runs with per-question records, 3 seeds (results/mmagent/ for all
models; Qwen3-4B PopQA uses the full-pool E1 runs, the only Qwen3-4B steering runs
with per-question records). Writes results/alpha_selection.json.
"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
R = HERE / "results"
RNG = np.random.default_rng(0)
MODELS = ["qwen3-4b", "qwen3-8b", "qwen3-30b", "gemma4", "gptoss"]
TASKS = {"popqa": "search", "gsm8k": "calc", "bbh": "python"}


def load(model, task):
    """alphas (sorted), correct [n_alpha, n_units], called [n_alpha, n_units]."""
    runs = []
    for s in (0, 1, 2):
        if model == "qwen3-4b" and task == "popqa":
            d = json.loads((R / f"fig1_right_neutral_seed{s}_full.json").read_text())["results"]
            runs.append({float(a): [(x["correct"], x["searches"] > 0) for x in v["records"]] for a, v in d.items()})
        else:
            d = json.loads((R / f"mmagent/{model}_{TASKS[task]}_steer_seed{s}.json").read_text())
            if d.get("partial"):
                return None
            runs.append({float(a): [(x["correct"], x["calls"] > 0) for x in v["records"]] for a, v in d["results"].items()})
    alphas = sorted(set.intersection(*(set(r) for r in runs)))
    corr = np.array([[c for r in runs for c, _ in r[a]] for a in alphas], float)
    call = np.array([[k for r in runs for _, k in r[a]] for a in alphas], float)
    return np.array(alphas), corr, call


def selection(alphas, corr, call, k, reps=500):
    n = corr.shape[1]
    regrets, hits = [], []
    for _ in range(reps):
        perm = RNG.permutation(n)
        val, test = perm[:k], perm[k:]
        va, vc = corr[:, val].mean(1), call[:, val].mean(1)
        pick = max(range(len(alphas)), key=lambda i: (va[i], -vc[i]))
        ta = corr[:, test].mean(1)
        regrets.append(ta.max() - ta[pick])
        hits.append(float(np.isclose(ta[pick], ta.max())))
    return float(np.mean(regrets)), float(np.percentile(regrets, 90)), float(np.mean(hits))


def alpha_for_rate(alphas, rates, target):
    """Smallest alpha where the (monotone-ized) call-rate curve reaches target."""
    mono = np.maximum.accumulate(rates)
    if target <= mono[0]:
        return float(alphas[0])
    if target > mono[-1]:
        return float(alphas[-1])
    i = int(np.argmax(mono >= target))
    a0, a1, r0, r1 = alphas[i - 1], alphas[i], mono[i - 1], mono[i]
    return float(a0 + (a1 - a0) * (target - r0) / (r1 - r0)) if r1 > r0 else float(a1)


def rate_at(alphas, rates, a):
    return float(np.interp(a, alphas, rates))


def main():
    out = {"selection": {}, "calibration_within": {}, "calibration_cross": {}}
    print("1. Within-task alpha selection by validation accuracy (500 random splits)")
    print(f"   {'model':10s} {'task':6s} {'n':>4s} | " + "  ".join(f"k={k}: regret (p90) hit" for k in (25, 50, 100)))
    data = {}
    for m in MODELS:
        for t in TASKS:
            d = load(m, t)
            if d is None:
                continue
            data[(m, t)] = d
            alphas, corr, call = d
            row = {k: selection(alphas, corr, call, k) for k in (25, 50, 100)}
            out["selection"][f"{m}/{t}"] = row
            print(f"   {m:10s} {t:6s} {corr.shape[1]:4d} | " + "  ".join(
                f"k={k}: {r[0]*100:4.1f} ({r[1]*100:4.1f}) {r[2]:.2f}" for k, r in row.items()))

    targets = (0.25, 0.5, 0.75)
    print("\n2a. Call-budget calibration within a task (50-unit validation half -> rest): |achieved - target|")
    for (m, t), (alphas, corr, call) in data.items():
        errs = {c: [] for c in targets}
        n = call.shape[1]
        for _ in range(200):
            perm = RNG.permutation(n)
            val, test = perm[:50], perm[50:]
            for c in targets:
                a = alpha_for_rate(alphas, call[:, val].mean(1), c)
                errs[c].append(abs(rate_at(alphas, call[:, test].mean(1), a) - c))
        out["calibration_within"][f"{m}/{t}"] = {c: float(np.mean(v)) for c, v in errs.items()}
        print(f"   {m:10s} {t:6s} " + "  ".join(f"c*={c}: {np.mean(v):.3f}" for c, v in errs.items()))

    print("\n2b. Cross-task transfer: alpha calibrated on PopQA, applied to GSM8K / BBH (achieved call rate)")
    for m in MODELS:
        if (m, "popqa") not in data:
            continue
        pa, _, pcall = data[(m, "popqa")]
        row = {}
        for c in targets:
            a = alpha_for_rate(pa, pcall.mean(1), c)
            got = {t: rate_at(data[(m, t)][0], data[(m, t)][2].mean(1), a) for t in ("gsm8k", "bbh") if (m, t) in data}
            row[c] = {"alpha": a, **got}
        out["calibration_cross"][m] = row
        print(f"   {m:10s} " + "  ".join(f"c*={c}: a={r['alpha']:+.2f} -> gsm8k {r.get('gsm8k', float('nan')):.2f}, "
                                       f"bbh {r.get('bbh', float('nan')):.2f}" for c, r in row.items()))
    (R / "alpha_selection.json").write_text(json.dumps(out, indent=1, default=str))
    print(f"\nsaved {R / 'alpha_selection.json'}")


if __name__ == "__main__":
    main()
