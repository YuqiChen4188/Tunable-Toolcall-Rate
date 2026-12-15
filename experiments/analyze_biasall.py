"""Positive logit bias at every position ("biasall") vs steering and
first-position bias. Qwen3-4B / 8B / 30B and Gemma-4, GSM8K (calc) and HotpotQA,
seeds 0-2. (gpt-oss is left out: its bias already acts at every routing position.)

Question: can an all-position bias imitate steering (calls placed after some text,
selective follow-up searches), or does it break the call format?
Per setting (pooled over seeds): call rate, calls/question, accuracy, malformed
rate, share of calls made at the very start of the turn (first_call_at_start), and
for HotpotQA the follow-up behaviour (analyze_hotpot.behaviour). Then accuracy at
matched cost (call rate for GSM8K, searches/question for HotpotQA): steering minus
biasall and first-position bias minus biasall, per-seed interpolation, paired
bootstrap over questions. Writes results/biasall_compare.json.
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from analyze_dense import compare
from analyze_hotpot import behaviour, items_for

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
R = HERE / "results" / "mmagent"
MODELS = ["qwen3-4b", "qwen3-8b", "qwen3-30b", "gemma4"]


def load(model, env, knob, seed):
    res = {}
    for suffix in ("", "_hi"):  # seed-0 pilots of Qwen3-4B/8B: beta 0-6 run plus the 8-32 extension
        f = R / f"{model}_{env}_{knob}_seed{seed}{suffix}.json"
        if f.exists():
            d = json.loads(f.read_text())
            res.update(d["results"])
    return {float(k): v for k, v in sorted(res.items(), key=lambda kv: float(kv[0])) if float(k) >= 0}


def seeds_of(model, env, knob):
    out = [load(model, env, knob, s) for s in (0, 1, 2)]
    return [s for s in out if s]


def mats(seeds, env):
    return [(np.array([[(r["calls"] if env == "hotpot" else r["calls"] > 0) for r in v["records"]] for v in s.values()], float),
             np.array([[r["correct"] for r in v["records"]] for v in s.values()], float)) for s in seeds]


def at_start(recs):
    called = [r for r in recs if r["calls"] > 0]
    return float(np.mean([r["first_call_at_start"] for r in called])) if called else float("nan")


def main():
    out = {}
    for m in MODELS:
        for env in ("calc", "hotpot"):
            ba = seeds_of(m, env, "biasall")
            if not ba:
                continue
            betas = sorted(set.intersection(*[set(s) for s in ba]))
            print(f"\n===== {m} {env}: all-position positive bias, {len(ba)} seed(s)")
            rows = {}
            for b in betas:
                vs = [s[b] for s in ba]
                row = {k: float(np.mean([v[k] for v in vs])) for k in ("call_rate", "calls_per_q", "acc", "malformed_rate")}
                row["call_at_start"] = float(np.nanmean([at_start(v["records"]) for v in vs]))
                if env == "hotpot":
                    beh = [behaviour(v["records"], items_for(si)) for si, v in enumerate(vs)]
                    row.update({k: float(np.nanmean([x[k] for x in beh])) for k in beh[0]})
                rows[b] = row
                extra = (f" | P(again|complete) {row['p_more|complete']:.2f}  P(again|incomplete) {row['p_more|incomplete']:.2f}"
                         if env == "hotpot" else "")
                print(f"  beta {b:+5.1f}: call rate {row['call_rate']:.2f}  calls/q {row['calls_per_q']:.2f}  acc {row['acc']:.3f}  "
                      f"malformed {row['malformed_rate']:.2f}  calls at turn start {row['call_at_start']:.2f}{extra}")
            ref = {}
            for name in ("steer", "bias"):
                sd = seeds_of(m, env, name)
                ks = sorted(set.intersection(*[set(s) for s in sd]))
                ref[name] = {k: {"call_rate": float(np.mean([s[k]["call_rate"] for s in sd])),
                                 "calls_per_q": float(np.mean([s[k]["calls_per_q"] for s in sd])),
                                 "call_at_start": float(np.nanmean([at_start(s[k]["records"]) for s in sd]))} for k in ks}
                print(f"  ({name}: call rate / calls at turn start " + " ".join(
                    f"{k:+g}:{v['call_rate']:.2f}/{v['call_at_start']:.2f}" for k, v in ref[name].items()) + ")")
            cmp_ = {}
            grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9] if env == "calc" else [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
            for name in ("steer", "bias"):
                sd = seeds_of(m, env, name)
                if len(sd) != len(ba):
                    sd = sd[:len(ba)]
                for c in grid:
                    r = compare(mats(sd, env), mats(ba, env), c)
                    if r:
                        cmp_.setdefault(f"{name}-biasall", {})[c] = r
            for name, cells in cmp_.items():
                print(f"  {name:13s} acc diff at {'call rate' if env == 'calc' else 'searches/q'} " + "  ".join(
                    f"{c:g}: {r[0]:+.3f}{'*' if r[1] > 0 or r[2] < 0 else ' '}" for c, r in cells.items()))
            out[f"{m}/{env}"] = {"n_seeds": len(ba), "points": rows, "reference": ref, "matched": cmp_}
    (HERE / "results" / "biasall_compare.json").write_text(json.dumps(out, indent=1))
    print("\n* = 95% CI excludes 0;  saved results/biasall_compare.json")


if __name__ == "__main__":
    main()
