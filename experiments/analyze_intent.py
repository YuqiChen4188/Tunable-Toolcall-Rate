"""Analyze the intent probe (results/intent/<model>.json). CPU only.

Directions: v (paper), unembed (call-token unembedding row, norm-matched), rand0-7.
For each model and prompt set (popqa, gsm8k):
  decision  mean change of the call-decision log-odds at alpha = -1 and +1
  per-q     does the per-question push depend on need? partial correlation between
            the per-question change at alpha=+1 and wrong0 (unsteered agent run got it
            wrong), controlling for the question's baseline log-odds (both residualized
            on it); random directions give the null range
  intent    mean change of the verbal "would you need an external tool?" Yes log-odds,
            split by wrong0 / right0
  control   mean |change| of the Yes log-odds on unrelated yes/no questions
Writes results/intent_summary.json and prints a table per model.
"""
import json
import pathlib
import statistics as st

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
R = HERE / "results"
MODELS = ["qwen3-4b", "qwen3-8b", "qwen3-30b", "gemma4", "gptoss"]


def residualize(y, x):
    mx, my = st.mean(x), st.mean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sxx if sxx else 0.0
    return [c - my - b * (a - mx) for a, c in zip(x, y)]


def corr(a, b):
    ma, mb = st.mean(a), st.mean(b)
    va = sum((x - ma) ** 2 for x in a) ** 0.5
    vb = sum((y - mb) ** 2 for y in b) ** 0.5
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb) if va and vb else 0.0


def partial_need(base, steered, wrong):
    """corr(delta, wrong0 | baseline): both residualized on the baseline log-odds."""
    delta = [s - b for s, b in zip(steered, base)]
    w = [float(x) for x in wrong]
    return corr(residualize(delta, base), residualize(w, base))


def mean_delta(base, steered, mask=None):
    pairs = [(s - b) for i, (s, b) in enumerate(zip(steered, base)) if mask is None or mask[i]]
    return st.mean(pairs) if pairs else None


def main():
    out = {}
    for m in MODELS:
        f = R / f"intent/{m}.json"
        if not f.exists():
            print(f"{m}: missing"); continue
        d = json.loads(f.read_text())
        res, labels = d["results"], d["labels"]
        rands = [k for k in res if k.startswith("rand")]
        base = res["v"]["0.0"]
        out[m] = {"cos_v_unembed": d["cos_v_unembed"]}
        print(f"\n===== {m}  (layer {d['layer']}, cos(v, unembed) = {d['cos_v_unembed']:+.3f})")
        for ps in ("popqa", "gsm8k"):
            wrong = labels[ps]
            n = len(wrong)
            dec, inten = f"{ps}/decision", f"{ps}/intent"
            b_dec, b_int = base[dec][:n], base[inten][:n]
            row = {}
            for dname in ["v", "unembed"] + rands:
                r = res[dname]
                row[dname] = {
                    "dec-1": mean_delta(b_dec, r["-1.0"][dec][:n]),
                    "dec+1": mean_delta(b_dec, r["1.0"][dec][:n]),
                    "dec+2": mean_delta(b_dec, r["2.0"][dec][:n]),
                    "need+1": partial_need(b_dec, r["1.0"][dec][:n], wrong),
                    "int-1": mean_delta(b_int, r["-1.0"][inten][:n]),
                    "int+1": mean_delta(b_int, r["1.0"][inten][:n]),
                    "int+1|wrong": mean_delta(b_int, r["1.0"][inten][:n], wrong),
                    "int+1|right": mean_delta(b_int, r["1.0"][inten][:n], [not w for w in wrong]),
                }
            ctrl_b = base["control/yes"]
            for dname in row:
                row[dname]["ctrl|d|+1"] = st.mean(abs(s - b) for s, b in zip(res[dname]["1.0"]["control/yes"], ctrl_b))
                row[dname]["ctrl|d|+2"] = st.mean(abs(s - b) for s, b in zip(res[dname]["2.0"]["control/yes"], ctrl_b))
            out[m][ps] = row
            rng = lambda key: (min(row[k][key] for k in rands), max(row[k][key] for k in rands))
            print(f"  [{ps}] n={n}, wrong0 rate={sum(wrong) / n:.2f}")
            print(f"    {'metric':34s} {'v':>8s} {'unembed':>8s} {'random (min..max of 8)':>24s}")
            for key, lab in [("dec-1", "decision log-odds change, a=-1"), ("dec+1", "decision log-odds change, a=+1"),
                             ("dec+2", "decision log-odds change, a=+2"),
                             ("need+1", "per-q push ~ wrong0 | baseline (r)"),
                             ("int-1", "intent Yes log-odds change, a=-1"), ("int+1", "intent Yes log-odds change, a=+1"),
                             ("int+1|wrong", "  ... on wrong0 questions"), ("int+1|right", "  ... on right0 questions"),
                             ("ctrl|d|+1", "control |change|, a=+1"), ("ctrl|d|+2", "control |change|, a=+2")]:
                v, u = row["v"][key], row["unembed"][key]
                lo, hi = rng(key) if all(row[k][key] is not None for k in rands) else (None, None)
                fmt = lambda x: "   -    " if x is None else f"{x:+8.2f}"
                print(f"    {lab:34s} {fmt(v)} {fmt(u)}   {fmt(lo)} .. {fmt(hi)}")
    (R / "intent_summary.json").write_text(json.dumps(out, indent=1))
    print(f"\nsaved {R / 'intent_summary.json'}")


if __name__ == "__main__":
    main()
