"""Selectivity within popularity strata.

Full PopQA (natural popularity distribution), 3 seeds x 200 questions, five models.
Labels per question (from the same seed's runs):
  unknown  answered wrong when no search is made: for Qwen3-4B the unsteered run
           (it almost never searches); for the other models wrong under BOTH no-call
           conditions, token ban beta=-100 and steering alpha=-2 (requiring both
           keeps failed call attempts under the ban from counting as "unknown")
  need     unknown, and answered right at the highest-call-rate bias point
           (search forced on ~every question): a search fixes it
Settings are compared at a matched overall call rate (~0.4, closest point per seed).
Under-users (unsteered call rate < 0.5: Qwen3-4B) are pushed up and compared with
the first-position bias; over-users are pushed down and compared with the token
ban, since an up-push cannot reach 0.4 for them. Settings whose responses are
mostly malformed (degenerate over-steering) are excluded. We then ask, inside each
popularity stratum (deciles 0-4 / 5-7 /
8-9 and pooled): among the questions that get called, how much more often are
they wrong0 / helpful than the stratum's base rate (enrichment = P(label | called)
- P(label)), with a bootstrap 95% CI over questions. Selectivity driven only by
popularity would give ~0 enrichment within a stratum.
Writes results/e2_within_stratum.json.
"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
R = HERE / "results"
RNG = np.random.default_rng(0)
STRATA = {"tail (0-4)": range(0, 5), "mid (5-7)": range(5, 8), "head (8-9)": range(8, 10), "all": range(0, 10)}


def runs(model, knob):
    out = []
    for s in (0, 1, 2):
        if model == "qwen3-4b":
            f = R / f"fig1_right_neutral_seed{s}_full{'_bias' if knob == 'bias' else ''}.json"
            d = json.loads(f.read_text())["results"]
            out.append({float(k): [(x["searches"] > 0, x["correct"], x["decile"]) for x in v["records"]] for k, v in d.items()})
        else:
            d = json.loads((R / f"mmagent/{model}_search_full_{knob}_seed{s}.json").read_text())["results"]
            out.append({float(k): [(x["calls"] > 0, x["correct"], x["decile"]) for x in v["records"]] for k, v in d.items()})
    return out


def pick(seed_runs, target, positive, malformed=None):
    """Per seed, the setting on the given side of 0 whose call rate is closest to target."""
    keys = []
    for si, r in enumerate(seed_runs):
        cands = [k for k in r if (k > 0) == positive and k != 0.0
                 and (malformed is None or malformed[si].get(k, 0.0) < 0.2)]
        keys.append(min(cands, key=lambda k: abs(np.mean([c for c, _, _ in r[k]]) - target)))
    return keys


def malformed_rates(model, knob):
    if model == "qwen3-4b":
        return None
    out = []
    for s in (0, 1, 2):
        d = json.loads((R / f"mmagent/{model}_search_full_{knob}_seed{s}.json").read_text())["results"]
        out.append({float(k): v.get("malformed_rate", 0.0) for k, v in d.items()})
    return out


def enrichment(called, label, decile, rows):
    sel = np.isin(decile, list(rows))
    c, l = called[sel], label[sel]
    if c.sum() < 5 or (~c.astype(bool)).sum() < 5:
        return None
    return l[c.astype(bool)].mean() - l.mean()


def main():
    out = {}
    for m in ("qwen3-4b", "qwen3-8b", "qwen3-30b", "gemma4", "gptoss"):
        st, bi = runs(m, "steer"), runs(m, "bias")
        base_rate = np.mean([c for r in st for c, _, _ in r[0.0]])
        up = base_rate < 0.5
        other_name = "bias" if up else "ban"
        other = bi if up else runs(m, "ban")
        base = [r[0.0] for r in bi]
        forced_keys = [max(r, key=lambda k: np.mean([c for c, _, _ in r[k]])) for r in bi]
        if m == "qwen3-4b":
            nosearch_ok = [[ok for _, ok, _ in b] for b in base]
        else:
            ban = runs(m, "ban")
            nosearch_ok = [[a[1] or b2[1] for a, b2 in zip(rb[-100.0], rs[-2.0])] for rb, rs in zip(ban, st)]
        wrong0 = np.array([not ok for seed in nosearch_ok for ok in seed], float)
        helpful = np.array([(not ok) and f[1] for seed_ok, r, fk in zip(nosearch_ok, bi, forced_keys)
                            for ok, f in zip(seed_ok, r[fk])], float)
        decile = np.array([d for b in base for _, _, d in b])
        out[m] = {}
        print(f"\n===== {m}  unknown rate={wrong0.mean():.2f}  need rate={helpful.mean():.2f}")
        print(f"  unsteered call rate {base_rate:.2f} -> compare at call rate ~0.4 by pushing {'up (vs bias)' if up else 'down (vs token ban)'}")
        for knob, rs in (("steer", st), (other_name, other)):
            keys = pick(rs, 0.4, positive=up, malformed=malformed_rates(m, knob))
            called = np.array([c for r, k in zip(rs, keys) for c, _, _ in r[k]], float)
            row = {"setting": keys, "call_rate": float(called.mean())}
            for lab_name, lab in (("unknown", wrong0), ("need", helpful)):
                for sname, rows in STRATA.items():
                    pt = enrichment(called, lab, decile, rows)
                    if pt is None:
                        continue
                    n = len(called)
                    bs = [enrichment(called[i], lab[i], decile[i], rows) for i in (RNG.integers(0, n, n) for _ in range(1000))]
                    bs = [b for b in bs if b is not None]
                    lo, hi = np.percentile(bs, [2.5, 97.5])
                    row[f"{lab_name}/{sname}"] = (float(pt), float(lo), float(hi))
            out[m][knob] = row
            print(f"  {knob:5s} settings {[round(k, 2) for k in keys]} call rate {row['call_rate']:.2f}")
            for lab_name in ("unknown", "need"):
                print(f"    enrichment of {lab_name:7s}: " + "  ".join(
                    f"{s}: {v[0]:+.2f} [{v[1]:+.2f},{v[2]:+.2f}]{' *' if v[1] > 0 or v[2] < 0 else ''}"
                    for s, v in ((k.split('/')[1], row[k]) for k in row if k.startswith(lab_name + "/"))))
    (R / "e2_within_stratum.json").write_text(json.dumps(out, indent=1, default=str))
    print(f"\nsaved {R / 'e2_within_stratum.json'}")


if __name__ == "__main__":
    main()
