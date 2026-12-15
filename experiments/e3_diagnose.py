"""Why does clamping the projection onto v remove the
tail-vs-head call gap on Qwen3-4B but not on Qwen3-8B / Qwen3-30B?

Two candidate explanations, tested here:
  regime    On Qwen3-4B (neutral prompt) the model never calls at baseline, so every
            call is steering-induced and its selectivity can only come from the
            per-query projection onto v. On 8B/30B the model already calls natively
            and that native selectivity may be computed along other directions.
            Test: change the prompt to move each model into the other regime
            (4B + heavy prompt: native calls; 8B/30B + dis_strong prompt: almost no
            native calls, calls induced by an additive push) and rerun the clamp.
  subspace  The popularity signal at the operating layer lies mostly outside v.
            Test: (i) representation: separation of tail vs head along v vs along
            u = mean(h_tail) - mean(h_head) (estimated on a disjoint sample), and a
            cross-validated linear probe for tail/head and for "called at baseline"
            on h with and without its v component; (ii) causal: clamp the 2-D span
            {v, u_perp} (v to the target c, u_perp to its baseline mean) and check
            whether the gap now closes at a matched overall call rate.
Same harness as e3_projection_selectivity.py (single search tool, sampled
generation, no search executed, 200 tail + 200 head eval questions with the same
sampling seed). Writes results/e3_diagnose_<model>_<system>.json.
"""
import argparse
import json
import pathlib
import random
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: mm/common
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import SYSTEM_PROMPTS
from mm import MMModel, MMSteerer
from run_fig9 import ClampHook, gen_texts

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root


class SubspaceClampHook:
    """Clamp the projections onto orthonormal directions e_k to fixed targets c_k at every position."""

    def __init__(self, mm, layer, basis):
        self.module = mm.layers[layer]
        self.E = basis.to(next(mm.model.parameters()).device, dtype=torch.float32)  # (k, d)
        self.c = None
        self.handle = None

    def _hook(self, module, inputs, output):
        if self.c is None:
            return output
        h = output[0] if isinstance(output, tuple) else output
        proj = h.float() @ self.E.T  # (..., k)
        h2 = h + ((self.c.to(h.device) - proj) @ self.E).to(h.dtype)
        return (h2,) + output[1:] if isinstance(output, tuple) else h2

    def __enter__(self):
        self.handle = self.module.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        if self.handle is not None:
            self.handle.remove()


@torch.no_grad()
def last_hidden(mm, prompts, layer, batch):
    out = []
    for b0 in range(0, len(prompts), batch):
        enc = mm.tok(prompts[b0:b0 + batch], return_tensors="pt", padding=True).to(mm.model.device)
        out.append(mm.model(**enc, output_hidden_states=True).hidden_states[layer + 1][:, -1, :].float().cpu())
    return torch.cat(out)


def auc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return None
    r = score.argsort().argsort() + 1.0
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def probe_auc(X, y, folds=5, ridge=1e-1, seed=0):
    """Cross-validated ridge-regularized LDA probe; returns out-of-fold AUC."""
    X, y = np.asarray(X, np.float64), np.asarray(y, bool)
    if y.all() or (~y).all() or min(y.sum(), (~y).sum()) < folds:
        return None
    idx = np.random.default_rng(seed).permutation(len(y))
    score = np.zeros(len(y))
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        Xt, yt = X[tr], y[tr]
        mu = Xt.mean(0)
        sd = Xt.std(0) + 1e-6
        Z = (Xt - mu) / sd
        w = np.linalg.solve(np.cov(Z.T) + ridge * np.eye(Z.shape[1]), Z[yt].mean(0) - Z[~yt].mean(0))
        score[te] = ((X[te] - mu) / sd) @ w
    return auc(score, y)


def pca_reduce(X, k=64):
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:k].T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--system", default="neutral", choices=list(SYSTEM_PROMPTS))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--alphas", default="")
    ap.add_argument("--clamps", default="")
    ap.add_argument("--sub-clamps", default="", help="t grid for the 2-D {v, u_perp} clamp")
    ap.add_argument("--u-only-alphas", default="",
                    help="alpha grid: clamp only u_perp (to its baseline mean) and add alpha * v")
    ap.add_argument("--multi-offsets", default="",
                    help="layer offsets (e.g. 4,8): 2-D clamp at the operating layer and at layer+offset, "
                         "each layer with its own v and u_perp; uses the --multi-clamps t grid")
    ap.add_argument("--multi-clamps", default="")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    mm = MMModel(args.model)
    layer = json.loads((HERE / f"results/mm_{args.model}.json").read_text())["layer"]
    V_all = torch.load(HERE / f"results/mm_{args.model}_vectors.pt", map_location="cpu", weights_only=False)["v"]
    v = V_all[layer + 1].float()
    vhat = v / v.norm()
    system = SYSTEM_PROMPTS[args.system]

    # eval sample: identical to e3_projection_selectivity.py (same rng, same order of draws)
    rng = random.Random(11)
    tail_pool = json.loads((HERE / "data/tail_pool.json").read_text())
    full = json.loads((HERE / "data/popqa_full.json").read_text())
    head_pool = [r for r in full if r["decile"] == 9]
    tail = rng.sample(tail_pool, args.n)
    head = rng.sample(head_pool, args.n)
    # disjoint derivation sample for u
    used = {it["question"] for it in tail + head}
    rng2 = random.Random(12)
    tail_d = rng2.sample([it for it in tail_pool if it["question"] not in used], args.n)
    head_d = rng2.sample([it for it in head_pool if it["question"] not in used], args.n)
    render = lambda items: [mm.render(it["question"], ["search"], system=system) for it in items]
    prompts = {"tail": render(tail), "head": render(head)}

    Hd_t, Hd_h = last_hidden(mm, render(tail_d), layer, args.batch), last_hidden(mm, render(head_d), layer, args.batch)
    u = Hd_t.mean(0) - Hd_h.mean(0)
    u_perp = u - (u @ vhat) * vhat
    u_perp_hat = u_perp / u_perp.norm()

    H = last_hidden(mm, prompts["tail"] + prompts["head"], layer, args.batch)
    is_tail = np.array([1] * args.n + [0] * args.n, bool)
    pv, pu = (H @ vhat).numpy(), (H @ u_perp_hat).numpy()
    mu, sigma = float(pv.mean()), float(pv.std())

    def dprime(x):
        a, b = x[is_tail], x[~is_tail]
        return float((a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2))

    Xp = pca_reduce(H.numpy())
    H_novec = H - (H @ vhat)[:, None] * vhat[None]
    Xp_novec = pca_reduce(H_novec.numpy())
    rep = {"layer": layer, "mu": mu, "sigma": sigma,
           "cos_v_u": float(u @ vhat / u.norm()),
           "frac_u_sq_along_v": float((u @ vhat) ** 2 / (u @ u)),
           "dprime_tail_head_along_v": dprime(pv), "dprime_tail_head_along_u_perp": dprime(pu),
           "auc_tail_head_proj_v": auc(pv, is_tail), "auc_tail_head_proj_u_perp": auc(pu, is_tail),
           "probe_auc_tail_head_full": probe_auc(Xp, is_tail), "probe_auc_tail_head_no_v": probe_auc(Xp_novec, is_tail)}

    def rates(return_items=False):
        texts = gen_texts(mm, prompts["tail"] + prompts["head"], batch=args.batch)
        called = np.array([mm.is_call(t) for t in texts], bool)
        r = {"tail": float(called[is_tail].mean()), "head": float(called[~is_tail].mean())}
        return (r, called) if return_items else r

    res = {"model": args.model, "system": args.system, "n_per_group": args.n, "rep": rep,
           "additive": {}, "clamp": {}, "sub_clamp": {}}
    res["baseline"], called0 = rates(return_items=True)
    rep["auc_called_proj_v"] = auc(pv, called0)
    rep["auc_called_proj_u_perp"] = auc(pu, called0)
    rep["probe_auc_called_full"] = probe_auc(Xp, called0)
    rep["probe_auc_called_no_v"] = probe_auc(Xp_novec, called0)
    print(f"[{args.model}/{args.system}] representation: " + json.dumps(rep), flush=True)
    print(f"[{args.model}/{args.system}] baseline tail={res['baseline']['tail']:.3f} head={res['baseline']['head']:.3f}", flush=True)

    def log(kind, key, r):
        print(f"[{args.model}/{args.system}] {kind} {key} tail={r['tail']:.3f} head={r['head']:.3f} "
              f"overall={(r['tail'] + r['head']) / 2:.3f} gap={r['tail'] - r['head']:+.3f}", flush=True)

    if args.alphas:
        with MMSteerer(mm, layer, v) as st:
            for a in [float(x) for x in args.alphas.split(",")]:
                st.alpha = a
                res["additive"][str(a)] = r = rates()
                log("additive", a, r)
    if args.clamps:
        with ClampHook(mm, layer, vhat) as ch:
            for t in [float(x) for x in args.clamps.split(",")]:
                ch.c = mu + t * sigma
                res["clamp"][str(t)] = r = rates()
                log("clamp", t, r)
    if args.sub_clamps:
        with SubspaceClampHook(mm, layer, torch.stack([vhat, u_perp_hat])) as sh:
            for t in [float(x) for x in args.sub_clamps.split(",")]:
                sh.c = torch.tensor([mu + t * sigma, float(pu.mean())])
                res["sub_clamp"][str(t)] = r = rates()
                log("sub_clamp", t, r)
    if args.u_only_alphas:
        res["u_only_additive"] = {}
        with SubspaceClampHook(mm, layer, u_perp_hat[None]) as uh, MMSteerer(mm, layer, v) as st:
            uh.c = torch.tensor([float(pu.mean())])
            for a in [float(x) for x in args.u_only_alphas.split(",")]:
                st.alpha = a
                res["u_only_additive"][str(a)] = r = rates()
                log("u_only+additive", a, r)
    if args.multi_offsets:
        layers = [layer] + [layer + int(o) for o in args.multi_offsets.split(",")]
        layers = [l for l in layers if l < mm.n_layers]
        hooks, stats = [], []
        for l in layers:
            vh = V_all[l + 1].float()
            vh = vh / vh.norm()
            ul = last_hidden(mm, render(tail_d), l, args.batch).mean(0) - last_hidden(mm, render(head_d), l, args.batch).mean(0)
            ul = ul - (ul @ vh) * vh
            ul = ul / ul.norm()
            Hl = last_hidden(mm, prompts["tail"] + prompts["head"], l, args.batch)
            pvl = Hl @ vh
            stats.append((float(pvl.mean()), float(pvl.std()), float((Hl @ ul).mean())))
            hooks.append(SubspaceClampHook(mm, l, torch.stack([vh, ul])))
        res["multi_layers"] = layers
        res["multi_clamp"] = {}
        for h in hooks:
            h.__enter__()
        try:
            for t in [float(x) for x in args.multi_clamps.split(",")]:
                for h, (m_, s_, mu_u) in zip(hooks, stats):
                    h.c = torch.tensor([m_ + t * s_, mu_u])
                res["multi_clamp"][str(t)] = r = rates()
                log(f"multi_clamp{layers}", t, r)
        finally:
            for h in hooks:
                h.__exit__()
    out = HERE / f"results/e3_diagnose_{args.model}_{args.system}{args.tag}.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
