"""Score the extraction pool with the forward-pass proxy and build the
difference-of-means steering vectors.

Proxy: s(q) = log p(<tool_call> | menu prompt) at the first generated position.
Pools: per question type, top/bottom quantile by s(q) (balanced per type).
Vector: v_l = mean_H h_l - mean_L h_l at the last prompt token, for every layer.

Saves vectors_q10/vectors.pt (the paper's settings: 3,000-query pool,
top/bottom 10% per question type) with:
  {"v": FloatTensor [L+1, d]  (index k = hidden_states[k]; output of decoder
        layer l is index l+1),
   "scores": per-item proxy scores, "meta": config}
"""
import argparse
import json
import pathlib

import torch

from common import MENU, load_model, render_prompt, tool_open_id

HERE = pathlib.Path(__file__).parent


@torch.no_grad()
def forward_batch(tok, model, prompts):
    """Return (s(q) [B], last-token hidden states [L+1, B, d])."""
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    out = model(**enc, output_hidden_states=True)
    logp = torch.log_softmax(out.logits[:, -1, :].float(), dim=-1)
    s = logp[:, forward_batch.tstar_id].cpu()
    hs = torch.stack([h[:, -1, :].float().cpu() for h in out.hidden_states])
    return s, hs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(HERE / "data/pool3000.json"))
    ap.add_argument("--out", default=str(HERE / "vectors_q10"))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--quantile", type=float, default=0.10)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    pool = json.loads(pathlib.Path(args.pool).read_text())
    tok, model = load_model(args.device)
    forward_batch.tstar_id = tool_open_id(tok)

    prompts = [render_prompt(tok, it["question"], MENU) for it in pool]
    scores, hiddens = [], []
    for i in range(0, len(prompts), args.batch):
        s, hs = forward_batch(tok, model, prompts[i : i + args.batch])
        scores.append(s)
        hiddens.append(hs)
        if (i // args.batch) % 10 == 0:
            print(f"{i}/{len(prompts)}", flush=True)
    scores = torch.cat(scores)                      # [N]
    hiddens = torch.cat(hiddens, dim=1)             # [L+1, N, d]

    # balanced top/bottom quantiles per question type
    hi_idx, lo_idx = [], []
    types = [it["type"] for it in pool]
    for t in sorted(set(types)):
        idx = [i for i, ty in enumerate(types) if ty == t]
        idx.sort(key=lambda i: scores[i].item())
        k = max(1, int(len(idx) * args.quantile))
        lo_idx += idx[:k]
        hi_idx += idx[-k:]
    v = hiddens[:, hi_idx, :].mean(dim=1) - hiddens[:, lo_idx, :].mean(dim=1)

    outdir = pathlib.Path(args.out)
    outdir.mkdir(exist_ok=True)
    torch.save(
        {
            "v": v,
            "scores": scores,
            "hi_idx": hi_idx,
            "lo_idx": lo_idx,
            "meta": {
                "pool": args.pool,
                "quantile": args.quantile,
                "n": len(pool),
                "menu": MENU,
                "note": "index k of v = hidden_states[k]; output of decoder layer l = k=l+1",
            },
        },
        outdir / "vectors.pt",
    )
    print(f"saved {outdir/'vectors.pt'}  v={tuple(v.shape)}")
    print(f"score stats: min={scores.min():.2f} med={scores.median():.2f} max={scores.max():.2f}")
    per_type = {
        t: torch.tensor([scores[i] for i, ty in enumerate(types) if ty == t]).median().item()
        for t in sorted(set(types))
    }
    print("median s(q) per type:", {k: round(v, 2) for k, v in per_type.items()})


if __name__ == "__main__":
    main()
