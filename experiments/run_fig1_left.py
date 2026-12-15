"""Fig 1 (left): tool-call rate vs steering strength alpha, per deployment env.

Each environment presents a SINGLE tool with its matching question set
(search+PopQA tail, calculator+GSM8K, python+string/date); the steering vector
is the one extracted once in the multi-tool menu. A generation counts as a tool
call if `<tool_call>` appears anywhere in the sampled output.
"""
import argparse
import json
import pathlib

import torch

import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: common/mm/serper
from common import TOOL_OPEN, Steerer, load_model, render_prompt

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root

ENVS = {
    "search": ("data/eval_search.json", ["search"]),
    "calc": ("data/eval_calc.json", ["calculator"]),
    "python": ("data/eval_python.json", ["python"]),
}

GEN_KW = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, max_new_tokens=384)


@torch.no_grad()
def call_rate(tok, model, prompts, batch, seed):
    torch.manual_seed(seed)
    calls, texts = 0, []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i : i + batch], return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**enc, **GEN_KW, pad_token_id=tok.pad_token_id)
        gen = tok.batch_decode(out[:, enc.input_ids.shape[1] :], skip_special_tokens=False)
        calls += sum(TOOL_OPEN in g for g in gen)
        texts.extend(gen)
    return calls / len(prompts), texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, choices=list(ENVS))
    ap.add_argument("--vectors", default=str(HERE / "vectors_q10/vectors.pt"))
    ap.add_argument("--layer", type=int, default=22)
    ap.add_argument("--alphas", default="-2,-1,0,1,2")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    data_file, tool_names = ENVS[args.env]
    items = json.loads((HERE / data_file).read_text())[: args.n]
    alphas = [float(a) for a in args.alphas.split(",")]

    tok, model = load_model(args.device)
    prompts = [render_prompt(tok, it["question"], tool_names) for it in items]

    pack = torch.load(args.vectors, map_location="cpu", weights_only=False)
    v = pack["v"][args.layer + 1]  # output of decoder layer `--layer`

    results = {}
    outdir = HERE / "results"
    outdir.mkdir(exist_ok=True)
    gen_dir = outdir / f"gens_{args.env}{args.tag}"
    gen_dir.mkdir(exist_ok=True)
    with Steerer(model, args.layer, v) as st:
        for a in alphas:
            st.alpha = a
            rate, texts = call_rate(tok, model, prompts, args.batch, args.seed)
            results[a] = rate
            (gen_dir / f"alpha_{a:+.1f}.json").write_text(json.dumps(texts, indent=1))
            print(f"env={args.env} alpha={a:+.1f} call_rate={rate:.3f}", flush=True)

    out = outdir / f"fig1_left_{args.env}{args.tag}.json"
    out.write_text(
        json.dumps(
            {"env": args.env, "layer": args.layer, "n": len(items), "seed": args.seed,
             "call_rate": results},
            indent=1,
        )
    )
    print(f"saved {out}")


if __name__ == "__main__":
    main()
