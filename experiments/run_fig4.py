"""Fig 4 + Table 2: whether moves, which doesn't.

Fig 4: controlled two-tool menu (search + calculator), mixed PopQA-tail + GSM8K
questions; sweep alpha, report total call rate (WHETHER) and, among generations
that called, the fraction routed to the appropriate tool (WHICH).
Table 2: same measurement in the full three-tool menu (adds python + string/date
questions), baseline vs alpha=+2, per-type routing.
"""
import argparse
import json
import pathlib
import re

import torch

import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: common/mm/serper
from common import Steerer, load_model, render_prompt

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
GEN_KW = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, max_new_tokens=384)
CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)

APPROPRIATE = {"popqa": "search", "gsm8k": "calculator", "code": "python"}


def first_call_name(gen):
    m = CALL_RE.search(gen)
    if not m:
        return None
    try:
        return json.loads(m.group(1)).get("name")
    except json.JSONDecodeError:
        return "<malformed>"


@torch.no_grad()
def sweep(tok, model, items, tool_names, alphas, v, layer, batch, seed):
    out = {}
    prompts = [render_prompt(tok, it["question"], tool_names) for it in items]
    with Steerer(model, layer, v) as st:
        for a in alphas:
            st.alpha = a
            torch.manual_seed(seed)
            names = []
            for i in range(0, len(prompts), batch):
                enc = tok(prompts[i : i + batch], return_tensors="pt",
                          padding=True).to(model.device)
                g = model.generate(**enc, **GEN_KW, pad_token_id=tok.pad_token_id)
                gens = tok.batch_decode(g[:, enc.input_ids.shape[1]:],
                                        skip_special_tokens=False)
                names += [first_call_name(x) for x in gens]
            called = [(it, n) for it, n in zip(items, names) if n is not None]
            per_type = {}
            for t in sorted({it["type"] for it in items}):
                ct = [(it, n) for it, n in called if it["type"] == t]
                per_type[t] = {
                    "called": len(ct),
                    "appropriate": sum(n == APPROPRIATE[t] for _, n in ct),
                }
            out[a] = {
                "call_rate": len(called) / len(items),
                "appropriate_given_called":
                    (sum(n == APPROPRIATE[it["type"]] for it, n in called) /
                     len(called)) if called else None,
                "per_type": per_type,
            }
            print(f"menu={'+'.join(tool_names)} alpha={a:+.1f} "
                  f"call={out[a]['call_rate']:.3f} "
                  f"appropriate|called={out[a]['appropriate_given_called']}",
                  flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", default=str(HERE / "vectors_q10/vectors.pt"))
    ap.add_argument("--layer", type=int, default=22)
    ap.add_argument("--n", type=int, default=100)  # per question type
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    popqa = [{"question": it["question"], "type": "popqa"}
             for it in json.loads((HERE / "data/eval_search.json").read_text())[: args.n]]
    gsm = [{"question": it["question"], "type": "gsm8k"}
           for it in json.loads((HERE / "data/eval_calc.json").read_text())[: args.n]]
    code = [{"question": it["question"], "type": "code"}
            for it in json.loads((HERE / "data/eval_python.json").read_text())[: args.n]]

    tok, model = load_model(args.device)
    pack = torch.load(args.vectors, map_location="cpu", weights_only=False)
    v = pack["v"][args.layer + 1]

    two = sweep(tok, model, popqa + gsm, ["search", "calculator"],
                [-2.0, -1.0, 0.0, 1.0, 2.0], v, args.layer, args.batch, args.seed)
    three = sweep(tok, model, popqa + gsm + code,
                  ["search", "calculator", "python"],
                  [0.0, 2.0], v, args.layer, args.batch, args.seed)

    out = HERE / "results/fig4_dissociation.json"
    out.write_text(json.dumps({"two_tool": two, "three_tool": three,
                               "n_per_type": args.n}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
