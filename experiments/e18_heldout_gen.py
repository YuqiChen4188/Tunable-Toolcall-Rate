"""Generation-level metrics for the held-out tools.

Table 1 reports only the drop in log p(<tool_call>) at alpha=-2. Here the same
setting (Qwen3-4B, layer 22, single held-out-tool harness, the 100 conversational
eval queries per tool) is run with real sampled generation for both directions,
for v_multi (vectors_q10, never saw these tools) and v_own (the tool's own vector,
norm-matched, as in run_fig3.py). Per alpha we report the call rate and whether
calls are valid: the payload parses, names the offered tool, and supplies every
required argument. No tool is executed (several are side-effecting, e.g. e-mail).
Writes results/e18_heldout_gen.json.
"""
import json
import pathlib
import re
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: common
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import TOOLS, Steerer, load_model, render_prompt, tool_open_id
from run_fig3 import forward

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
HELD_OUT = ["translate", "get_weather", "unit_converter", "send_email", "run_sql", "stock_price"]
ALPHAS = [-2.0, -1.0, 0.0, 1.0, 2.0]
CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
GEN_KW = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, max_new_tokens=384)


def judge_call(text, tool):
    if "<tool_call>" not in text:
        return "none"
    m = CALL.search(text)
    if not m:
        return "malformed"
    try:
        j = json.loads(m.group(1))
    except json.JSONDecodeError:
        return "malformed"
    if j.get("name") != tool or not isinstance(j.get("arguments"), dict):
        return "wrong_tool_or_args"
    required = TOOLS[tool]["function"]["parameters"].get("required", [])
    return "valid" if all(r in j["arguments"] for r in required) else "missing_required"


@torch.no_grad()
def generate(tok, model, prompts, seed, batch=16):
    torch.manual_seed(seed)
    out = []
    for b0 in range(0, len(prompts), batch):
        enc = tok(prompts[b0:b0 + batch], return_tensors="pt", padding=True).to(model.device)
        g = model.generate(**enc, **GEN_KW, pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=False)
    return out


def main():
    tok, model = load_model("cuda:0")
    tstar = tool_open_id(tok)
    v_menu = torch.load(HERE / "vectors_q10/vectors.pt", map_location="cpu", weights_only=False)["v"][23]
    res = {}
    for tool in HELD_OUT:
        d = json.loads((HERE / f"data/heldout_{tool}.json").read_text())
        pool = d["extract_match"] + d["nonmatch"]
        s, h = forward(tok, model, [render_prompt(tok, q, [tool]) for q in pool], tstar, 23)
        order = s.argsort()
        k = max(1, int(len(pool) * 0.25))
        v_own = h[order[-k:]].mean(0) - h[order[:k]].mean(0)
        v_own = v_own * (v_menu.norm() / v_own.norm())
        prompts = [render_prompt(tok, q, [tool]) for q in d["eval_match"]]
        res[tool] = {}
        for name, v in (("multi", v_menu), ("own", v_own)):
            res[tool][name] = {}
            with Steerer(model, 22, v) as st:
                for a in ALPHAS:
                    if a == 0.0 and name == "own":
                        res[tool][name]["0.0"] = res[tool]["multi"]["0.0"]
                        continue
                    st.alpha = a
                    labels = [judge_call(t, tool) for t in generate(tok, model, prompts, seed=0)]
                    n = len(labels)
                    row = {lab: labels.count(lab) / n for lab in
                           ("none", "valid", "malformed", "wrong_tool_or_args", "missing_required")}
                    row["call_rate"] = 1 - row["none"]
                    res[tool][name][str(a)] = row
                    print(f"[{tool}] {name:5s} a={a:+.0f} call_rate={row['call_rate']:.2f} valid={row['valid']:.2f} "
                          f"malformed={row['malformed']:.2f}", flush=True)
    (HERE / "results/e18_heldout_gen.json").write_text(json.dumps(res, indent=1))
    print("saved results/e18_heldout_gen.json")


if __name__ == "__main__":
    main()
