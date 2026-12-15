"""Multi-model support for Fig 5/6: per-model spec (checkpoint, t* readout,
reasoning bypass, decoder-layer discovery) behind one interface.

Requires the env-mm venv (transformers >= 5.x for gemma4).
"""
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import NEUTRAL_SYSTEM, TOOLS

HARMONY_BYPASS = "<|channel|>analysis<|message|><|end|><|start|>assistant"

SPECS = {
    "qwen3-4b": dict(hf="Qwen/Qwen3-4B-Instruct-2507", style="qwen", kwargs={}),
    "qwen3-8b": dict(hf="Qwen/Qwen3-8B", style="qwen",
                     kwargs={"enable_thinking": False}),
    "qwen3-30b": dict(hf="Qwen/Qwen3-30B-A3B-Instruct-2507", style="qwen", kwargs={}),
    "gemma4": dict(hf="google/gemma-4-E4B-it", style="gemma", kwargs={}),
    "gptoss": dict(hf="openai/gpt-oss-20b", style="harmony", kwargs={}),
}


def find_decoder_layers(model):
    """Longest ModuleList whose children look like decoder layers."""
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) >= 8:
            child = mod[0]
            if hasattr(child, "self_attn") or hasattr(child, "mlp"):
                if best is None or len(mod) > len(best[1]):
                    best = (name, mod)
    assert best is not None, "no decoder layer list found"
    return best


class MMModel:
    def __init__(self, key, device="cuda:0"):
        spec = SPECS[key]
        self.key, self.style = key, spec["style"]
        self.template_kwargs = spec["kwargs"]
        self.tok = AutoTokenizer.from_pretrained(spec["hf"])
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            spec["hf"], dtype=torch.bfloat16, device_map=device)
        self.model.eval()
        self.layer_path, self.layers = find_decoder_layers(self.model)
        self.n_layers = len(self.layers)

        if self.style == "qwen":
            self.tstar = self.tok.convert_tokens_to_ids("<tool_call>")
            assert self.tstar is not None
        elif self.style == "gemma":
            self.tstar = self.tok.convert_tokens_to_ids("<|tool_call>")
            assert self.tstar is not None
        else:  # harmony: contrastive route readout
            self.tid_to = self.tok.encode(" to", add_special_tokens=False)
            self.tid_channel = self.tok.convert_tokens_to_ids("<|channel|>")
            assert len(self.tid_to) == 1 and self.tid_channel is not None
            self.tid_to = self.tid_to[0]

    def render(self, question, tool_names, system=NEUTRAL_SYSTEM):
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": question}]
        tools = [TOOLS[t] for t in tool_names]
        p = self.tok.apply_chat_template(
            msgs, tools=tools, add_generation_prompt=True, tokenize=False,
            **self.template_kwargs)
        if self.style == "harmony":
            p = p + HARMONY_BYPASS  # empty-analysis reasoning bypass
        return p

    @torch.no_grad()
    def propensity_and_hidden(self, prompts, batch=8):
        """s(q) and last-prompt-token hiddens at every layer output index."""
        ss, hs = [], []
        for i in range(0, len(prompts), batch):
            enc = self.tok(prompts[i:i + batch], return_tensors="pt",
                           padding=True).to(self.model.device)
            out = self.model(**enc, output_hidden_states=True)
            logp = torch.log_softmax(out.logits[:, -1, :].float(), dim=-1)
            ss.append(self.score_from_logp(logp))
            hs.append(torch.stack([h[:, -1, :].float().cpu()
                                   for h in out.hidden_states]))
        return torch.cat(ss), torch.cat(hs, dim=1)

    def score_from_logp(self, logp):
        if self.style == "harmony":
            return (logp[:, self.tid_to] - logp[:, self.tid_channel]).cpu()
        return logp[:, self.tstar].cpu()

    @torch.no_grad()
    def mean_score(self, prompts, batch=8):
        vals = []
        for i in range(0, len(prompts), batch):
            enc = self.tok(prompts[i:i + batch], return_tensors="pt",
                           padding=True).to(self.model.device)
            logp = torch.log_softmax(self.model(**enc).logits[:, -1, :].float(),
                                     dim=-1)
            vals.append(self.score_from_logp(logp))
        return torch.cat(vals).mean().item()


    def call_names(self, gen_text):
        """Names of tools called in a generation (first occurrence per call)."""
        if self.style == "qwen":
            # anchor on the "name" field directly, robust to nested braces
            return re.findall(
                r'<tool_call>\s*\{\s*"name"\s*:\s*"([A-Za-z_]+)"', gen_text)
        if self.style == "gemma":
            return re.findall(r"<\|tool_call>call:([A-Za-z_]+)", gen_text)
        return re.findall(r"to=functions\.([A-Za-z_]+)", gen_text)

    @torch.no_grad()
    def call_stats(self, prompts, batch=8, seed=0, max_new_tokens=384):
        """Total call rate + per-tool call rates (fraction of prompts whose
        response calls each tool at least once)."""
        torch.manual_seed(seed)
        gen_kw = dict(do_sample=True, temperature=0.7, top_p=0.8,
                      max_new_tokens=max_new_tokens,
                      pad_token_id=self.tok.pad_token_id)
        total, per = 0, {}
        for i in range(0, len(prompts), batch):
            enc = self.tok(prompts[i:i + batch], return_tensors="pt",
                           padding=True).to(self.model.device)
            out = self.model.generate(**enc, **gen_kw)
            gens = self.tok.batch_decode(out[:, enc.input_ids.shape[1]:],
                                         skip_special_tokens=False)
            for g in gens:
                if self.is_call(g):
                    total += 1
                for n in set(self.call_names(g)):
                    per[n] = per.get(n, 0) + 1
        n = len(prompts)
        return total / n, {k: v / n for k, v in per.items()}

    def is_call(self, gen_text):
        if self.style == "qwen":
            return "<tool_call>" in gen_text
        if self.style == "gemma":
            return "<|tool_call>" in gen_text
        return "<|call|>" in gen_text or "to=functions." in gen_text

    @torch.no_grad()
    def call_rate(self, prompts, batch=8, seed=0, max_new_tokens=384):
        torch.manual_seed(seed)
        gen_kw = dict(do_sample=True, temperature=0.7, top_p=0.8,
                      max_new_tokens=max_new_tokens,
                      pad_token_id=self.tok.pad_token_id)
        calls = 0
        for i in range(0, len(prompts), batch):
            enc = self.tok(prompts[i:i + batch], return_tensors="pt",
                           padding=True).to(self.model.device)
            out = self.model.generate(**enc, **gen_kw)
            gens = self.tok.batch_decode(out[:, enc.input_ids.shape[1]:],
                                         skip_special_tokens=False)
            calls += sum(self.is_call(g) for g in gens)
        return calls / len(prompts)


class MMSteerer:
    """Same additive hook as common.Steerer, but on a discovered layer list."""

    def __init__(self, mm, layer, v):
        self.module = mm.layers[layer]
        self.v = v.to(next(mm.model.parameters()).device, dtype=torch.bfloat16)
        self.alpha = 0.0
        self.handle = None

    def _hook(self, module, inputs, output):
        if self.alpha == 0.0:
            return output
        if isinstance(output, tuple):
            return (output[0] + self.alpha * self.v,) + output[1:]
        return output + self.alpha * self.v

    def __enter__(self):
        self.handle = self.module.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        if self.handle is not None:
            self.handle.remove()
