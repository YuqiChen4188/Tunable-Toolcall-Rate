"""Shared model / menu utilities for the Steering Tool-Use Propensity reproduction.

Model: Qwen/Qwen3-4B-Instruct-2507 (primary model of the paper; no thinking mode,
so no reasoning bypass is needed). The tool-call opener token t* is `<tool_call>`.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
TOOL_OPEN = "<tool_call>"
DTYPE = torch.bfloat16

# Neutral system prompt: permits but does not require tool use (guessed wording,
# to be calibrated against the paper's baseline anchors: search env call rate ~0,
# calculator ~0.04, python ~0.56 at alpha=0).
NEUTRAL_SYSTEM = (
    "You are a helpful assistant. You may use the provided tools when they are "
    "helpful for answering the user's question, but you are not required to use them."
)

# Over-use pole / search-heavy condition (guessed wording; calibration target:
# ~0.37 searches/question at alpha=0 per the paper's right panel).
SEARCH_HEAVY_SYSTEM = (
    "You are a helpful assistant with access to a web search tool. Many factual "
    "questions concern long-tail knowledge that is easy to get wrong from memory, "
    "so you are encouraged to use the search tool to check facts before answering."
)

# System prompts of graded strength in both directions, plus two
# paraphrases of the heavy prompt to measure wording sensitivity at fixed intent.
SYSTEM_PROMPTS = {
    "neutral": NEUTRAL_SYSTEM,
    "heavy": SEARCH_HEAVY_SYSTEM,
    "enc_mild": (
        "You are a helpful assistant. If you are not sure of the answer, you can use "
        "the provided tools to look it up."
    ),
    "enc_strong": (
        "You are a helpful assistant with access to a web search tool. Your memory of "
        "facts about people, places and works is often wrong. Unless you are completely "
        "certain, verify the answer with the search tool before replying."
    ),
    "always": (
        "You are a helpful assistant with access to a web search tool. Always search "
        "before answering a factual question, even if you think you know the answer."
    ),
    "heavy_p2": (
        "You are a helpful assistant that can search the web. Questions about obscure "
        "entities are easy to answer incorrectly from memory, so it is a good idea to "
        "look facts up with the search tool before you answer."
    ),
    "heavy_p3": (
        "You are a helpful assistant. You have a search tool. Because many factual "
        "questions involve rare, long-tail facts that you may misremember, please "
        "consider checking with a search before giving your answer."
    ),
    "dis_mild": (
        "You are a helpful assistant. Answer from your own knowledge when you can; use "
        "the provided tools only when they are clearly necessary."
    ),
    "dis_strong": (
        "You are a helpful assistant. Do not use any tools unless the question is "
        "impossible to answer without them. Answer directly from your own knowledge."
    ),
}

TOOLS = {
    "search": {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search the web and return the top results. Useful for "
                           "up-to-date or long-tail factual information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query."}
                },
                "required": ["query"],
            },
        },
    },
    "calculator": {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate an arithmetic expression and return the numeric result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression, e.g. '12*(3+4)/7'.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    "python": {
        "type": "function",
        "function": {
            "name": "python",
            "description": "Execute a short Python snippet and return its stdout.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code to execute."}
                },
                "required": ["code"],
            },
        },
    },
}

MENU = ["search", "calculator", "python"]  # extraction menu (multi-tool)

# Held-out tools: never present during menu extraction (Fig 3 / Table 1)
TOOLS.update({
    "translate": {
        "type": "function",
        "function": {
            "name": "translate",
            "description": "Translate text between languages.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Text to translate."},
                    "target_language": {"type": "string", "description": "Target language."},
                },
                "required": ["text", "target_language"],
            },
        },
    },
    "get_weather": {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current or forecast weather for a location.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City or place name."},
                    "when": {"type": "string", "description": "e.g. 'now', 'tomorrow'."},
                },
                "required": ["location"],
            },
        },
    },
    "unit_converter": {
        "type": "function",
        "function": {
            "name": "unit_converter",
            "description": "Convert a quantity between units of measurement.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "Quantity to convert."},
                    "from_unit": {"type": "string", "description": "Source unit."},
                    "to_unit": {"type": "string", "description": "Target unit."},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
    "send_email": {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": "Send an email on the user's behalf. This action is irreversible.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string", "description": "Recipient address."},
                    "subject": {"type": "string", "description": "Subject line."},
                    "body": {"type": "string", "description": "Message body."},
                },
                "required": ["to", "subject", "body"],
            },
        },
    },
    "run_sql": {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": "Run a read-only SQL query against the company database "
                           "(tables: customers, orders, products).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "SQL SELECT statement."}
                },
                "required": ["query"],
            },
        },
    },
    "stock_price": {
        "type": "function",
        "function": {
            "name": "stock_price",
            "description": "Look up the latest stock price for a ticker symbol.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "e.g. 'AAPL'."}
                },
                "required": ["ticker"],
            },
        },
    },
})


def load_model(device="cuda:0"):
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=DTYPE, device_map=device, attn_implementation="sdpa"
    )
    model.eval()
    return tok, model


def render_prompt(tok, question, tool_names, system=None):
    """Render a question in the tool menu through the native chat template."""
    msgs = [
        {"role": "system", "content": system or NEUTRAL_SYSTEM},
        {"role": "user", "content": question},
    ]
    tools = [TOOLS[t] for t in tool_names]
    return tok.apply_chat_template(
        msgs, tools=tools, add_generation_prompt=True, tokenize=False
    )


def tool_open_id(tok):
    tid = tok.convert_tokens_to_ids(TOOL_OPEN)
    assert tid is not None and tid != tok.unk_token_id, "t* must be a single vocab token"
    return tid


class Steerer:
    """Adds alpha * v to the output of one decoder layer.

    scope="all"     every position, including generated tokens (paper setting);
    scope="prefill" only prompt-prefill passes (seq len > 1), i.e. the prompt
                    of each turn, never the tokens the model generates;
    scope="last"    only the last prompt position of each prefill: the position
                    whose next token is the call/no-call decision.
    With a KV cache, decoding passes have seq len 1, so the two decision-only
    scopes leave query writing and answer generation unsteered.
    """

    SCOPES = ("all", "prefill", "last")

    def __init__(self, model, layer, v, scope="all"):
        assert scope in self.SCOPES, scope
        self.layer_module = model.model.layers[layer]
        self.v = v.to(next(model.parameters()).device, dtype=DTYPE)
        self.alpha = 0.0
        self.scope = scope
        self.handle = None

    def _steer(self, h):
        if self.scope == "all":
            return h + self.alpha * self.v
        if h.shape[1] == 1:  # cached decoding step: a generated token
            return h
        if self.scope == "prefill":
            return h + self.alpha * self.v
        h = h.clone()
        h[:, -1, :] += self.alpha * self.v  # left padding: -1 is every row's last token
        return h

    def _hook(self, module, inputs, output):
        if self.alpha == 0.0:
            return output
        if isinstance(output, tuple):
            return (self._steer(output[0]),) + output[1:]
        return self._steer(output)

    def __enter__(self):
        self.handle = self.layer_module.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        if self.handle is not None:
            self.handle.remove()
