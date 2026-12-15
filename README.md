# Tunable Tool-Call Rates in LLM Agents via Representation Steering

Code for the AAAI 2027 paper *Tunable Tool-Call Rates in LLM Agents via
Representation Steering* (Yuqi Chen, Vincent Siu, Yang Liu, Dawn Song,
Chenguang Wang).

The paper shows that adding one difference-of-means direction to the residual
stream controls whether an LLM agent calls a tool, in both directions, without
training or prompt changes. This repository contains the extraction, steering,
evaluation and plotting code behind every figure and table, the evaluation data,
and the steering vectors used in the paper.

## Setup

- One CUDA GPU with bfloat16 support. Qwen3-4B fits in 24 GB; Qwen3-30B-A3B
  needs about 80 GB.
- `pip install -r requirements.txt`.
- The Qwen experiments ran with transformers 4.57. Gemma-4 and gpt-oss need
  transformers 5.x; we ran `experiments/run_mm*.py` and `experiments/run_react.py`
  in a second environment with transformers 5.14.
- Models download from the Hugging Face Hub on first use.
- Live-search experiments call the [Serper](https://serper.dev) web-search API.
  Copy `config/secret.json.example` to `config/secret.json` and add a key, or set
  `SERPER_API_KEY`. Responses are cached under `serper_cache/`, so reruns do not
  repeat paid queries. Setting `SERPER_MIN_BALANCE` stops a run before the account
  balance drops below that floor. All other experiments run offline.

Run every script from the repository root. Results are written to `results/`.

## Contents

| Path | Purpose |
|---|---|
| `common.py` | Tool harness for Qwen3-4B: tool schemas, system prompts, chat-template rendering, propensity readout, steering hooks |
| `mm.py` | The same interface for all five models (checkpoint, call-opening token, decoder-layer lookup) |
| `extract.py` | Scores the extraction pool with s(q) = log p(t* \| x(q)) and builds difference-of-means vectors at every layer |
| `gen_data.py`, `gen_heldout.py` | Build the evaluation sets, extraction pools and held-out tool queries (already provided in `data/`) |
| `serper.py`, `local_search.py` | Cached web search; local BM25 search for HotpotQA |
| `experiments/` | One script per experiment (see the table below) |
| `plots/` | Figure scripts |
| `data/` | Evaluation sets, extraction pools and held-out tool queries used in the paper |
| `vectors_q10/vectors.pt` | Qwen3-4B steering vectors at every layer (3,000-query pool, top/bottom 10%) |
| `results/mm_<model>_vectors.pt` | Steering vectors for all five models, as used in the cross-model experiments |

`data/hotpot_corpus.json` (22 MB) is not included; build it with
`python experiments/hotpot_prepare.py`.

## Reproducing the paper

Script names follow an earlier figure numbering. The table maps each result in
the paper to the scripts that produce and plot it.

| Paper | Run | Plot |
|---|---|---|
| Fig. 2 left, call rate per tool | `run_fig1_left.py --env {search,calc,python} --alphas=-2,-1,0,1,1.5,2,3` | `plot_ci_figs.py` |
| Fig. 2 right, live-search frontier | `run_fig1_right.py --prompt {neutral,heavy} --seed {0,1,2}` | `plot_ci_figs.py` |
| Fig. 3, five models | `run_mm.py --model {qwen3-4b,qwen3-8b,qwen3-30b,gemma4,gptoss}` | `plot_ci_figs.py` |
| Fig. 4, frontiers across models | `run_fig1_right.py` (Qwen3-4B), `run_mm_agent.py --env search --knob steer --seed {0,1,2}` | `plot_fscaling.py` |
| Fig. 5, popularity deciles | `run_fig7.py` | `plot_ci_figs.py` |
| Table 1, held-out tools | `run_fig3.py --tool <name>`, `e18_heldout_gen.py` | |
| Table 2, tool routing | `run_fig4.py` | |
| Table 3, projection clamping | `e3_projection_selectivity.py`, `e3_diagnose.py` | |
| Sec. 3.2, selectivity within popularity strata | `run_fig1_right.py --pool full`, `run_mm_agent.py --pool full` | `analyze_e2.py` |
| Sec. 3.4, prompts | `run_fig1_right.py --prompt <name>`, `run_mm_agent.py --system <name>` | `analyze_e10.py` |
| Sec. 3.4, suppression accuracy on GSM8K and BBH | `run_mm_agent.py --env {calc,python} --knob {steer,bias,ban}`, `run_fig8.py` | `analyze_suppression.py` |
| Sec. 3.4, logit bias at matched call rate | `make_dense_grid.py`, then `run_mm_agent.py` / `run_fig1_right.py` with the generated grids | `analyze_dense.py`, `analyze_bootstrap.py` |
| Sec. 3.4, plain-text ReAct agent | `run_react.py` | `analyze_react.py` |
| Sec. 3.4, multi-hop HotpotQA | `hotpot_prepare.py`, `run_mm_agent.py --env hotpot` | `analyze_hotpot.py`, `analyze_multiturn.py` |
| Appendix, layer-by-strength map | `run_fig2.py` | `plot_fig2.py` |
| Appendix, full PopQA | `run_fig1_right.py --pool full`, `run_mm_agent.py --pool full` | `analyze_mm_popqa.py` |
| Appendix, output-direction comparison | `intent_probe.py`, `e11_unembed.py` | `analyze_intent.py` |
| Appendix, stability and choice of alpha | `e19_stability.py` | `analyze_alpha_selection.py`, `calib_scope.py` |

All run scripts live in `experiments/` and all plot scripts in `plots/`. Each
script documents its options in its docstring and `--help`.

`slurm/run.sbatch` is a generic one-GPU job wrapper:

```bash
mkdir -p logs/slurm
PYTHON=$(which python) sbatch -J fig2-right slurm/run.sbatch experiments/run_fig1_right.py --prompt neutral --seed 0
```

## Citation

```bibtex
@inproceedings{chen2027tunable,
  title     = {Tunable Tool-Call Rates in LLM Agents via Representation Steering},
  author    = {Chen, Yuqi and Siu, Vincent and Liu, Yang and Song, Dawn and Wang, Chenguang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT, see `LICENSE`.
