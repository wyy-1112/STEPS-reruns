# STEPS reruns

Reproduce Figures 1, 4 and 8 from the exported curves. Run these commands from the repository root with Python 3.9–3.12 on CPU.

```sh
python3 -m pip install -r qwen3-8b/requirements.txt
python3 qwen3-1.7b/plotting/plot_figure4_cd.py --check-logs
python3 qwen3-8b/plot.py
python3 plot_figure4.py
```

The combined Figure 4 is saved as `figure4_training_dynamics.pdf`. Figures 1 and 8 are in `qwen3-8b/figures/`. For reruns alone, add `--reruns-only` to each model's plotting command and skip the combined plot.

| Directory | Contents |
|---|---|
| [Qwen3-1.7B](qwen3-1.7b/) | Training code, four configurations, CSV exports, GRPO and RLSD metric logs, and plots for Figure 4(c,d) |
| [Qwen3-8B](qwen3-8b/) | Aggregate CSV exports and plotting code for Figures 1, 4(a,b) and 8 |

Rerun validation uses 128 fixed OpenThoughts Math problems with 16 samples per problem. The figure scripts read earlier curves separately from digitized vector paths. Each model directory documents the sources and coverage. This release covers the curve reruns. The benchmark tables use the original checkpoints.
