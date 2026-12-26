# Qwen3-1.7B math reruns

From this directory, follow the [plotting guide](plotting/) or run the data checks with Python 3.9 or later.

```sh
python3 plotting/plot_figure4_cd.py --check-logs --check-only
```

All four runs have [CSV exports](csv/). The [per-step metric logs](logs/) cover GRPO and RLSD.

**Additional FKL rerun.** We provide the [training log](logs/fkl-additional/metrics.jsonl) from an additional 300-step Qwen3-1.7B FKL run. A separate asynchronous worker evaluated the model every five steps. The original Figure 4 uses the earlier CSV exports.

## Run training

Use Linux with eight idle training GPUs, a local Qwen3-1.7B model and the OpenThoughts Math splits at `code/datasets/openthoughts_math/{train,val}.parquet`. The data and model weights are external inputs. Use a separate GPU environment for training.

See [training dependencies](code/requirements.txt), [FlashAttention](code/requirements-cuda.txt) and the [recorded environment and Figure 4 settings](configs/RERUNS.md) before installing the GPU stack.

```sh
python3 code/scripts/math_train.py grpo --model /path/to/Qwen3-1.7B --out ./runs
```

Replace `grpo` with `rlsd`, `fkl` or `rkl` to select a [configuration](configs/). For FKL and RKL, expose a separate Qwen3-8B annotator with thinking disabled at `http://127.0.0.1:18680/v1` under the model name `Qwen3-8B`. The student and validation use non-thinking mode. The distillation teacher uses thinking mode.
