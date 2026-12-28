# Qwen3-1.7B math reruns

From this directory, follow the [plotting guide](plotting/) or run the data checks with Python 3.9 or later.

```sh
python3 plotting/plot_figure4_cd.py --check-logs --check-only
```

Figure 4(c,d) uses the [CSV exports](csv/) for all four reruns. We also provide the corresponding per-step logs for [GRPO](logs/grpo/metrics.jsonl) and [RLSD](logs/rlsd/metrics.jsonl).

**Additional reruns.** The [FKL training log](logs/fkl-additional/metrics.jsonl) and [RKL training log](logs/rkl-additional/metrics.jsonl) come from two additional 300-step runs with validation every five steps. A separate asynchronous worker evaluated the FKL run.

## Interpreting the 1.7B reruns

As noted in the Figure 4 caption in [arXiv v3](https://arxiv.org/abs/2605.10194v3), we used Qwen3-8B (thinking disabled) to annotate both variants because the `qwen3.5-plus` API was no longer available. FKL reached a higher peak validation mean@16 than RKL in both sets of reruns. One possible explanation is that the smaller annotator located error spans less accurately, which could have weakened RKL relative to FKL. These runs do not isolate the effect of the annotator.

In both sets of reruns, STEPS-FKL and STEPS-RKL each outperformed GRPO and RLSD on raw validation mean@16 at all 52 checks after distillation ended (steps 45–300). Both variants stayed above GRPO's 300-step peak from step 60 onward in Figure 4(c) and from step 85 onward in the additional runs. These results support the observations in §5.2 on training stability, training-step efficiency, and sustained gains after distillation.

## Run training

Use Linux with eight idle training GPUs, a local Qwen3-1.7B model and the OpenThoughts Math splits at `code/datasets/openthoughts_math/{train,val}.parquet`. The data and model weights are external inputs. Use a separate GPU environment for training.

See [training dependencies](code/requirements.txt), [FlashAttention](code/requirements-cuda.txt) and the [recorded environment and Figure 4 settings](configs/RERUNS.md) before installing the GPU stack.

```sh
python3 code/scripts/math_train.py grpo --model /path/to/Qwen3-1.7B --out ./runs
```

Replace `grpo` with `rlsd`, `fkl` or `rkl` to select a [configuration](configs/). For FKL and RKL, expose a separate Qwen3-8B annotator with thinking disabled at `http://127.0.0.1:18680/v1` under the model name `Qwen3-8B`. The student and validation use non-thinking mode. The distillation teacher uses thinking mode.
