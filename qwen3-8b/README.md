# STEPS · Qwen3-8B curves

Use Python 3.9 or later and run from this directory.

```sh
python3 -m pip install -r requirements.txt
python3 plot.py
```

The command checks the CSVs, prints comparisons from raw validation scores, and writes three PDFs in `figures/`. The package contains aggregate exports and plotting code. Use `python3 plot.py --reruns-only` to draw just the reruns in `reruns/`. Use `--output DIR` to choose a different folder. Font availability can affect rendering.

| Output | Inputs in `data/` | Display |
|---|---|---|
| `figure1_diagnostics.pdf` | `entropy.csv`, `validation8.csv`, `length.csv` | Smoothed actor entropy, validation mean@16 (%) and response length (thousands of tokens) |
| `figure4_8b.pdf` | `validation8.csv`, `reward.csv` | Figure 4(a,b) with raw values and exponential moving averages |
| `figure8_early_validation.pdf` | `validation.csv` | Raw mean@16 through step 150 with an enlarged view of steps 110–150 |

## Reruns

`grpo` is GRPO. Both STEPS runs use forward KL on key spans. The `self` run uses online self-annotation and `ann32b` uses Qwen3-32B. The guidance phase ends at step 40.

GRPO and online-self have 250 training observations each and 50 validation checks at steps 5, 10, …, 250. All three runs share 128 fixed OpenThoughts Math problems with 16 samples per problem at each check. The original three-run export ends at step 150. Its first two series match the corresponding 30 checks in `validation8.csv` exactly. The script verifies this overlap and never combines those rows as separate observations.

Each `_ema` starts at the first `_raw` value. Subsequent values use 0.85 times the previous average plus 0.15 times the current observation. Training exports also include `_ema_board` with retention 0.80. The script verifies both smoothing settings. The displayed moving averages use retention 0.85. It checks file hashes, step sequences, value ranges and score granularity. No points are added before or after the recorded steps.

## Historical curves

The default plots include earlier vector paths digitized for context. Their original logs were unavailable. `data/historical/digitized_sdpo_srpo.csv` preserves the visible SDPO and SRPO paths in Figure 1 through step 300. In Figure 4(a,b), `digitized_8b_validation.csv` and `digitized_8b_reward.csv` preserve SDPO and SRPO through step 300, RLSD through step 200 for validation and 300 for reward, and STEPS-RKL validation through step 145. The script keeps these curves separate from the rerun exports.
