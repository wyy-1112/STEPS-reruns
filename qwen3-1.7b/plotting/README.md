# Plot Figure 4(c,d)

Run from the `qwen3-1.7b` directory.

```sh
python3 -m pip install -r plotting/requirements.txt
python3 plotting/plot_figure4_cd.py
```

The script reads the validation and reward exports in [csv/](../csv/) and writes both figures as PDF and PNG.

- The four-run figure (`plotting/figures/figure4_cd_reruns.png`) compares STEPS-FKL, STEPS-RKL, GRPO and RLSD on the same 128 validation problems.
- The paper version (`plotting/figures/figure4_cd.png`) adds [digitized SDPO and SRPO curves](reference/digitized_sdpo_srpo.csv) from the earlier figure. Those runs used 1,000 validation problems.

Thin lines show raw values. Thick lines show the exponential moving average with 0.85 retention.

Use `--reruns-only` for the four reruns, `--out PATH` to change the output folder, or `--check-only --check-logs` to check the exports against available logs without plotting.
