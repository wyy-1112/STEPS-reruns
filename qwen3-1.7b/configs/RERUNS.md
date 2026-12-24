# Figure 4(c,d) rerun settings

Each step samples eight responses for each of 32 prompts. The PPO mini-batch size is 8 for FKL and RKL and 32 for GRPO and RLSD. Validation runs every five steps through step 300.

FKL targets key spans in correct responses. RKL targets error spans in incorrect responses. The initial KL weight is 0.5 through step 10 and decreases linearly to zero at step 40. The rerun implementation renormalizes over the teacher's top 100 tokens, weights the selected spans, and averages the KL and GRPO terms over their respective token masks. Per-vocabulary KL clipping is disabled.

## GPU environment

[Training dependencies](../code/requirements.txt) and [FlashAttention](../code/requirements-cuda.txt) give a general setup. The recorded environment used Python 3.12, NVIDIA builds of PyTorch 2.10.0a0, vLLM 0.12.0 and FlashAttention 2.7.4.post1, plus NumPy 2.1.0. The general requirements target vLLM 0.11 and NumPy 1.x.
