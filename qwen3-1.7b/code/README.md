# Qwen3-1.7B training code

See the [run instructions](../README.md) and [rerun settings](../configs/RERUNS.md).

- The launcher in [scripts/math_train.py](scripts/math_train.py) applies the four presets in [launch_train.py](launch_train.py).
- [rubric_sd](rubric_sd/) handles annotation and span masks.
- [ray_trainer.py](verl/trainer/ppo/ray_trainer.py) schedules the training steps. [dp_actor.py](verl/workers/actor/dp_actor.py) computes the masked KL and GRPO losses.

This directory includes a modified copy of [verl](https://github.com/volcengine/verl) with its [license](LICENSE).
