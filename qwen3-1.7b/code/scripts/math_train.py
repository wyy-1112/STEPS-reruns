"""Run a single-node OpenThoughts math comparison."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from launch_train import EXPERIMENTS


PRESETS = {
    "grpo": "grpo-v2-rewV4-1.7B",
    "fkl": "correct-fkl-only-decay10-rewV4-1.7B",
    "rkl": "rkl-decay10-noEntW-rewV4-1.7B",
    "rlsd": "rlsd-globalstep-rewV4-1.7B",
}
ANNOTATOR = "http://127.0.0.1:18680/v1"
TRACE_KL_WEIGHT = 0.5
# (last full-weight step, first pure GRPO step), both 1-based.
TRACE_DECAY_START, TRACE_DECAY_END = 10, 40
TRACE_SCHEDULE = f"d{TRACE_DECAY_START}-{TRACE_DECAY_END}"


def trial_name(method, lr=None, resume_step=None, cosine_tail=False):
    name = method
    if method in ("fkl", "rkl"):
        name += f"-teacher-think-{TRACE_SCHEDULE}"
    if resume_step is not None:
        name += f"-s{resume_step}"
    if lr is not None:
        name += f"-lr{lr:g}"
    if cosine_tail:
        name += "-cosine"
    return name


def command(method, model, run, steps, val_samples, lr=None, resume_from=None, cosine_tail=False):
    preset = EXPERIMENTS[PRESETS[method]]
    cfg = dict(item.split("=", 1) for item in preset["extra_args"])
    data = ROOT / "datasets/openthoughts_math"
    # Preserve the preset's learning rate, 10-step warmup and Mean@16 evaluation.
    cfg.update({
        "vars.dir": ROOT,
        "vars.log_dir": run,
        "vars.ckpt_dir": run.parent / "checkpoints",
        "trainer.project_name": "FullTraceMath",
        "trainer.experiment_name": run.name,
        "trainer.group_name": f"{model.name}-student-nothink",
        "trainer.logger": "[console,file,tensorboard]",
        "trainer.use_legacy_worker_impl": "enable",
        "trainer.total_training_steps": steps,
        "trainer.n_gpus_per_node": 8,
        "trainer.nnodes": 1,
        "trainer.val_before_train": False,
        "trainer.test_freq": 5,
        "trainer.save_freq": 50,
        "trainer.max_actor_ckpt_to_keep": 2,
        "trainer.validation_data_dir": "null",
        "data.train_files": f"[{data}/train.parquet]",
        "data.val_files": f"[{data}/val.parquet]",
        "data.val_max_samples": val_samples,
        "data.val_batch_size": 64,
        "data.seed": 42,
        # Student rollouts and validation share this chat template.
        "data.apply_chat_template_kwargs.enable_thinking": False,
        "data.dataloader_num_workers": 2,
        "data.filter_overlong_prompts_workers": 4,
        "custom_reward_function.path": ROOT / "verl/utils/reward_score/feedback/__init__.py",
        "actor_rollout_ref.model.path": model,
        "critic.model.path": model,
        "actor_rollout_ref.actor.entropy_from_logits_with_chunking": True,
        "actor_rollout_ref.actor.use_torch_compile": False,
        "actor_rollout_ref.rollout.tensor_model_parallel_size": 1,
        "actor_rollout_ref.rollout.val_kwargs.n": 16,
        "actor_rollout_ref.rollout.max_num_seqs": 64,
        "actor_rollout_ref.rollout.max_model_len": 10240,
        "actor_rollout_ref.rollout.max_num_batched_tokens": 10240,
        "ray_kwargs.ray_init.num_cpus": 64,
        "+ray_kwargs.ray_init.address": "local",
        "+ray_kwargs.ray_init.include_dashboard": False,
        "+ray_kwargs.ray_init.object_store_memory": 32 * 1024**3,
        "hydra.run.dir": run / "hydra",
    })
    if lr is not None:
        cfg["actor_rollout_ref.actor.optim.lr"] = lr
    if resume_from is not None:
        cfg.update({
            "trainer.resume_mode": "resume_path",
            "trainer.resume_from_path": resume_from,
            "trainer.del_local_ckpt_after_load": False,
            "trainer.save_freq": 10,
            "trainer.max_actor_ckpt_to_keep": "null",
            "actor_rollout_ref.actor.optim.lr_scheduler_type": "constant",
            "actor_rollout_ref.actor.optim.lr_warmup_steps": 0,
            "actor_rollout_ref.actor.optim.override_lr_on_resume": True,
        })
    if cosine_tail:
        if resume_from is None or lr is None:
            raise ValueError("Cosine tail requires a checkpoint and its original peak LR")
        cfg.update({
            "actor_rollout_ref.actor.optim.override_lr_on_resume": False,
            "actor_rollout_ref.actor.optim.lr_scheduler_type": "cosine",
            "actor_rollout_ref.actor.optim.lr_decay_start_step": int(resume_from.name.removeprefix("global_step_")),
            "actor_rollout_ref.actor.optim.min_lr_ratio": 0.1,
            "actor_rollout_ref.actor.optim.num_cycles": 0.5,
        })
    if method != "grpo":
        cfg["actor_rollout_ref.actor.self_distillation.teacher_enable_thinking"] = True
    if method in ("fkl", "rkl"):
        for key, val in {
            "selective_kl_decay_start_step": TRACE_DECAY_START,
            "selective_kl_decay_steps": TRACE_DECAY_END - TRACE_DECAY_START,
            "selective_kl_decay_per_global_step": True,
            "rubric_enable_thinking": False,
            "rubric_api_url": ANNOTATOR,
            "rubric_model": "Qwen3-8B",
            "rubric_qpm": 6000,
            "rubric_max_concurrent": 32,
        }.items():
            cfg["actor_rollout_ref.actor.self_distillation." + key] = val
    if method == "fkl":
        cfg["actor_rollout_ref.actor.self_distillation.span_correct_weight"] = TRACE_KL_WEIGHT
        cfg["actor_rollout_ref.actor.self_distillation.selective_kl_weight"] = 0.0
    elif method == "rkl":
        cfg["actor_rollout_ref.actor.self_distillation.selective_kl_weight"] = TRACE_KL_WEIGHT
    return [sys.executable, "-m", "verl.trainer.main_ppo", "--config-name=" + preset["config"],
            *(f"{key}={val}" for key, val in cfg.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=PRESETS)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--val-samples", type=int, default=128)
    parser.add_argument("--lr", type=float, help="Fresh LR trial with separate metrics and checkpoints")
    parser.add_argument("--trace-schedule", choices=[TRACE_SCHEDULE],
                        help="1.7B FKL/RKL: linear KL decay from step 10 to 40")
    parser.add_argument("--resume-from", type=Path, help="Full post-distillation global_step_N checkpoint")
    parser.add_argument("--cosine-tail", action="store_true", help="Decay the restored LR to 10% over remaining updates")
    parser.add_argument("--print-run-name", action="store_true")
    parser.add_argument("--check", action="store_true", help="Compose Hydra config without starting Ray")
    args = parser.parse_args()
    if args.trace_schedule and args.method not in ("fkl", "rkl"):
        parser.error("--trace-schedule only applies to 1.7B fkl/rkl")
    if args.lr is not None and not 0 < args.lr < 1:
        parser.error("--lr must be in (0, 1)")
    resume_step = None
    if args.resume_from is not None:
        args.resume_from = args.resume_from.resolve()
        suffix = args.resume_from.name.removeprefix("global_step_")
        if not args.resume_from.name.startswith("global_step_") or not suffix.isdecimal():
            parser.error("--resume-from must point to global_step_N")
        resume_step = int(suffix)
        if args.method not in ("fkl", "rkl") or args.lr is None or not TRACE_DECAY_END - 1 <= resume_step < args.steps:
            parser.error("Resume requires a post-distillation TRACE checkpoint, --lr and a later target step")
    if args.cosine_tail and (resume_step is None or resume_step >= args.steps - 1):
        parser.error("--cosine-tail requires a checkpoint with at least two updates remaining")
    run_name = trial_name(args.method, args.lr, resume_step, args.cosine_tail)
    if args.print_run_name:
        print(run_name)
        return
    run = args.out.resolve() / run_name
    model = args.model.resolve()
    cmd = command(args.method, model, run, args.steps, args.val_samples, args.lr, args.resume_from, args.cosine_tail)
    os.chdir(ROOT)
    os.environ.update(EXPERIMENTS[PRESETS[args.method]]["env"])
    os.environ.update(
        PYTHONPATH=str(ROOT), EXPERIMENT=run.name, HF_HUB_OFFLINE="1",
        VERL_FILE_LOGGER_PATH=str(run / "metrics.jsonl"),
        TENSORBOARD_DIR=str(run.parent / "tensorboard" / run.name),
        TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
        HYDRA_FULL_ERROR="1", RAY_DEDUP_LOGS="0", RAY_USAGE_STATS_ENABLED="0",
        VLLM_ATTENTION_BACKEND="FLASH_ATTN", VLLM_USE_V1="1", WANDB_MODE="disabled",
        PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1",
    )
    for key in ("RUBRIC_API_KEY", "RAY_ADDRESS", "MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "RANK"):
        os.environ.pop(key, None)
    if args.check:
        os.execv(sys.executable, cmd + ["--cfg", "job", "--resolve"])

    import pyarrow.parquet as pq

    for split in ("train", "val"):
        meta = pq.ParquetFile(ROOT / f"datasets/openthoughts_math/{split}.parquet").metadata
        if meta.num_rows < (args.steps * 32 if split == "train" else args.val_samples):
            raise RuntimeError(f"Too few {split} rows: {meta.num_rows}")
    if not (model / "config.json").exists():
        raise FileNotFoundError(model)
    if args.resume_from is not None:
        required = [args.resume_from / "data.pt", args.resume_from / "actor/fsdp_config.json"]
        required.extend(
            args.resume_from / "actor" / f"{kind}_world_size_8_rank_{rank}.pt"
            for kind in ("model", "optim", "extra_state") for rank in range(8)
        )
        for path in required:
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"Incomplete resume checkpoint: {path}")
    elif args.method in ("fkl", "rkl"):
        with urllib.request.urlopen(ANNOTATOR + "/models", timeout=10) as resp:
            if "Qwen3-8B" not in {m["id"] for m in json.load(resp)["data"]}:
                raise RuntimeError("Wrong span annotator")
    mem = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    )
    if len(mem.splitlines()) != 8 or max(map(int, mem.splitlines())) >= 2000:
        raise RuntimeError(f"Expected eight idle GPUs, got memory (MiB): {mem}")
    run.mkdir(parents=True, exist_ok=True)
    if (run / "metrics.jsonl").exists() or (run.parent / "checkpoints" / run.name).exists():
        raise FileExistsError(f"Refusing to overwrite {run}; use a new --out")
    (run / "args.json").write_text(json.dumps(cmd, indent=2))
    os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
