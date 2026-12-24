# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Single Process Actor
"""

import logging
import os
from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.tensor import DTensor

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, compute_self_distillation_loss, get_policy_loss_fn, kl_penalty
from verl.utils.attention_utils import index_first_axis, pad_input, rearrange, unpad_input
from verl.utils.device import get_device_id, get_device_name
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.profiler import GPUMemoryLogger
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import prepare_dynamic_batch, restore_dynamic_batch
from verl.utils.torch_dtypes import PrecisionType
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outputs_and_unpad, slice_input_tensor, ulysses_pad, ulysses_pad_and_slice_inputs
from verl.workers.actor import BasePPOActor
from verl.workers.config import ActorConfig

__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class TrustRegionTeacher(nn.Module):
    def __init__(self, ref_module: nn.Module, student_module: nn.Module, mix_coef: float) -> None:
        super().__init__()
        self.ref_module = ref_module
        self.student_module = student_module
        self.mix_coef = float(mix_coef)

    @property
    def config(self):
        # Sequence parallelism inspects the wrapped HF config before slicing inputs.
        return getattr(self.ref_module, "module", self.ref_module).config

    def forward(self, *args, **kwargs):
        ref_out = self.ref_module(*args, **kwargs)
        if self.mix_coef == 0.0:
            return ref_out
        student_out = self.student_module(*args, **kwargs)
        ref_logits = ref_out.logits if hasattr(ref_out, "logits") else ref_out[0]
        student_logits = student_out.logits if hasattr(student_out, "logits") else student_out[0]
        logits = torch.lerp(ref_logits, student_logits, self.mix_coef)
        return SimpleNamespace(logits=logits)


class DataParallelPPOActor(BasePPOActor):
    """FSDP DataParallel PPO Actor or Ref worker

    Args:
        config (ActorConfig): Actor config
        actor_module (nn.Module): Actor or ref module
        actor_optimizer (torch.optim.Optimizer, optional): Actor optimizer. Defaults to None.
    """

    def __init__(self, config: ActorConfig, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        self.teacher_module: Optional[nn.Module] = None
        role = "Ref" if actor_optimizer is None else "Actor"

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        self.use_dynamic_bsz = self.config.get("use_dynamic_bsz", False)

        self.use_prefix_grouper = self.config.get("use_prefix_grouper", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_prefix_grouper={self.use_prefix_grouper}")

        if self.config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits

        self.compute_entropy_from_logits = (
            torch.compile(entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  # use torch compile by default
            else entropy_from_logits
        )
        self.device_name = get_device_name()
        self.param_dtype = PrecisionType.to_dtype(self.config.fsdp_config.get("dtype", "bfloat16"))
        if self.param_dtype == torch.float16:
            from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

            self.scaler = ShardedGradScaler(growth_interval=400)
        else:
            self.scaler = None

        # Sum of squared probabilities computation (for optimal_token_baseline)
        # Only initialize if calculate_sum_pi_squared config is enabled
        if self.config.get("calculate_sum_pi_squared", False):
            self.calculate_sum_pi_squared_from_logits = (
                torch.compile(verl_F.calculate_sum_pi_squared_from_logits, dynamic=True)
                if self.config.get("use_torch_compile", True)
                else verl_F.calculate_sum_pi_squared_from_logits
            )
            assert not (self.use_fused_kernels or self.use_prefix_grouper), (
                "calculate_sum_pi_squared is not supported with "
                f"{self.use_fused_kernels=} or {self.use_prefix_grouper=} for now."
            )

    def _update_teacher(self) -> None:
        self_distillation_cfg = getattr(self.config, "self_distillation", None)
        loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
        if not self_distillation_cfg or loss_mode not in ("sdpo", "rlsd", "selective"):
            return

        teacher_regularization = getattr(self_distillation_cfg, "teacher_regularization", "ema")

        # Periodic full sync (copy student -> teacher every N steps)
        # Supported by: rlsd, selective
        if loss_mode in ("rlsd", "selective"):
            sync_interval = getattr(self_distillation_cfg, "teacher_sync_interval", 0)
            if sync_interval > 0 and self.teacher_module is not None and self.teacher_module is not self.actor_module:
                if not hasattr(self, "_teacher_sync_counter"):
                    self._teacher_sync_counter = 0
                self._teacher_sync_counter += 1
                if self._teacher_sync_counter % sync_interval == 0:
                    with torch.no_grad():
                        for teacher_param, student_param in zip(
                            self.teacher_module.parameters(),
                            self.actor_module.parameters(),
                        ):
                            teacher_param.data.copy_(student_param.data.to(device=teacher_param.device))
            if loss_mode == "rlsd":
                return

        # SDPO: EMA teacher update
        if teacher_regularization != "ema":
            return
        update_rate = getattr(self_distillation_cfg, "teacher_update_rate", 0.0)
        if update_rate == 0.0:
            return
        if self.teacher_module is None or self.teacher_module is self.actor_module:
            raise ValueError("EMA teacher requires a separate teacher_module in the actor worker.")
        with torch.no_grad():
            for teacher_param, student_param in zip(
                self.teacher_module.parameters(),
                self.actor_module.parameters(),
            ):
                student_data = student_param.data.to(device=teacher_param.device)
                teacher_param.data.mul_(1.0 - update_rate).add_(student_data, alpha=update_rate)

    @staticmethod
    def _has_non_empty_multi_modal_inputs(multi_modal_inputs) -> bool:
        if multi_modal_inputs is None:
            return False
        for inputs in multi_modal_inputs:
            if inputs is None:
                continue
            inputs = getattr(inputs, "data", inputs)
            if isinstance(inputs, dict):
                if not inputs:
                    continue
                for value in inputs.values():
                    if value is None:
                        continue
                    if isinstance(value, torch.Tensor) and value.numel() == 0:
                        continue
                    return True
            else:
                return True
        return False

    def _forward_micro_batch(
        self,
        micro_batch: dict[str, torch.Tensor],
        temperature: float,
        calculate_entropy: bool = False,
        return_all_logps: bool = False,
        distill_topk: Optional[int] = None,
        topk_indices: Optional[torch.Tensor] = None,
        module: Optional[nn.Module] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Returns:
            dict[str, torch.Tensor]:
                log_probs: (bs, response_len)
                if calculate_entropy is True:
                    entropys: (bs, response_len)
                if calculate_sum_pi_squared is False:
                    sum_pi_squared: (bs, response_len)
                if distill_topk or topk_indices is set:
                    topk_logps: (bs, response_len, k)
                    topk_indices: (bs, response_len, k)
        """
        calculate_sum_pi_squared = self.config.get("calculate_sum_pi_squared", False)
        sum_pi_squared_checkpointing = self.config.get("sum_pi_squared_checkpointing", False)
        use_topk = distill_topk is not None or topk_indices is not None
        compute_all_logps = return_all_logps and not use_topk
        return_topk_indices = use_topk and topk_indices is None
        if (return_all_logps or use_topk) and self.use_fused_kernels:
            raise ValueError("Logit distillation requires disabling fused kernels.")

        model = module or self.actor_module

        # PrefixGrouper path for shared-prefix optimization
        if self.use_prefix_grouper:
            can_use_pg = (
                not self.use_remove_padding
                and not self.use_ulysses_sp
                and not self.use_fused_kernels
                and not self.use_dynamic_bsz
                and not return_all_logps
                and not use_topk
            )
            if can_use_pg and "response_mask" in micro_batch and "uid" in micro_batch:
                from verl.trainer.ppo.prefix_grouper_utils import forward_micro_batch_with_prefix_grouper

                return forward_micro_batch_with_prefix_grouper(
                    micro_batch=micro_batch,
                    model=model,
                    temperature=temperature,
                    calculate_entropy=calculate_entropy,
                    device_name=self.device_name,
                    param_dtype=self.param_dtype,
                    use_chunking_entropy=self.config.get("entropy_from_logits_with_chunking", False),
                )

        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch.keys():
            from verl.utils.model import extract_multi_modal_inputs

            multi_modal_inputs = extract_multi_modal_inputs(micro_batch["multi_modal_inputs"])

        with torch.autocast(device_type=self.device_name, dtype=self.param_dtype):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 4, seqlen) -> (4, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(
                    input_ids.unsqueeze(-1), attention_mask
                )  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = (
                        index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                        .transpose(0, 1)
                        .unsqueeze(1)
                    )  # (4, bsz, seqlen) -> (4, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(
                        rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                    ).transpose(0, 1)

                is_mask_all_zero = attention_mask.sum() == 0
                if is_mask_all_zero:
                    input_ids_rmpad = torch.zeros(
                        (1, self.ulysses_sequence_parallel_size),
                        device=input_ids.device,
                        dtype=input_ids.dtype,
                    )
                    if position_ids.dim() == 3:
                        position_ids_rmpad = torch.zeros(
                            (position_ids.shape[0], 1, self.ulysses_sequence_parallel_size),
                            device=position_ids.device,
                            dtype=position_ids.dtype,
                        )
                    else:
                        position_ids_rmpad = torch.zeros(
                            (1, self.ulysses_sequence_parallel_size),
                            device=position_ids.device,
                            dtype=position_ids.dtype,
                        )

                if "image_bound" in multi_modal_inputs:
                    from verl.utils.dataset.vision_utils import process_multi_modal_inputs_for_minicpmo

                    multi_modal_inputs = process_multi_modal_inputs_for_minicpmo(
                        input_ids, attention_mask, position_ids, cu_seqlens, multi_modal_inputs
                    )

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    is_vlm_model = hasattr(
                        getattr(model, "module", model).config,
                        "vision_config",
                    )
                    if is_vlm_model:
                        # vlm model's inputs will be sliced after embedding
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = model(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)

                else:
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)
                    all_logps_rmpad = torch.log_softmax(logits_rmpad, dim=-1) if compute_all_logps else None

                    # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                    inplace_backward = True
                    if calculate_entropy:
                        inplace_backward = False
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    # compute entropy
                    if calculate_entropy:
                        # ((total_nnz / sp) + pad)
                        entropy_rmpad = (
                            self.compute_entropy_from_logits(logits_rmpad)
                            if not self.config.entropy_checkpointing
                            else torch.utils.checkpoint.checkpoint(self.compute_entropy_from_logits, logits_rmpad)
                        )

                    if use_topk:
                        if topk_indices is None:
                            topk = min(distill_topk, logits_rmpad.shape[-1])
                            topk_logits_rmpad, topk_indices_rmpad = torch.topk(logits_rmpad, topk, dim=-1)
                        else:
                            topk = topk_indices.size(-1)
                            full_topk_indices = torch.zeros(
                                batch_size,
                                seqlen,
                                topk,
                                device=topk_indices.device,
                                dtype=topk_indices.dtype,
                            )
                            full_topk_indices[:, -response_length - 1 : -1, :] = topk_indices
                            topk_indices_rmpad = index_first_axis(
                                rearrange(full_topk_indices, "b s k -> (b s) k"), indices
                            )
                            if self.use_ulysses_sp:
                                topk_indices_rmpad = slice_input_tensor(
                                    topk_indices_rmpad.unsqueeze(0), dim=1, padding=True
                                ).squeeze(0)
                            topk_logits_rmpad = torch.gather(logits_rmpad, dim=-1, index=topk_indices_rmpad)
                        logsumexp_rmpad = torch.logsumexp(logits_rmpad, dim=-1, keepdim=True)
                        topk_logps_rmpad = topk_logits_rmpad - logsumexp_rmpad

                    # Compute sum_pi_squared if requested (for optimal_token_baseline)
                    if calculate_sum_pi_squared:
                        sum_pi_squared_rmpad = (
                            self.calculate_sum_pi_squared_from_logits(logits_rmpad)
                            if not sum_pi_squared_checkpointing
                            else torch.utils.checkpoint.checkpoint(
                                self.calculate_sum_pi_squared_from_logits, logits_rmpad
                            )
                        )

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outputs_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outputs_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                    if use_topk:
                        topk_logps_rmpad = gather_outputs_and_unpad(
                            topk_logps_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                        if return_topk_indices:
                            topk_indices_rmpad = gather_outputs_and_unpad(
                                topk_indices_rmpad,
                                gather_dim=0,
                                unpad_dim=0,
                                padding_size=pad_size,
                            )
                    if calculate_sum_pi_squared:
                        sum_pi_squared_rmpad = gather_outputs_and_unpad(
                            sum_pi_squared_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size
                        )

                if is_mask_all_zero:
                    log_probs = log_probs[:0]
                    if calculate_entropy:
                        entropy_rmpad = entropy_rmpad[:0]
                    if compute_all_logps:
                        all_logps_rmpad = all_logps_rmpad[:0]
                    if use_topk:
                        topk_logps_rmpad = topk_logps_rmpad[:0]
                        if return_topk_indices:
                            topk_indices_rmpad = topk_indices_rmpad[:0]

                # pad back to (bsz, seqlen)
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                if calculate_sum_pi_squared:
                    full_sum_pi_squared = pad_input(
                        hidden_states=sum_pi_squared_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                if compute_all_logps:
                    full_all_logps = pad_input(
                        hidden_states=all_logps_rmpad,
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                if use_topk:
                    full_topk_logps = pad_input(
                        hidden_states=topk_logps_rmpad,
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                    if return_topk_indices:
                        full_topk_indices = pad_input(
                            hidden_states=topk_indices_rmpad,
                            indices=indices,
                            batch=batch_size,
                            seqlen=seqlen,
                        )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )

                # only return response part:
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                if calculate_sum_pi_squared:
                    # (bsz, response_length)
                    sum_pi_squared = full_sum_pi_squared.squeeze(-1)[:, -response_length - 1 : -1]
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                if compute_all_logps:
                    all_logps = full_all_logps[:, -response_length - 1 : -1, :]
                if use_topk:
                    topk_logps = full_topk_logps[:, -response_length - 1 : -1, :]
                    if return_topk_indices:
                        topk_indices = full_topk_indices[:, -response_length - 1 : -1, :]

            else:  # not using rmpad and no ulysses sp
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

                else:
                    logits = output.logits

                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    if compute_all_logps:
                        all_logps = torch.log_softmax(logits, dim=-1)
                    if use_topk:
                        if topk_indices is None:
                            topk = min(distill_topk, logits.size(-1))
                            topk_logits, topk_indices = torch.topk(logits, topk, dim=-1)
                        else:
                            topk_logits = torch.gather(logits, dim=-1, index=topk_indices)
                        logsumexp = torch.logsumexp(logits, dim=-1, keepdim=True)
                        topk_logps = topk_logits - logsumexp
                    if calculate_entropy:
                        if not self.config.entropy_checkpointing:
                            entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)
                        else:
                            entropy = torch.utils.checkpoint.checkpoint(verl_F.entropy_from_logits, logits)
                    # Compute sum_pi_squared if requested (for optimal_token_baseline)
                    if calculate_sum_pi_squared:
                        sum_pi_squared = (
                            self.calculate_sum_pi_squared_from_logits(logits)
                            if not sum_pi_squared_checkpointing
                            else torch.utils.checkpoint.checkpoint(self.calculate_sum_pi_squared_from_logits, logits)
                        )

            outputs = {"log_probs": log_probs}
            if calculate_entropy:
                outputs["entropys"] = entropy
            if calculate_sum_pi_squared:
                outputs["sum_pi_squared"] = sum_pi_squared
            if compute_all_logps:
                outputs["all_logps"] = all_logps
            if use_topk:
                outputs["topk_logps"] = topk_logps
                if return_topk_indices:
                    outputs["topk_indices"] = topk_indices
            return outputs

    def _optimizer_step(self):
        assert self.config.grad_clip is not None
        if self.scaler is not None:
            self.scaler.unscale_(self.actor_optimizer)
        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        if isinstance(grad_norm, DTensor):
            grad_norm = grad_norm.full_tensor()

        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
            return grad_norm

        if self.scaler is not None:
            self.scaler.step(self.actor_optimizer)
            self.scaler.update()
        else:
            self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy: bool = False) -> dict[str, torch.Tensor]:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            dict[str, torch.Tensor]: a dict containing keys
                - ``log_probs``: tensor of shape [batch_size, response_length]. torch.float32.
                - ``entropys``: tensor of shape [batch_size, response_length]. torch.float32.
                - ``sum_pi_squared``: tensor of shape [batch_size, response_length]. torch.float32.
        """
        calculate_sum_pi_squared = self.config.get("calculate_sum_pi_squared", False)

        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]
        pad_token_id = data.meta_info.get("pad_token_id", 0)
        has_multi_modal_inputs = self._has_non_empty_multi_modal_inputs(
            data.non_tensor_batch.get("multi_modal_inputs")
        )

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []
        if self.use_prefix_grouper:
            select_keys += [k for k in ["prompts", "response_mask"] if k in data.batch]
            if "uid" in data.non_tensor_batch:
                non_tensor_select_keys.append("uid")

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        if use_dynamic_bsz:
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, batch_idx_list = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            micro_batches = data.split(micro_batch_size)

        log_probs_lst = []
        entropy_lst = []
        sum_pi_squared_lst = []
        for micro_batch in micro_batches:
            micro_batch = micro_batch.to(get_device_id())
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch, "pad_token_id": pad_token_id}
            with torch.no_grad():
                outputs = self._forward_micro_batch(
                    model_inputs, temperature=temperature, calculate_entropy=calculate_entropy
                )
            log_probs_lst.append(outputs["log_probs"])
            if calculate_entropy:
                entropy_lst.append(outputs["entropys"])
            if calculate_sum_pi_squared:
                sum_pi_squared_lst.append(outputs["sum_pi_squared"])

        log_probs = torch.concat(log_probs_lst, dim=0)
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
        if calculate_sum_pi_squared:
            sum_pi_squared = torch.concat(sum_pi_squared_lst, dim=0)

        if use_dynamic_bsz:
            log_probs = restore_dynamic_batch(log_probs, batch_idx_list)
            if calculate_entropy:
                entropys = restore_dynamic_batch(entropys, batch_idx_list)
            if calculate_sum_pi_squared:
                sum_pi_squared = restore_dynamic_batch(sum_pi_squared, batch_idx_list)

        outputs = {"log_probs": log_probs}
        if calculate_entropy:
            outputs["entropys"] = entropys
        if calculate_sum_pi_squared:
            outputs["sum_pi_squared"] = sum_pi_squared
        return outputs

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        pad_token_id = data.meta_info.get("pad_token_id", 0)
        loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")

        self_distillation_enabled = loss_mode == "sdpo"
        rlsd_enabled = loss_mode == "rlsd"
        selective_enabled = loss_mode == "selective"
        self_distillation_cfg = getattr(self.config, "self_distillation", None)

        # Check if selective KL decay is complete — if so, fall back to pure GRPO.
        # We detect this by checking whether teacher data is present in the batch
        # (ray_trainer skips building teacher data when decay is complete).
        selective_decay_complete = False
        if selective_enabled:
            teacher_keys_present = "teacher_input_ids" in data.batch.keys()
            if not teacher_keys_present:
                selective_decay_complete = True
                selective_enabled = False
            elif getattr(self_distillation_cfg, "selective_kl_decay_per_global_step", False):
                # Both the teacher-skip check and the span loss read this counter.
                # The trainer's step is 1-based and survives checkpoint restores.
                self._selective_kl_decay_counter = data.meta_info.get(
                    "global_steps", getattr(self, "_selective_kl_decay_counter", 1)
                )

        teacher_context_required = self_distillation_enabled or rlsd_enabled or selective_enabled
        if teacher_context_required:
            teacher_required_keys = {
                "teacher_input_ids",
                "teacher_attention_mask",
                "teacher_position_ids",
                "self_distillation_mask",
            }
            assert teacher_required_keys.issubset(set(data.batch.keys())), f"Missing required keys: {teacher_required_keys - set(data.batch.keys())}"

        select_keys = [
            "responses",
            "response_mask",
            "input_ids",
            "attention_mask",
            "position_ids",
            "old_log_probs",
            "advantages",
        ]
        if self.use_prefix_grouper and "prompts" in data.batch.keys():
            select_keys.append("prompts")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        if teacher_context_required:
            select_keys.extend(list(teacher_required_keys))
        # Include span-guided selective masks if present
        if "span_mask" in data.batch.keys():
            select_keys.append("span_mask")
        if "span_weights" in data.batch.keys():
            select_keys.append("span_weights")
        if "span_is_wrong" in data.batch.keys():
            select_keys.append("span_is_wrong")
        # Include pre-computed IS weights if present in batch
        # Weights are computed centrally in trainer and added to batch when algorithm.rollout_is=True
        if "rollout_is_weights" in data.batch.keys():
            select_keys.append("rollout_is_weights")
        # Include rollout_log_probs for computing rollout_corr metrics in bypass mode
        if "rollout_log_probs" in data.batch.keys():
            select_keys.append("rollout_log_probs")

        has_multi_modal_inputs = self._has_non_empty_multi_modal_inputs(
            data.non_tensor_batch.get("multi_modal_inputs")
        )
        non_tensor_select_keys = []
        if has_multi_modal_inputs:
            non_tensor_select_keys.append("multi_modal_inputs")
        if self.use_prefix_grouper and "uid" in data.non_tensor_batch.keys():
            non_tensor_select_keys.append("uid")

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        mini_batches = data.split(self.config.ppo_mini_batch_size)

        on_policy = len(mini_batches) == 1 and self.config.ppo_epochs == 1

        metrics = {
            "actor/pg_loss": 0.0,
            "actor/kl_loss": 0.0,
        }
        did_update = False
        for _ in range(self.config.ppo_epochs):
            for batch_idx, mini_batch in enumerate(mini_batches):
                if self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = prepare_dynamic_batch(mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = (
                        self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    )
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()

                for micro_batch in micro_batches:
                    micro_batch = micro_batch.to(get_device_id())
                    micro_batch_metrics = {}
                    model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch, "pad_token_id": pad_token_id}
                    response_mask = model_inputs["response_mask"]
                    old_log_prob = model_inputs["old_log_probs"]
                    advantages = model_inputs["advantages"]

                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    calculate_entropy = self.config.calculate_entropy or (entropy_coeff != 0)
                    self_distillation_mask = model_inputs.get("self_distillation_mask") if self_distillation_enabled else None
                    if self_distillation_enabled:
                        assert not has_multi_modal_inputs, "Multi-modal inputs are not supported for distillation"

                    if self.config.use_dynamic_bsz:
                        loss_scale_factor = response_mask.shape[0] / self.config.ppo_mini_batch_size
                    else:
                        loss_scale_factor = 1 / self.gradient_accumulation

                    teacher_regularization = self_distillation_cfg.get("teacher_regularization", "ema")
                    if teacher_regularization == "trust-region" and self.use_fused_kernels:
                        raise ValueError("trust-region teacher requires disabling fused kernels to access logits.")
                    # all return: (bsz, response_length)
                    return_all_logps = self_distillation_cfg.full_logit_distillation and not self_distillation_cfg.distillation_topk
                    distill_topk = self_distillation_cfg.distillation_topk if self_distillation_cfg.full_logit_distillation else None
                    # Span KL gathers the student's logits on the teacher support below.
                    # Neither that path nor GRPO consumes the first forward's top-k.
                    if not teacher_context_required or (
                        selective_enabled and "span_mask" in model_inputs
                        and self_distillation_cfg.span_wrong_multiplier_mode in ("jsd", "reverse_kl")
                    ):
                        return_all_logps = False
                        distill_topk = None
                    outputs = self._forward_micro_batch(
                        model_inputs,
                        temperature=temperature,
                        calculate_entropy=calculate_entropy,
                        return_all_logps=return_all_logps,
                        distill_topk=distill_topk,
                    )
                    log_prob = outputs["log_probs"]
                    entropy = outputs["entropys"] if calculate_entropy else None
                    student_all_logps = outputs.get("all_logps") if return_all_logps else None
                    student_topk_logps = outputs.get("topk_logps") if distill_topk else None
                    student_topk_indices = outputs.get("topk_indices") if distill_topk else None

                    # for fully_async_policy
                    if hasattr(self.config, "use_rollout_log_probs") and self.config.use_rollout_log_probs:
                        old_log_prob = model_inputs["old_log_probs"]
                    else:
                        if on_policy:
                            old_log_prob = log_prob.detach()
                        else:
                            old_log_prob = model_inputs["old_log_probs"]

                    # vanilla -> verl.trainer.ppo.core_algos.compute_policy_loss_vanilla

                    # Extract pre-computed rollout correction weights if present
                    # Weights are computed centrally in trainer and added when algorithm.rollout_is=True
                    rollout_is_weights = model_inputs.get("rollout_is_weights", None)

                    if self_distillation_enabled:
                        teacher_inputs = {
                            "responses": model_inputs["responses"],
                            "input_ids": model_inputs["teacher_input_ids"],
                            "attention_mask": model_inputs["teacher_attention_mask"],
                            "position_ids": model_inputs["teacher_position_ids"],
                        }
                        teacher_model = self.teacher_module or self.actor_module
                        if teacher_regularization == "trust-region" and (
                            self.teacher_module is None or self.teacher_module is self.actor_module
                        ):
                            raise ValueError("trust-region teacher requires a separate teacher_module in the actor worker.")
                        # Calculate teacher entropy if entropy-aware weighting is enabled
                        teacher_entropy_enabled = getattr(self_distillation_cfg, "entropy_weight_beta", None) is not None
                        with torch.no_grad():
                            teacher_outputs = self._forward_micro_batch(
                                teacher_inputs,
                                temperature=temperature,
                                calculate_entropy=teacher_entropy_enabled,
                                return_all_logps=return_all_logps,
                                distill_topk=distill_topk,
                                topk_indices=student_topk_indices,
                                module=teacher_model,
                            )
                        teacher_log_prob = teacher_outputs["log_probs"]
                        teacher_all_logps = teacher_outputs.get("all_logps") if return_all_logps else None
                        teacher_topk_logps = teacher_outputs.get("topk_logps") if distill_topk else None
                        teacher_entropy_tensor = teacher_outputs.get("entropys") if teacher_entropy_enabled else None
                        distill_loss, distill_metrics = compute_self_distillation_loss(
                            student_log_probs=log_prob,
                            teacher_log_probs=teacher_log_prob,
                            response_mask=response_mask,
                            self_distillation_config=self_distillation_cfg,
                            old_log_probs=old_log_prob,
                            student_all_log_probs=student_all_logps,
                            teacher_all_log_probs=teacher_all_logps,
                            student_topk_log_probs=student_topk_logps,
                            teacher_topk_log_probs=teacher_topk_logps,
                            self_distillation_mask=self_distillation_mask,
                            loss_agg_mode=loss_agg_mode,
                            rollout_is_weights=rollout_is_weights,
                            teacher_entropy=teacher_entropy_tensor,
                        )

                        distill_metrics["self_distillation/empty_target_batch"] = float(self_distillation_mask.sum().item() == 0)

                        # Hybrid loss: for correct rollouts (mask=0), compute GRPO policy loss
                        hybrid_grpo = getattr(self_distillation_cfg, "hybrid_grpo_for_correct", False)
                        if hybrid_grpo and self_distillation_mask is not None:
                            correct_mask = (1.0 - self_distillation_mask).unsqueeze(1)  # (bsz, 1)
                            has_correct = correct_mask.sum().item() > 0
                            if has_correct:
                                # Compute GRPO loss on correct rollouts only
                                grpo_loss_mask = response_mask * correct_mask
                                grpo_loss_fn = get_policy_loss_fn("vanilla")
                                grpo_loss, grpo_metrics = grpo_loss_fn(
                                    old_log_prob=old_log_prob,
                                    log_prob=log_prob,
                                    advantages=advantages,
                                    response_mask=grpo_loss_mask,
                                    loss_agg_mode=loss_agg_mode,
                                    config=self.config,
                                    rollout_is_weights=rollout_is_weights,
                                )
                                # Combine: distill_loss (wrong) + grpo_loss (correct)
                                pg_loss = distill_loss + grpo_loss
                                distill_metrics["self_distillation/hybrid_grpo_loss"] = grpo_loss.detach().item()
                                distill_metrics["self_distillation/hybrid_distill_loss"] = distill_loss.detach().item()
                            else:
                                pg_loss = distill_loss
                                distill_metrics["self_distillation/hybrid_grpo_loss"] = 0.0
                                distill_metrics["self_distillation/hybrid_distill_loss"] = distill_loss.detach().item()
                            distill_metrics["self_distillation/correct_rollout_fraction"] = correct_mask.mean().item()
                        else:
                            pg_loss = distill_loss

                        pg_metrics = distill_metrics
                        micro_batch_metrics.update(pg_metrics)
                    elif rlsd_enabled:
                        # RLSD: use teacher logprob difference to reweight token-level advantage
                        self_distillation_mask = model_inputs["self_distillation_mask"]
                        teacher_inputs = {
                            "responses": model_inputs["responses"],
                            "input_ids": model_inputs["teacher_input_ids"],
                            "attention_mask": model_inputs["teacher_attention_mask"],
                            "position_ids": model_inputs["teacher_position_ids"],
                        }
                        teacher_model = self.teacher_module or self.actor_module
                        with torch.no_grad():
                            teacher_outputs = self._forward_micro_batch(
                                teacher_inputs,
                                temperature=temperature,
                                calculate_entropy=False,
                                return_all_logps=False,
                                module=teacher_model,
                            )
                        teacher_log_prob = teacher_outputs["log_probs"]

                        # Token-level privileged gain: how much better teacher is than student
                        privileged_gain = (teacher_log_prob - log_prob).detach()  # (bsz, response_len)

                        # Only apply to samples with valid teacher context (has correct sibling)
                        has_teacher = self_distillation_mask.unsqueeze(1)  # (bsz, 1)

                        # Construct positive token weights from privileged gain
                        # For positive advantage (correct direction): amplify tokens where teacher is better
                        # For negative advantage (wrong direction): amplify tokens where teacher disagrees most
                        seq_adv_sign = (advantages * response_mask).sum(dim=-1, keepdim=True).sign()  # (bsz, 1)

                        # Token weight = |privileged_gain| when advantage direction aligns with teacher improvement
                        token_magnitude = privileged_gain.clamp(min=0.0)  # only positive gain (teacher > student)

                        # Normalize token weights per sequence to preserve overall advantage scale
                        token_weight_sum = (token_magnitude * response_mask).sum(dim=-1, keepdim=True).clamp(min=1e-8)
                        response_token_count = response_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
                        normalized_token_weights = token_magnitude / token_weight_sum * response_token_count

                        # RLSD mixing: blend uniform weights with teacher-informed weights
                        # Support linear decay of mix coefficient over training
                        rlsd_cfg = self_distillation_cfg
                        base_mix_coef = getattr(rlsd_cfg, "rlsd_mix_coef", 1.0) if rlsd_cfg else 1.0
                        decay_steps = getattr(rlsd_cfg, "rlsd_mix_decay_steps", 0) if rlsd_cfg else 0
                        if decay_steps > 0:
                            if not hasattr(self, "_rlsd_step_counter"):
                                self._rlsd_step_counter = 0
                            progress = min(self._rlsd_step_counter / max(decay_steps, 1), 1.0)
                            rlsd_mix_coef = base_mix_coef * (1.0 - progress)
                        else:
                            rlsd_mix_coef = base_mix_coef
                        uniform_weights = torch.ones_like(normalized_token_weights)
                        blended_weights = (1.0 - rlsd_mix_coef) * uniform_weights + rlsd_mix_coef * normalized_token_weights

                        # Only apply reweighting to samples with teacher context
                        final_weights = torch.where(has_teacher > 0, blended_weights, uniform_weights)

                        # Reweight advantages
                        reweighted_advantages = advantages * final_weights

                        # Use standard GRPO loss with reweighted advantages
                        policy_loss_fn = get_policy_loss_fn("vanilla")
                        pg_loss, pg_metrics = policy_loss_fn(
                            old_log_prob=old_log_prob,
                            log_prob=log_prob,
                            advantages=reweighted_advantages,
                            response_mask=response_mask,
                            loss_agg_mode=loss_agg_mode,
                            config=self.config,
                            rollout_is_weights=rollout_is_weights,
                        )

                        # Log RLSD-specific metrics
                        valid_mask = has_teacher * response_mask
                        valid_count = valid_mask.sum().clamp(min=1.0)
                        pg_metrics["rlsd/privileged_gain_mean"] = (privileged_gain * valid_mask).sum().item() / valid_count.item()
                        pg_metrics["rlsd/token_weight_std"] = (final_weights * response_mask).std().item()
                        pg_metrics["rlsd/teacher_coverage"] = self_distillation_mask.mean().item()
                        pg_metrics["rlsd/mix_coef"] = rlsd_mix_coef
                        micro_batch_metrics.update(pg_metrics)
                    elif selective_enabled:
                        # ============================================================
                        # Selective Distillation: token-level hybrid guidance + GRPO
                        # Supports two modes:
                        #   1. Span-guided: API-located spans determine mask/weights
                        #   2. Legacy: logprob divergence determines token selection
                        # ============================================================
                        selective_cfg = self_distillation_cfg
                        self_distillation_mask = model_inputs["self_distillation_mask"]
                        use_span_guided = "span_mask" in model_inputs

                        # --- Skip teacher forward when all KL weights have decayed to 0 ---
                        _skip_teacher = False
                        if use_span_guided:
                            _shared_steps = getattr(selective_cfg, 'selective_kl_decay_steps', 0)
                            _shared_start = getattr(selective_cfg, 'selective_kl_decay_start_step', 0)
                            _w_steps = getattr(selective_cfg, 'selective_kl_decay_steps_wrong', None) or _shared_steps
                            _w_start = getattr(selective_cfg, 'selective_kl_decay_start_step_wrong', None)
                            _w_start = _w_start if _w_start is not None else _shared_start
                            _c_steps = getattr(selective_cfg, 'selective_kl_decay_steps_correct', None) or _shared_steps
                            _c_start = getattr(selective_cfg, 'selective_kl_decay_start_step_correct', None)
                            _c_start = _c_start if _c_start is not None else _shared_start
                            _has_any_decay = _w_steps > 0 or _c_steps > 0
                            if _has_any_decay:
                                _cur = getattr(self, '_selective_kl_decay_counter', 0)
                                _w_dp = min(max(_cur - _w_start, 0) / max(_w_steps, 1), 1.0) if _cur >= _w_start and _w_steps > 0 else 0.0
                                _c_dp = min(max(_cur - _c_start, 0) / max(_c_steps, 1), 1.0) if _cur >= _c_start and _c_steps > 0 else 0.0
                                _base_w = getattr(selective_cfg, 'selective_kl_weight', 1.0)
                                _corr_m = getattr(selective_cfg, 'span_correct_mode', None)
                                _corr_w = getattr(selective_cfg, 'span_correct_weight', 0.5) if _corr_m else 0.0
                                if (_base_w * (1.0 - _w_dp) + _corr_w * (1.0 - _c_dp)) < 1e-9:
                                    _skip_teacher = True

                        if _skip_teacher:
                            # All KL weights decayed to 0 — pure GRPO, no teacher needed
                            pg_loss_fn = get_policy_loss_fn('vanilla')
                            pg_loss, _ = pg_loss_fn(
                                old_log_prob=old_log_prob,
                                log_prob=log_prob,
                                advantages=advantages,
                                response_mask=response_mask,
                                loss_agg_mode='token-mean',
                                config=self.config,
                                rollout_is_weights=rollout_is_weights,
                            )
                            logprob_diff = torch.zeros_like(log_prob)
                            _wm = getattr(selective_cfg, 'span_wrong_multiplier_mode', 'relu')
                            pg_metrics = {
                                "selective/span_loss": 0.0,
                                "selective/wrong_span_loss": 0.0,
                                "selective/correct_span_loss": 0.0,
                                "selective/grpo_loss": pg_loss.detach().item(),
                                "selective/combined_loss": pg_loss.detach().item(),
                                "selective/span_weight_effective": 0.0,
                                "selective/correct_weight_effective": 0.0,
                                "selective/selected_token_fraction": 0.0,
                                "selective/wrong_span_token_fraction": 0.0,
                                "selective/correct_span_token_fraction": 0.0,
                                "selective/teacher_coverage": 0.0,
                                "selective/span_guided": 1.0,
                                "selective/bidirectional": 1.0 if _corr_m else 0.0,
                                "selective/span_mode": {"jsd": 1.0, "reverse_kl": 2.0}.get(_wm, 0.0),
                                "selective/mean_privileged_gain": 0.0,
                                "selective/mean_span_weight": 0.0,
                                "selective/teacher_forward_skipped": 1.0,
                            }
                            micro_batch_metrics.update(pg_metrics)
                        else:
                            # --- Teacher forward ---
                            teacher_inputs = {
                                "responses": model_inputs["responses"],
                                "input_ids": model_inputs["teacher_input_ids"],
                                "attention_mask": model_inputs["teacher_attention_mask"],
                                "position_ids": model_inputs["teacher_position_ids"],
                            }
                            teacher_model = self.teacher_module or self.actor_module
                            entropy_gate_threshold = getattr(selective_cfg, "entropy_gate_threshold", None)
                            entropy_weight_beta = getattr(selective_cfg, "entropy_weight_beta", None)
                            need_teacher_entropy = entropy_gate_threshold is not None or entropy_weight_beta is not None
                            return_all_logps_sel = selective_cfg.full_logit_distillation and not selective_cfg.distillation_topk
                            distill_topk_sel = selective_cfg.distillation_topk if selective_cfg.full_logit_distillation else None

                            # Check if JSD mode needs teacher's own top-k (not student's)
                            span_mode_for_topk = getattr(selective_cfg, "span_wrong_multiplier_mode", "relu")
                            use_teacher_topk = (use_span_guided and span_mode_for_topk in ("jsd", "reverse_kl"))

                            with torch.no_grad():
                                teacher_outputs = self._forward_micro_batch(
                                    teacher_inputs,
                                    temperature=temperature,
                                    calculate_entropy=need_teacher_entropy,
                                    return_all_logps=return_all_logps_sel,
                                    distill_topk=distill_topk_sel,
                                    # JSD mode: don't pass student indices → teacher returns its own top-k
                                    topk_indices=None if use_teacher_topk else student_topk_indices,
                                    module=teacher_model,
                                )
                            teacher_log_prob = teacher_outputs["log_probs"]
                            teacher_entropy_tensor = teacher_outputs.get("entropys") if need_teacher_entropy else None
                            teacher_all_logps_sel = teacher_outputs.get("all_logps") if return_all_logps_sel else None
                            teacher_topk_logps_sel = teacher_outputs.get("topk_logps") if distill_topk_sel else None
                            teacher_topk_indices_sel = teacher_outputs.get("topk_indices") if (distill_topk_sel and use_teacher_topk) else None

                            sample_mask = self_distillation_mask.unsqueeze(1)  # (bsz, 1)

                            if use_span_guided:
                                # ==========================================================
                                # Span-Guided Bidirectional Mode:
                                #   Wrong rollout spans  -> Reverse KL (mode-seeking)
                                #   Correct rollout spans -> Forward KL (mass-covering)
                                #   Non-span tokens      -> GRPO policy gradient
                                # ==========================================================
                                span_mask = model_inputs["span_mask"]  # (bsz, response_len)
                                span_weights = model_inputs["span_weights"]  # (bsz, response_len)

                                # Apply sample mask (only samples with teacher context)
                                token_select_mask = span_mask * response_mask * sample_mask
                                grpo_token_mask = (response_mask - token_select_mask).clamp(min=0.0)

                                wrong_mode = getattr(selective_cfg, "span_wrong_multiplier_mode", "relu")
                                correct_mode = getattr(selective_cfg, "span_correct_mode", None)
                                correct_weight_cfg = getattr(selective_cfg, "span_correct_weight", 0.5)
                                has_span = token_select_mask.sum().item() > 0
                                privileged_gain = (teacher_log_prob - log_prob).detach()

                                # --- Bidirectional: separate wrong vs correct span masks ---
                                span_is_wrong = model_inputs.get("span_is_wrong")  # (bsz,) or None
                                if span_is_wrong is not None and correct_mode is not None:
                                    wrong_sample_mask = span_is_wrong.unsqueeze(1)        # (bsz, 1)
                                    correct_sample_mask = (1.0 - span_is_wrong).unsqueeze(1)
                                    wrong_token_mask = token_select_mask * wrong_sample_mask
                                    correct_token_mask = token_select_mask * correct_sample_mask
                                else:
                                    # All spans treated as wrong (original unidirectional behavior)
                                    wrong_token_mask = token_select_mask
                                    correct_token_mask = torch.zeros_like(token_select_mask)

                                # --- Override correct_token_mask based on coverage mode ---
                                # Controls which tokens receive FKL on correct samples:
                                #   null / "critical": default, only critical span tokens
                                #   "all": all response tokens on correct samples
                                #   "random_frac": random fraction of response tokens on correct samples
                                #   "non_critical_frac": random fraction of NON-critical tokens on correct samples
                                correct_coverage_mode = getattr(selective_cfg, "correct_span_coverage_mode", None)
                                correct_coverage_frac = getattr(selective_cfg, "correct_span_coverage_frac", 0.25)
                                if correct_coverage_mode is not None and correct_mode is not None and span_is_wrong is not None:
                                    correct_response_mask = response_mask * correct_sample_mask * sample_mask
                                    if correct_coverage_mode == "all":
                                        correct_token_mask = correct_response_mask
                                    elif correct_coverage_mode == "random_frac":
                                        rand_mask = (torch.rand_like(correct_response_mask) < correct_coverage_frac).float()
                                        correct_token_mask = correct_response_mask * rand_mask
                                    elif correct_coverage_mode == "non_critical_frac":
                                        # Non-critical = response tokens NOT in the critical span
                                        non_critical_mask = correct_response_mask * (1.0 - token_select_mask)
                                        rand_mask = (torch.rand_like(non_critical_mask) < correct_coverage_frac).float()
                                        correct_token_mask = non_critical_mask * rand_mask
                                    # else: keep default critical-span behavior

                                has_wrong_span = wrong_token_mask.sum().item() > 0
                                has_correct_span = correct_token_mask.sum().item() > 0

                                if wrong_mode in ("jsd", "reverse_kl"):
                                    has_teacher_topk = (teacher_topk_logps_sel is not None and teacher_topk_indices_sel is not None)

                                    # Always execute the second student forward to keep
                                    # NCCL collectives synchronized across all ranks.
                                    if has_teacher_topk:
                                        student_on_teacher_outputs = self._forward_micro_batch(
                                            model_inputs,
                                            temperature=temperature,
                                            calculate_entropy=False,
                                            return_all_logps=False,
                                            distill_topk=teacher_topk_indices_sel.shape[-1],
                                            topk_indices=teacher_topk_indices_sel,
                                        )

                                    # Prepare renormalized distributions (shared by RKL and FKL)
                                    if has_teacher_topk:
                                        student_on_teacher_topk = student_on_teacher_outputs["topk_logps"]
                                        student_log_p = student_on_teacher_topk - torch.logsumexp(student_on_teacher_topk, dim=-1, keepdim=True)
                                        teacher_log_p = (teacher_topk_logps_sel - torch.logsumexp(teacher_topk_logps_sel, dim=-1, keepdim=True)).detach()

                                        # --- Wrong span: RKL or JSD ---
                                        # Empty masks already reduce to zero. Use the same
                                        # backward graph on every FSDP rank even for empty spans.
                                        if correct_mode is None or selective_cfg.selective_kl_weight > 0:
                                            if wrong_mode == "jsd":
                                                log_half = torch.tensor(0.5, device=student_log_p.device, dtype=student_log_p.dtype).log()
                                                mixture_log_p = torch.logsumexp(
                                                    torch.stack([student_log_p + log_half, teacher_log_p + log_half]),
                                                    dim=0,
                                                )
                                                kl_student_m = F.kl_div(mixture_log_p, student_log_p, reduction="none", log_target=True)
                                                kl_teacher_m = F.kl_div(mixture_log_p, teacher_log_p, reduction="none", log_target=True)
                                                wrong_div_per_token = (0.5 * kl_student_m + 0.5 * kl_teacher_m).sum(dim=-1)
                                            else:
                                                # Reverse KL: KL(student || teacher)
                                                wrong_div_per_token = F.kl_div(
                                                    teacher_log_p, student_log_p, reduction="none", log_target=True
                                                ).sum(dim=-1)
                                            span_div_clip = getattr(selective_cfg, "span_jsd_clip", None)
                                            if span_div_clip is not None:
                                                wrong_div_per_token = wrong_div_per_token.clamp(max=span_div_clip)

                                            # --- RKL-specific per-token clip (rkl_clip_max) ---
                                            # Clamps each token's RKL to at most c, suppressing
                                            # spikes on confident errors while preserving direction.
                                            rkl_clip_max = getattr(selective_cfg, "rkl_clip_max", None)
                                            if rkl_clip_max is not None and wrong_mode == "reverse_kl":
                                                wrong_div_per_token = wrong_div_per_token.clamp(max=rkl_clip_max)

                                            # --- RKL top-K token filtering (rkl_topk) ---
                                            # Only compute RKL on the top-K highest student-
                                            # probability tokens per position; zero out the rest.
                                            # This filters noisy low-prob tokens and limits the
                                            # "double-negative" effect to the most impactful tokens.
                                            rkl_topk = getattr(selective_cfg, "rkl_topk", None)
                                            if rkl_topk is not None and wrong_mode == "reverse_kl":
                                                # student_log_p: (bsz, response_len, K_teacher)
                                                # Pick positions where student has top-rkl_topk mass
                                                # among the teacher's K vocabulary indices.
                                                effective_k = min(rkl_topk, student_log_p.shape[-1])
                                                # Per-token KL contributions (before sum): re-compute
                                                # element-wise to build a top-K mask, then re-reduce.
                                                rkl_elementwise = F.kl_div(
                                                    teacher_log_p, student_log_p,
                                                    reduction="none", log_target=True,
                                                )  # (bsz, response_len, K_teacher)
                                                # Select top-K entries by student probability
                                                _, topk_idx = student_log_p.topk(effective_k, dim=-1)
                                                topk_mask = torch.zeros_like(rkl_elementwise)
                                                topk_mask.scatter_(-1, topk_idx, 1.0)
                                                wrong_div_per_token = (rkl_elementwise * topk_mask).sum(dim=-1)

                                            weighted_wrong_div = wrong_div_per_token * span_weights
                                            wrong_span_count = wrong_token_mask.sum().clamp(min=1.0)
                                            wrong_span_loss = (weighted_wrong_div * wrong_token_mask).sum() / wrong_span_count
                                        else:
                                            wrong_span_loss = torch.tensor(0.0, device=log_prob.device)
                                            wrong_div_per_token = torch.zeros_like(log_prob)

                                        # --- Correct span: Forward KL ---
                                        if correct_mode == "forward_kl":
                                            # Forward KL: KL(teacher || student)
                                            correct_div_per_token = F.kl_div(
                                                student_log_p, teacher_log_p, reduction="none", log_target=True
                                            ).sum(dim=-1)
                                            span_div_clip = getattr(selective_cfg, "span_jsd_clip", None)
                                            if span_div_clip is not None:
                                                correct_div_per_token = correct_div_per_token.clamp(max=span_div_clip)
                                            weighted_correct_div = correct_div_per_token * span_weights
                                            correct_span_count = correct_token_mask.sum().clamp(min=1.0)
                                            correct_span_loss = (weighted_correct_div * correct_token_mask).sum() / correct_span_count
                                        else:
                                            correct_span_loss = torch.tensor(0.0, device=log_prob.device)
                                            correct_div_per_token = torch.zeros_like(log_prob)

                                        span_loss = wrong_span_loss  # backward compat metric name
                                    else:
                                        wrong_span_loss = torch.tensor(0.0, device=log_prob.device)
                                        correct_span_loss = torch.tensor(0.0, device=log_prob.device)
                                        wrong_div_per_token = torch.zeros_like(log_prob)
                                        correct_div_per_token = torch.zeros_like(log_prob)
                                        span_loss = wrong_span_loss

                                else:
                                    # Advantage Reweighting Mode (relu / abs)
                                    span_clip = getattr(selective_cfg, "span_privileged_clip", 5.0)
                                    privileged_gain_clipped = privileged_gain.clamp(-span_clip, span_clip)

                                    if entropy_weight_beta is not None and teacher_entropy_tensor is not None:
                                        entropy_weights = torch.exp(-entropy_weight_beta * teacher_entropy_tensor)
                                        span_token_count_per_sample = token_select_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
                                        mean_ew_per_sample = (entropy_weights * token_select_mask).sum(dim=-1, keepdim=True) / span_token_count_per_sample
                                        entropy_weights = entropy_weights / mean_ew_per_sample.clamp(min=1e-8)
                                    else:
                                        entropy_weights = torch.ones_like(privileged_gain)

                                    token_weights = span_weights * entropy_weights
                                    span_beta = getattr(selective_cfg, "span_guidance_beta", 1.0)

                                    is_negative_adv = (advantages < 0).float()
                                    if wrong_mode == "abs":
                                        wrong_signal = privileged_gain_clipped.abs()
                                    else:  # relu
                                        wrong_signal = (-privileged_gain_clipped).clamp(min=0.0)
                                    wrong_multiplier = 1.0 + span_beta * wrong_signal
                                    correct_multiplier = (1.0 + span_beta * privileged_gain_clipped).clamp(min=0.1)
                                    gain_multiplier = is_negative_adv * wrong_multiplier + (1.0 - is_negative_adv) * correct_multiplier

                                    gm_sum_per_sample = (gain_multiplier * token_select_mask).sum(dim=-1, keepdim=True).clamp(min=1e-8)
                                    gm_count_per_sample = token_select_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
                                    normalized_gain_multiplier = gain_multiplier / gm_sum_per_sample * gm_count_per_sample
                                    guided_advantages = advantages * normalized_gain_multiplier * token_weights

                                    if has_span:
                                        span_loss_fn = get_policy_loss_fn("vanilla")
                                        span_loss, _ = span_loss_fn(
                                            old_log_prob=old_log_prob,
                                            log_prob=log_prob,
                                            advantages=guided_advantages,
                                            response_mask=token_select_mask,
                                            loss_agg_mode="token-mean",
                                            config=self.config,
                                            rollout_is_weights=rollout_is_weights,
                                        )
                                    else:
                                        span_loss = torch.tensor(0.0, device=log_prob.device)
                                    wrong_span_loss = span_loss
                                    correct_span_loss = torch.tensor(0.0, device=log_prob.device)
                                    wrong_div_per_token = torch.zeros_like(log_prob)
                                    correct_div_per_token = torch.zeros_like(log_prob)

                                # GRPO on non-span tokens (shared by all modes)
                                has_grpo = grpo_token_mask.sum().item() > 0
                                if has_grpo:
                                    grpo_loss_fn = get_policy_loss_fn("vanilla")
                                    grpo_loss_sel, _ = grpo_loss_fn(
                                        old_log_prob=old_log_prob,
                                        log_prob=log_prob,
                                        advantages=advantages,
                                        response_mask=grpo_token_mask,
                                        loss_agg_mode="token-mean",
                                        config=self.config,
                                        rollout_is_weights=rollout_is_weights,
                                    )
                                else:
                                    grpo_loss_sel = torch.tensor(0.0, device=log_prob.device)

                                base_span_weight = getattr(selective_cfg, "selective_kl_weight", 1.0)
                                selective_grpo_weight = getattr(selective_cfg, "selective_grpo_weight", 1.0)

                                # Selective KL weight decay: independent wrong/correct schedules
                                kl_decay_steps = getattr(selective_cfg, "selective_kl_decay_steps", 0)
                                kl_decay_start = getattr(selective_cfg, "selective_kl_decay_start_step", 0)
                                # Curriculum: per-direction overrides (fallback to shared)
                                wrong_decay_steps = getattr(selective_cfg, "selective_kl_decay_steps_wrong", None) or kl_decay_steps
                                wrong_decay_start = getattr(selective_cfg, "selective_kl_decay_start_step_wrong", None)
                                wrong_decay_start = wrong_decay_start if wrong_decay_start is not None else kl_decay_start
                                correct_decay_steps = getattr(selective_cfg, "selective_kl_decay_steps_correct", None) or kl_decay_steps
                                correct_decay_start = getattr(selective_cfg, "selective_kl_decay_start_step_correct", None)
                                correct_decay_start = correct_decay_start if correct_decay_start is not None else kl_decay_start

                                if not hasattr(self, "_selective_kl_decay_counter"):
                                    self._selective_kl_decay_counter = 0
                                current_step = self._selective_kl_decay_counter

                                # Wrong span (RKL) decay
                                wrong_decay_progress = 0.0
                                if wrong_decay_steps > 0:
                                    if current_step >= wrong_decay_start:
                                        wrong_decay_progress = min((current_step - wrong_decay_start) / max(wrong_decay_steps, 1), 1.0)
                                selective_span_weight = base_span_weight * (1.0 - wrong_decay_progress)

                                # Correct span (FKL) decay
                                correct_decay_progress = 0.0
                                if correct_decay_steps > 0:
                                    if current_step >= correct_decay_start:
                                        correct_decay_progress = min((current_step - correct_decay_start) / max(correct_decay_steps, 1), 1.0)
                                effective_correct_weight = correct_weight_cfg * (1.0 - correct_decay_progress)

                                # Overall decay progress (for GRPO backfill on span tokens)
                                decay_progress = max(wrong_decay_progress, correct_decay_progress)

                                # Combine losses: wrong_span + correct_span + GRPO
                                if decay_progress > 0.0 and has_span:
                                    span_grpo_loss_fn = get_policy_loss_fn("vanilla")
                                    span_grpo_loss, _ = span_grpo_loss_fn(
                                        old_log_prob=old_log_prob,
                                        log_prob=log_prob,
                                        advantages=advantages,
                                        response_mask=token_select_mask,
                                        loss_agg_mode="token-mean",
                                        config=self.config,
                                        rollout_is_weights=rollout_is_weights,
                                    )
                                    pg_loss = (
                                        selective_span_weight * wrong_span_loss
                                        + effective_correct_weight * correct_span_loss
                                        + selective_grpo_weight * grpo_loss_sel
                                        + decay_progress * selective_grpo_weight * span_grpo_loss
                                    )
                                else:
                                    pg_loss = (
                                        selective_span_weight * wrong_span_loss
                                        + effective_correct_weight * correct_span_loss
                                        + selective_grpo_weight * grpo_loss_sel
                                    )

                                # --- Metrics ---
                                total_response_tokens = response_mask.sum().clamp(min=1.0)
                                selected_fraction = token_select_mask.sum() / total_response_tokens
                                wrong_fraction = wrong_token_mask.sum() / total_response_tokens
                                correct_fraction = correct_token_mask.sum() / total_response_tokens
                                logprob_diff = privileged_gain.abs()
                                pg_metrics = {
                                    "selective/span_loss": wrong_span_loss.detach().item(),
                                    "selective/wrong_span_loss": wrong_span_loss.detach().item(),
                                    "selective/correct_span_loss": correct_span_loss.detach().item(),
                                    "selective/grpo_loss": grpo_loss_sel.detach().item(),
                                    "selective/combined_loss": pg_loss.detach().item(),
                                    "selective/span_weight_effective": selective_span_weight,
                                    "selective/correct_weight_effective": effective_correct_weight,
                                    "selective/selected_token_fraction": selected_fraction.item(),
                                    "selective/wrong_span_token_fraction": wrong_fraction.item(),
                                    "selective/correct_span_token_fraction": correct_fraction.item(),
                                    "selective/teacher_coverage": self_distillation_mask.mean().item(),
                                    "selective/span_guided": 1.0,
                                    "selective/bidirectional": 1.0 if correct_mode else 0.0,
                                    "selective/span_mode": {"jsd": 1.0, "reverse_kl": 2.0}.get(wrong_mode, 0.0),
                                    "selective/mean_privileged_gain": (
                                        privileged_gain * token_select_mask
                                    ).sum().item() / token_select_mask.sum().clamp(min=1.0).item(),
                                    "selective/mean_span_weight": (
                                        span_weights * token_select_mask
                                    ).sum().item() / token_select_mask.sum().clamp(min=1.0).item(),
                                }
                                if wrong_mode in ("jsd", "reverse_kl"):
                                    wrong_metric_name = "selective/mean_jsd" if wrong_mode == "jsd" else "selective/mean_reverse_kl"
                                    if has_wrong_span:
                                        pg_metrics[wrong_metric_name] = (
                                            wrong_div_per_token * wrong_token_mask
                                        ).sum().item() / wrong_token_mask.sum().clamp(min=1.0).item()
                                    else:
                                        pg_metrics[wrong_metric_name] = 0.0
                                    if correct_mode == "forward_kl":
                                        if has_correct_span:
                                            pg_metrics["selective/mean_correct_forward_kl"] = (
                                                correct_div_per_token * correct_token_mask
                                            ).sum().item() / correct_token_mask.sum().clamp(min=1.0).item()
                                        else:
                                            pg_metrics["selective/mean_correct_forward_kl"] = 0.0
                                if entropy_weight_beta is not None and teacher_entropy_tensor is not None:
                                    pg_metrics["selective/teacher_entropy_mean"] = (
                                        (teacher_entropy_tensor * response_mask).sum() / total_response_tokens
                                    ).item()
                                micro_batch_metrics.update(pg_metrics)

                            else:
                                # ==========================================================
                                # Legacy Mode: logprob divergence token selection
                                # High-divergence tokens -> KL distillation
                                # Low-divergence tokens -> GRPO policy gradient
                                # ==========================================================
                                logprob_diff = (teacher_log_prob - log_prob).detach().abs()
                                logprob_diff = logprob_diff * sample_mask

                                # Teacher entropy gating
                                if entropy_gate_threshold is not None and teacher_entropy_tensor is not None:
                                    entropy_gate = (teacher_entropy_tensor < entropy_gate_threshold).float()
                                else:
                                    entropy_gate = torch.ones_like(logprob_diff)
                                gated_diff = logprob_diff * entropy_gate * response_mask

                                # Token selection: top-k fraction or fixed threshold
                                selective_top_fraction = getattr(selective_cfg, "selective_top_fraction", None)
                                selective_threshold = getattr(selective_cfg, "selective_threshold", None)

                                if selective_top_fraction is not None:
                                    seq_lengths = response_mask.sum(dim=-1, keepdim=True).clamp(min=1)
                                    num_select = (seq_lengths * selective_top_fraction).long().clamp(min=1)
                                    sorted_diff, sorted_indices = gated_diff.sort(dim=-1, descending=True)
                                    position_indices = torch.arange(
                                        gated_diff.shape[-1], device=gated_diff.device
                                    ).unsqueeze(0)
                                    top_k_mask = (position_indices < num_select).float()
                                    token_select_mask = torch.zeros_like(gated_diff)
                                    token_select_mask.scatter_(1, sorted_indices, top_k_mask)
                                    token_select_mask = token_select_mask * response_mask * sample_mask
                                elif selective_threshold is not None:
                                    token_select_mask = (gated_diff > selective_threshold).float() * response_mask * sample_mask
                                else:
                                    token_select_mask = response_mask * sample_mask

                                grpo_token_mask = (response_mask - token_select_mask).clamp(min=0.0)

                                # --- Hybrid loss ---
                                selective_kl_weight = getattr(selective_cfg, "selective_kl_weight", 1.0)
                                selective_grpo_weight = getattr(selective_cfg, "selective_grpo_weight", 1.0)

                                # KL distillation on selected tokens
                                has_selected = token_select_mask.sum().item() > 0
                                if has_selected:
                                    distill_loss_sel, distill_metrics_sel = compute_self_distillation_loss(
                                        student_log_probs=log_prob,
                                        teacher_log_probs=teacher_log_prob,
                                        response_mask=token_select_mask,
                                        self_distillation_config=selective_cfg,
                                        old_log_probs=old_log_prob,
                                        student_all_log_probs=student_all_logps,
                                        teacher_all_log_probs=teacher_all_logps_sel,
                                        student_topk_log_probs=student_topk_logps,
                                        teacher_topk_log_probs=teacher_topk_logps_sel,
                                        self_distillation_mask=None,
                                        loss_agg_mode="token-mean",
                                        rollout_is_weights=rollout_is_weights,
                                    )
                                else:
                                    distill_loss_sel = torch.tensor(0.0, device=log_prob.device)
                                    distill_metrics_sel = {}

                                # GRPO on remaining tokens
                                has_grpo = grpo_token_mask.sum().item() > 0
                                if has_grpo:
                                    grpo_loss_fn = get_policy_loss_fn("vanilla")
                                    grpo_loss_sel, _ = grpo_loss_fn(
                                        old_log_prob=old_log_prob,
                                        log_prob=log_prob,
                                        advantages=advantages,
                                        response_mask=grpo_token_mask,
                                        loss_agg_mode="token-mean",
                                        config=self.config,
                                        rollout_is_weights=rollout_is_weights,
                                    )
                                else:
                                    grpo_loss_sel = torch.tensor(0.0, device=log_prob.device)

                                pg_loss = selective_kl_weight * distill_loss_sel + selective_grpo_weight * grpo_loss_sel

                                # --- Metrics ---
                                total_response_tokens = response_mask.sum().clamp(min=1.0)
                                selected_fraction = token_select_mask.sum() / total_response_tokens
                                pg_metrics = {
                                    "selective/kl_loss": distill_loss_sel.detach().item(),
                                    "selective/grpo_loss": grpo_loss_sel.detach().item(),
                                    "selective/combined_loss": pg_loss.detach().item(),
                                    "selective/selected_token_fraction": selected_fraction.item(),
                                    "selective/teacher_coverage": self_distillation_mask.mean().item(),
                                    "selective/span_guided": 0.0,
                                    "selective/mean_logprob_diff": (
                                        logprob_diff * response_mask
                                    ).sum().item() / total_response_tokens.item(),
                                }
                                if entropy_gate_threshold is not None and teacher_entropy_tensor is not None:
                                    gated_frac = (entropy_gate * response_mask).sum() / total_response_tokens
                                    pg_metrics["selective/entropy_gated_fraction"] = gated_frac.item()
                                    pg_metrics["selective/teacher_entropy_mean"] = (
                                        (teacher_entropy_tensor * response_mask).sum() / total_response_tokens
                                    ).item()
                                pg_metrics.update({
                                    f"selective_distill/{k}": v for k, v in distill_metrics_sel.items()
                                })
                                micro_batch_metrics.update(pg_metrics)

                        # --- Debug dump ---
                        dump_interval = getattr(selective_cfg, "selective_dump_interval", 50)
                        if dump_interval > 0:
                            if not hasattr(self, "_selective_step_counter"):
                                self._selective_step_counter = 0
                            if self._selective_step_counter % dump_interval == 0:
                                dump_samples = getattr(selective_cfg, "selective_dump_samples", 3)
                                # In span-guided mode, logprob_diff is not computed;
                                # use privileged_gain (teacher - student) instead.
                                dump_logprob_diff = logprob_diff if 'logprob_diff' in dir() else privileged_gain.abs()
                                self._dump_selective_tokens(
                                    model_inputs, token_select_mask, response_mask,
                                    dump_logprob_diff, dump_samples, pad_token_id,
                                )
                    else:
                        # gpg -> verl.trainer.ppo.core_algos.compute_policy_loss_gpg
                        # clip_cov -> verl.trainer.ppo.core_algos.compute_policy_loss_clip_cov
                        # When selective decay is complete, use vanilla GRPO
                        effective_loss_mode = "vanilla" if selective_decay_complete else loss_mode
                        policy_loss_fn = get_policy_loss_fn(effective_loss_mode)

                        # Compute policy loss (any function is expected to return 2 values)
                        pg_loss, pg_metrics = policy_loss_fn(
                            old_log_prob=old_log_prob,
                            log_prob=log_prob,
                            advantages=advantages,
                            response_mask=response_mask,
                            loss_agg_mode=loss_agg_mode,
                            config=self.config,
                            rollout_is_weights=rollout_is_weights,
                        )
                        micro_batch_metrics.update(pg_metrics)

                    # Skip if using bypass_mode loss (metrics already computed in pg_metrics)
                    rollout_log_prob = model_inputs.get("rollout_log_probs", None)
                    if loss_mode != "bypass_mode" and rollout_log_prob is not None:
                        # Compute metrics using CURRENT policy π_θ vs π_rollout
                        # Tracks evolving off-policy gap as π_θ updates during mini-batch training
                        from verl.trainer.ppo.rollout_corr_helper import compute_rollout_corr_metrics_from_logprobs

                        rollout_corr_metrics = compute_rollout_corr_metrics_from_logprobs(
                            log_prob=log_prob,
                            rollout_log_prob=rollout_log_prob,
                            response_mask=response_mask,
                        )
                        micro_batch_metrics.update(rollout_corr_metrics)

                    policy_loss = pg_loss
                    if calculate_entropy and entropy is not None:
                        entropy_agg = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
                        micro_batch_metrics["actor/entropy"] = entropy_agg.detach().item()
                        if entropy_coeff != 0:
                            policy_loss -= entropy_agg * entropy_coeff

                    if self.config.use_kl_loss:
                        ref_log_prob = model_inputs["ref_log_prob"]
                        # compute kl loss
                        kld = kl_penalty(
                            logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type
                        )
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics["actor/kl_loss"] += kl_loss.detach().item() * loss_scale_factor
                        micro_batch_metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    if self.config.use_dynamic_bsz:
                        # relative to the dynamic bsz
                        loss = policy_loss * loss_scale_factor
                    else:
                        loss = policy_loss * loss_scale_factor
                    if self.scaler is not None:
                        self.scaler.scale(loss).backward()
                    else:
                        loss.backward()

                    metrics["actor/pg_loss"] += pg_loss.detach().item() * loss_scale_factor
                    append_to_dict(metrics, micro_batch_metrics)

                grad_norm = self._optimizer_step()
                if torch.isfinite(grad_norm).item():
                    did_update = True
                # Increment step counters at mini-batch (optimizer step) level
                # (rlsd counter may be deferred to global-step level below)
                rlsd_decay_per_global = getattr(self_distillation_cfg, "rlsd_decay_per_global_step", False) if self_distillation_cfg else False
                if rlsd_enabled and hasattr(self, "_rlsd_step_counter") and not rlsd_decay_per_global:
                    self._rlsd_step_counter += 1
                if selective_enabled and hasattr(self, "_selective_step_counter"):
                    self._selective_step_counter += 1
                # Increment selective KL decay counter at mini-batch level (unless deferred to global step)
                selective_kl_decay_per_global = getattr(self_distillation_cfg, "selective_kl_decay_per_global_step", False) if self_distillation_cfg else False
                if selective_enabled and hasattr(self, "_selective_kl_decay_counter") and not selective_kl_decay_per_global:
                    self._selective_kl_decay_counter += 1
                mini_batch_metrics = {"actor/grad_norm": grad_norm.detach().item()}
                append_to_dict(metrics, mini_batch_metrics)
        self.actor_optimizer.zero_grad()
        if did_update:
            self._update_teacher()
        # Increment RLSD step counter once per global step (after all mini-batches)
        if rlsd_enabled and hasattr(self, "_rlsd_step_counter"):
            rlsd_decay_per_global = getattr(self_distillation_cfg, "rlsd_decay_per_global_step", False) if self_distillation_cfg else False
            if rlsd_decay_per_global:
                self._rlsd_step_counter += 1
        # Increment selective KL decay counter once per global step (after all mini-batches)
        if selective_enabled and hasattr(self, "_selective_kl_decay_counter"):
            selective_kl_decay_per_global = getattr(self_distillation_cfg, "selective_kl_decay_per_global_step", False) if self_distillation_cfg else False
            if selective_kl_decay_per_global:
                self._selective_kl_decay_counter += 1
        return metrics

    def _dump_selective_tokens(
        self,
        model_inputs: dict,
        token_select_mask: torch.Tensor,
        response_mask: torch.Tensor,
        logprob_diff: torch.Tensor,
        num_samples: int,
        pad_token_id: int,
    ):
        """Debug dump: print selected (KL) vs unselected (GRPO) tokens for a few samples."""
        if torch.distributed.get_rank() != 0:
            return

        try:
            # Use "responses" (bsz, response_len) instead of "input_ids" (bsz, total_seq_len)
            # to match the shape of response_mask / token_select_mask / logprob_diff.
            response_ids = model_inputs["responses"]
            batch_size = min(num_samples, response_ids.size(0))

            tokenizer = getattr(self, "_tokenizer", None)
            if tokenizer is None:
                # Try multiple config paths to find model path
                model_path = None
                for attr in ("model_config", "model"):
                    cfg = getattr(self.config, attr, None)
                    if cfg is not None:
                        model_path = getattr(cfg, "path", None) or getattr(cfg, "local_path", None)
                        if model_path:
                            break
                if not model_path:
                    print("[Selective Dump] Cannot find model path in config, skipping tokenizer init")
                    return
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
                self._tokenizer = tokenizer

            for i in range(batch_size):
                ids = response_ids[i]
                resp = response_mask[i].bool()
                sel = token_select_mask[i].bool() & resp
                unsel = (~token_select_mask[i].bool()) & resp
                diff = logprob_diff[i]

                resp_ids = ids[resp]
                resp_text = tokenizer.decode(resp_ids, skip_special_tokens=False)

                sel_ids = ids[sel]
                sel_text = tokenizer.decode(sel_ids, skip_special_tokens=False)

                unsel_ids = ids[unsel]
                unsel_text = tokenizer.decode(unsel_ids, skip_special_tokens=False)

                mean_diff_sel = diff[sel].mean().item() if sel.any() else 0.0
                mean_diff_unsel = diff[unsel].mean().item() if unsel.any() else 0.0

                print(
                    f"\n{'='*60}\n"
                    f"[Selective Dump] Sample {i}\n"
                    f"  Response tokens: {resp.sum().item()}\n"
                    f"  KL tokens (selected): {sel.sum().item()} | "
                    f"mean logprob_diff={mean_diff_sel:.4f}\n"
                    f"  GRPO tokens (unselected): {unsel.sum().item()} | "
                    f"mean logprob_diff={mean_diff_unsel:.4f}\n"
                    f"  --- Full response ---\n{resp_text[:500]}\n"
                    f"  --- KL tokens ---\n{sel_text[:300]}\n"
                    f"  --- GRPO tokens ---\n{unsel_text[:300]}\n"
                    f"{'='*60}"
                )
        except Exception as exc:
            print(f"[Selective Dump] Failed: {exc}")
