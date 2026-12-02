# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Modality-specific auxiliary-loss-free routing using the standard MoE dispatcher."""

import torch
import torch.nn.functional as F
from torch import nn

from megatron.core.transformer.module import mark_keep_in_fp32
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.router import Router
from megatron.core.typed_torch import apply_module


class ModalityBalance(nn.Module):
    """One modality's bias and batch counters, consumed by finalize_model_grads."""

    def __init__(self, num_experts) -> None:
        super().__init__()
        device = (
            torch.device(torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.register_buffer(
            "expert_bias",
            mark_keep_in_fp32(torch.zeros(num_experts, dtype=torch.float32, device=device)),
        )
        self.register_buffer(
            "local_tokens_per_expert",
            torch.zeros(num_experts, dtype=torch.int64, device=device),
            persistent=False,
        )
        self.frozen_expert_bias = False


class ModalityRouter(Router):
    """Select using modality biases, but weight experts using unbiased sqrt-softplus scores."""

    def __init__(
        self, config, pg_collection, is_mtp_layer=False, hash_moe_layer_threshold=None
    ) -> None:
        super().__init__(config, pg_collection, is_mtp_layer)
        if hash_moe_layer_threshold:
            raise ValueError("V4.1 modality routing does not support hash-routed MoE layers")
        if config.moe_router_score_function != "sqrtsoftplus":
            raise ValueError("V4.1 modality routing requires sqrtsoftplus scores")
        if config.moe_aux_loss_coeff:
            raise ValueError("V4.1 modality routing uses auxiliary-loss-free balancing")
        self.text_balance = ModalityBalance(config.num_moe_experts)
        self.image_balance = ModalityBalance(config.num_moe_experts)

    def routing(self, logits, image_mask=None, padding_mask=None):
        """Route sequence-major tokens with separate, independently updated biases."""
        scores = F.softplus(logits.float().reshape(-1, self.num_experts)).sqrt()
        image = (
            torch.zeros(scores.shape[0], device=scores.device, dtype=torch.bool)
            if image_mask is None
            else image_mask.reshape(-1)
        )
        bias = torch.where(
            image[:, None],
            self.image_balance.expert_bias.float(),
            self.text_balance.expert_bias.float(),
        )
        indices = (scores + bias).topk(self.config.moe_router_topk, dim=-1).indices
        weights = scores.gather(-1, indices)
        if self.config.moe_router_topk > 1:
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        weights = weights * self.config.moe_router_topk_scaling_factor
        probs = torch.zeros_like(scores).scatter(-1, indices, weights)
        route = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, indices, True)
        if padding_mask is not None:
            route = route & ~padding_mask.reshape(-1, 1)
            probs = probs * route
        if self.training and torch.is_grad_enabled() and self.config.moe_router_enable_expert_bias:
            with torch.no_grad():
                self.text_balance.local_tokens_per_expert.add_((route & ~image[:, None]).sum(0))
                self.image_balance.local_tokens_per_expert.add_((route & image[:, None]).sum(0))
        return probs.to(logits.dtype), route

    def forward(
        self,
        hidden_states,
        padding_mask=None,
        image_mask=None,
        input_ids=None,
        packed_seq_params=None,
    ):
        """Compute FP32 router logits with the inherited router projection."""
        return self.routing(self.gating(hidden_states), image_mask, padding_mask)


def multimodal_moe_forward(moe, hidden_states, image_mask, padding_mask=None):
    """Compose standard dispatch/expert/combine operations with explicit modality inputs.

    The mask is never placed on a module, so overlapping forwards cannot overwrite
    another microbatch's routing metadata.
    """
    if hasattr(moe, "select_token_dispatcher"):
        moe.select_token_dispatcher()
    shared = moe.shared_experts_compute(hidden_states)
    padding = None if padding_mask is None else padding_mask.transpose(0, 1)
    probs, route = moe.router(hidden_states, padding, image_mask.transpose(0, 1))
    hidden_states, probs = moe.preprocess(hidden_states, probs, route)
    dispatched, probs = moe.dispatch(hidden_states, probs)
    output, bias = moe.routed_experts_compute(dispatched, probs)
    output = moe.combine(output)
    return moe.postprocess(output, shared), bias


class ModalityMoELayer(MoELayer):
    """The normal MoE layer with an explicit per-forward modality input."""

    def compute_routing(
        self,
        hidden_states,
        padding_mask=None,
        input_ids=None,
        packed_seq_params=None,
        image_mask=None,
    ):
        """Compute modality-aware routing while preserving the #7224 router-graph contract."""
        if image_mask is None:
            return super().compute_routing(
                hidden_states, padding_mask, input_ids, packed_seq_params
            )
        if padding_mask is not None:
            padding_mask = padding_mask.transpose(0, 1).bool()
        seq_image_mask = image_mask.transpose(0, 1).bool()
        if self.token_dispatcher is not None:
            hidden_states = self.token_dispatcher.wrap_layer_input(hidden_states)
        return apply_module(self.router)(
            hidden_states,
            padding_mask,
            image_mask=seq_image_mask,
            input_ids=input_ids,
            packed_seq_params=packed_seq_params,
        )

    def forward(
        self,
        hidden_states,
        intermediate_tensors=None,
        padding_mask=None,
        input_ids=None,
        packed_seq_params=None,
        router_output=None,
        image_mask=None,
    ):
        """Dispatch using modality-specific biases without retaining the mask on a module."""
        if router_output is not None or image_mask is None:
            return super().forward(
                hidden_states,
                intermediate_tensors=intermediate_tensors,
                padding_mask=padding_mask,
                input_ids=input_ids,
                packed_seq_params=packed_seq_params,
                router_output=router_output,
            )
        if intermediate_tensors is not None:
            raise NotImplementedError("Modality routing requires an unsplit MoE forward")
        self.select_token_dispatcher()
        probs, route = self.compute_routing(
            hidden_states,
            padding_mask=padding_mask,
            input_ids=input_ids,
            packed_seq_params=packed_seq_params,
            image_mask=image_mask,
        )
        return super().forward(
            hidden_states,
            intermediate_tensors=None,
            padding_mask=padding_mask,
            input_ids=input_ids,
            packed_seq_params=packed_seq_params,
            router_output=(probs, route),
        )
