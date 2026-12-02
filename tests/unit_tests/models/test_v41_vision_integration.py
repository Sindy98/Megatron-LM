# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Integration tests for DeepSeek-V4.1 Vision + Modality MoE (#7502) on #7224."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.core.models.deepseek_v41.config import DeepSeekV41Config, EngramConfig, VisionConfig
from megatron.core.models.deepseek_v41.engram_hash import EngramLayout
from megatron.core.models.deepseek_v41.hybrid_adapter import (
    MultimodalCSA2State,
    _engram_token_mask,
    deepseek_v41_multimodal_stack_spec,
)
from megatron.core.models.deepseek_v41.image_processing import ImageInput, image_token_types
from megatron.core.models.deepseek_v41.model import DeepSeekV41Model
from megatron.core.models.deepseek_v41.moe import ModalityRouter
from megatron.core.models.deepseek_v41.state import BatchShape, V41StateCodec
from megatron.core.models.deepseek_v41.vision import Aligner, ViT, get_vision_cos_sin
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import convert_module_to_dtype_except_fp32_marked


def _tiny_multimodal_config(dtype=torch.bfloat16, **overrides):
    engram = EngramConfig(
        layer_ids=[0],
        num_embeddings=[1],
        max_ngram_size=3,
        vocab_size=16,
        n_heads=2,
        head_dim=8,
        pad_token_id=0,
        compressed_vocab_size=32,
    )
    layout = EngramLayout.from_args(
        SimpleNamespace(**{"engram_" + k: v for k, v in engram.__dict__.items()})
    )
    engram = EngramConfig(
        **{
            **engram.__dict__,
            "num_embeddings": [sum(sum(row) for row in layer) for layer in layout.primes],
        }
    )
    vision = VisionConfig(
        num_hidden_layers=1,
        hidden_size=16,
        num_attention_heads=2,
        intermediate_size=32,
        patch_size=2,
        rope_theta=10000.0,
        downsample_ratio=3,
        max_image_tokens=16,
        min_pixels=4,
    )
    defaults = dict(
        num_layers=4,
        hidden_size=32,
        num_attention_heads=2,
        ffn_hidden_size=64,
        multi_latent_attention=True,
        experimental_attention_variant="dsv4_hybrid",
        dsv4_version="v4.1",
        q_lora_rank=16,
        v_head_dim=16,
        qk_pos_emb_head_dim=8,
        output_projection_groups=1,
        output_projection_lora_rank=16,
        qk_layernorm=True,
        normalization="RMSNorm",
        csa_compress_ratios=[2, 0, 2, 0],
        csa_window_size=4,
        csa2_kv_source_layers=[0],
        csa2_index_source_layers=[0],
        csa2_candidate_source_layer=None,
        csa2_candidate_topk_blocks=1,
        csa2_candidate_block_size=4,
        dsa_indexer_n_heads=2,
        dsa_indexer_head_dim=8,
        dsa_indexer_topk=4,
        dsa_indexer_rotate_activation=False,
        dsa_kernel_backend="none",
        enable_mhc_connections=True,
        mhc_single_pass=True,
        mhc_num_residual_streams=4,
        mhc_sinkhorn_iterations=4,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_ffn_hidden_size=32,
        moe_shared_expert_intermediate_size=32,
        moe_router_score_function="sqrtsoftplus",
        moe_router_topk_scaling_factor=1.5,
        moe_router_dtype="fp32",
        moe_router_enable_expert_bias=True,
        moe_router_load_balancing_type="none",
        activation_func=F.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        params_dtype=dtype,
        bf16=(dtype == torch.bfloat16),
        engram_config=engram,
        vision_config=vision,
    )
    defaults.update(overrides)
    return DeepSeekV41Config(**defaults)


def test_aligner_padding_and_channel_order_match_explicit_pixel_unshuffle():
    args = SimpleNamespace(vision_dim=4, dim=8, vision_downsample_ratio=3)
    aligner = Aligner(args)
    x = torch.randn(4, 5, 4, requires_grad=True)
    actual = aligner(x.flatten(0, 1), 4, 5)
    padded = F.pad(x.permute(2, 0, 1), (0, 1, 0, 2))
    rows = []
    for h in (0, 3):
        for w in (0, 3):
            rows.append(
                torch.stack(
                    [
                        padded[c, h + dh, w + dw]
                        for c in range(4)
                        for dh in range(3)
                        for dw in range(3)
                    ]
                )
            )
    oracle = aligner.w2(F.gelu(aligner.w1(torch.stack(rows))))
    torch.testing.assert_close(actual, oracle)
    actual.sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    cos, sin = get_vision_cos_sin(4, 5, 4, 10000, x.device)
    assert cos.shape == sin.shape == (20, 1, 4)
    torch.testing.assert_close(cos.square() + sin.square(), torch.ones_like(cos))


def test_vit_and_state_codec_carry_image_mask_across_pp_boundaries():
    config = _tiny_multimodal_config(dtype=torch.float32)
    shape = BatchShape(sequence=8, batch=2)
    codec = V41StateCodec(config, shape)
    schema0 = codec.schema(0)
    schema2 = codec.schema(2)
    schema_end = codec.schema(config.num_layers)
    assert "image_mask" in {f.key for f in schema0.fields}
    assert "image_mask" in {f.key for f in schema2.fields}
    assert "image_mask" not in {f.key for f in schema_end.fields}

    mask = torch.tensor(
        [[False, True, True, False, False, False, False, False]] * 2, dtype=torch.bool
    )
    csa, _, _ = codec.restore({"image_mask": mask}, boundary=0)
    assert isinstance(csa, MultimodalCSA2State)
    assert csa.mlp_kwargs(1) == {}  # layer 0 is attention
    assert csa.mlp_kwargs(2) == {"image_mask": mask}  # layer 1 is MoE
    engram_mask = _engram_token_mask(csa, {"image_mask": mask})
    assert torch.equal(engram_mask, ~mask)

    args = SimpleNamespace(
        vision_n_layers=1,
        vision_dim=16,
        vision_n_heads=2,
        vision_inter_dim=32,
        vision_patch_size=2,
        vision_rope_theta=10000.0,
    )
    vit = ViT(args)
    patches = torch.randn(9, 3, 2, 2, requires_grad=True)
    out = vit(patches, 3, 3)
    assert out.shape == (9, 16)
    out.sum().backward()
    assert torch.isfinite(patches.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for ModalityRouter test")
def test_modality_biases_select_experts_without_changing_weights():
    config = _tiny_multimodal_config(dtype=torch.bfloat16)
    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    router = ModalityRouter(config, pg_collection).cuda()
    convert_module_to_dtype_except_fp32_marked(router, torch.bfloat16)
    assert router.text_balance.expert_bias.dtype == torch.float32
    with torch.no_grad():
        router.weight.zero_()
        router.text_balance.expert_bias.copy_(torch.tensor([4, 3, 2, 1], device="cuda"))
        router.image_balance.expert_bias.copy_(torch.tensor([1, 2, 3, 4], device="cuda"))
    probs, route = router(
        torch.ones(2, 1, 32, device="cuda", dtype=torch.bfloat16),
        image_mask=torch.tensor([[False], [True]], device="cuda"),
    )
    assert route[0].tolist() == [True, True, False, False]
    assert route[1].tolist() == [False, False, True, True]
    torch.testing.assert_close(probs.sum(-1).float(), torch.full((2,), 1.5, device="cuda"))
    assert router.text_balance.local_tokens_per_expert.tolist() == [1, 1, 0, 0]
    assert router.image_balance.local_tokens_per_expert.tolist() == [0, 0, 1, 1]


def test_multimodal_stack_spec_wires_modality_moe_and_router():
    moe_partial = deepseek_v41_multimodal_stack_spec.submodules.moe_layer.submodules.mlp
    assert moe_partial.keywords["submodules"].router is ModalityRouter
    assert image_token_types(1, 1).tolist() == [0, 1, 2, 3]
    _ = (DeepSeekV41Model, ImageInput)
