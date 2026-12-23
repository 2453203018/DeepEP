# Copyright (c) 2026, MH-MoE AscendC FFN CV Fused Operator
"""Ascend950 MH-MoE FFN CV fused operator (Scheme 1 HBM writeback, 4-bit routed / 8-bit shared)."""

from __future__ import annotations

try:
    from . import _C
except ImportError:  # pragma: no cover - extension built only when torch_npu is present
    _C = None


def query_workspace_bytes(
    num_tokens: int,
    heads_local: int,
    head_dim: int,
    num_routed_experts: int,
    top_k: int,
    expert_inter_dim: int,
    activation: str = "gelu",
    num_shared_experts: int = 0,
    shared_inter_dim: int = 0,
    tile_m: int = 256,
    tile_n: int = 256,
    block_dim: int = 32,
) -> int:
    if _C is None:
        raise RuntimeError("mhmoe_ffn native extension _C is not built in this environment")
    return int(
        _C.query_workspace_bytes(
            num_tokens,
            heads_local,
            head_dim,
            num_routed_experts,
            top_k,
            expert_inter_dim,
            activation,
            num_shared_experts,
            shared_inter_dim,
            tile_m,
            tile_n,
            block_dim,
        )
    )


def mhmoe_ffn_cv_forward(
    y,
    x,
    topk_ids,
    topk_weights,
    routed_w1,
    routed_w1_scale,
    routed_w2,
    routed_w2_scale,
    workspace,
    *,
    shared_w1=None,
    shared_w1_scale=None,
    shared_w2=None,
    shared_w2_scale=None,
    heads_local: int = 1,
    activation: str = "gelu",
    u_mode: str = "fill",
    tile_m: int = 256,
    tile_n: int = 256,
    block_dim: int = 32,
) -> None:
    if _C is None:
        raise RuntimeError("mhmoe_ffn native extension _C is not built in this environment")
    _C.mhmoe_ffn_cv_forward(
        y,
        x,
        topk_ids,
        topk_weights,
        routed_w1,
        routed_w1_scale,
        routed_w2,
        routed_w2_scale,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        workspace,
        heads_local,
        activation,
        u_mode,
        tile_m,
        tile_n,
        block_dim,
    )


__all__ = ["mhmoe_ffn_cv_forward", "query_workspace_bytes"]
