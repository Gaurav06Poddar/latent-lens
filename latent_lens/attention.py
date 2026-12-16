"""Multi-head scaled dot-product attention, paged KV-cache, and MoE routing trace builder."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


@dataclass(frozen=True)
class MoERouteStep:
    """Top-k Mixture-of-Experts routing decision for one token."""

    token_index: int
    token: str
    experts: tuple[int, ...]
    weights: tuple[float, ...]


@dataclass(frozen=True)
class KVCacheBlock:
    """Simulated paged KV-cache block status."""

    block_id: int
    tokens_filled: int
    capacity: int
    prefix_hit: bool


@dataclass(frozen=True)
class AttentionTrace:
    """Complete multi-head attention, paged KV-cache, and MoE trace."""

    tokens: tuple[str, ...]
    weights: tuple[tuple[float, ...], ...]
    head_weights: tuple[tuple[tuple[float, ...], ...], ...]
    moe_routes: tuple[MoERouteStep, ...]
    kv_utilization: tuple[float, ...]
    kv_blocks: tuple[KVCacheBlock, ...]
    mean_entropy: float
    kv_prefix_hit_rate: float


def compute_scaled_attention(
    queries: Sequence[Sequence[float]],
    keys: Sequence[Sequence[float]],
    causal: bool = True,
) -> list[list[float]]:
    """Compute row-wise softmax(QK^T / sqrt(d_k)) attention weights."""
    if not queries or not keys:
        raise ValueError("queries and keys must be non-empty")
    d_k = len(queries[0])
    if d_k == 0:
        raise ValueError("head dimension must be positive")
    scale = math.sqrt(d_k)

    out: list[list[float]] = []
    for i, q in enumerate(queries):
        logits: list[float] = []
        for j, k in enumerate(keys):
            if causal and j > i:
                logits.append(float("-inf"))
            else:
                dot = sum(qv * kv for qv, kv in zip(q, k)) / scale
                logits.append(dot)
        max_logit = max(x for x in logits if math.isfinite(x))
        exps = [0.0 if not math.isfinite(x) else math.exp(x - max_logit) for x in logits]
        total = sum(exps)
        out.append([e / total for e in exps])
    return out


def attention_entropy(row: Sequence[float]) -> float:
    """Compute Shannon entropy (bits) of an attention distribution."""
    return -sum(p * math.log2(p) for p in row if p > 1e-12)


def build_sample_trace(
    tokens: Sequence[str] | None = None,
    num_heads: int = 4,
    block_size: int = 4,
) -> AttentionTrace:
    """Build a deterministic multi-head attention, paged KV-cache, and MoE routing trace."""
    toks = tuple(tokens or ["<bos>", "def", "flash", "_attn", "(", "Q", ",", "K", ",", "V", ")", ":"])
    n = len(toks)
    all_heads: list[tuple[tuple[float, ...], ...]] = []

    for h in range(num_heads):
        vecs: list[list[float]] = []
        for idx, tok in enumerate(toks):
            phase = (idx + 1) * (0.45 + 0.18 * h) + (len(tok) % 4) * 0.35
            vecs.append([
                math.sin(phase),
                math.cos(phase * (1.0 + 0.1 * h)),
                math.sin(phase * 0.5 + h),
                math.cos(phase * 0.3 - h * 0.2),
            ])
        attn = compute_scaled_attention(vecs, vecs, causal=True)
        all_heads.append(tuple(tuple(round(v, 4) for v in row) for row in attn))

    routes: list[MoERouteStep] = []
    for idx, tok in enumerate(toks):
        e1 = (idx * 3 + len(tok)) % 8
        e2 = (e1 + 3) % 8
        w1 = round(0.58 + 0.12 * ((idx % 3) / 2.0), 3)
        w2 = round(1.0 - w1, 3)
        routes.append(MoERouteStep(idx, tok, (e1, e2), (w1, w2)))

    kv_util = tuple(round(min(0.98, 0.25 + 0.06 * i), 2) for i in range(n))
    blocks: list[KVCacheBlock] = []
    for b_idx, start in enumerate(range(0, n, block_size)):
        filled = min(block_size, n - start)
        blocks.append(KVCacheBlock(b_idx, filled, block_size, prefix_hit=(b_idx < 2)))

    hit_rate = round(sum(1 for b in blocks if b.prefix_hit) / max(1, len(blocks)), 3)
    entropies = [attention_entropy(row) for row in all_heads[0][1:]]
    mean_ent = round(sum(entropies) / max(1, len(entropies)), 3)

    return AttentionTrace(
        tokens=toks,
        weights=all_heads[0],
        head_weights=tuple(all_heads),
        moe_routes=tuple(routes),
        kv_utilization=kv_util,
        kv_blocks=tuple(blocks),
        mean_entropy=mean_ent,
        kv_prefix_hit_rate=hit_rate,
    )
