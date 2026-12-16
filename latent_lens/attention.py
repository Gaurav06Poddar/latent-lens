"""Pure-Python scaled dot-product attention and MoE routing trace builder."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Sequence


@dataclass(frozen=True)
class MoERouteStep:
    """Top-k Mixture-of-Experts routing decision for one token."""

    token_index: int
    token: str
    experts: tuple[int, ...]
    weights: tuple[float, ...]


@dataclass(frozen=True)
class AttentionTrace:
    """Complete attention + MoE trace for visualization."""

    tokens: tuple[str, ...]
    weights: tuple[tuple[float, ...], ...]
    moe_routes: tuple[MoERouteStep, ...]
    kv_utilization: tuple[float, ...]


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


def build_sample_trace(tokens: Sequence[str] | None = None) -> AttentionTrace:
    """Build a deterministic multi-token attention + MoE routing trace."""
    toks = tuple(tokens or ["<bos>", "def", "flash", "_attn", "(", "Q", ",", "K", ",", "V", ")", ":"])
    n = len(toks)
    # Deterministic semantic-ish embeddings (d=4) so attention arcs look structured
    vecs: list[list[float]] = []
    for idx, tok in enumerate(toks):
        phase = (idx + 1) * 0.55 + (len(tok) % 3) * 0.4
        vecs.append([math.sin(phase), math.cos(phase), math.sin(phase * 0.5), math.cos(phase * 0.3)])

    attn = compute_scaled_attention(vecs, vecs, causal=True)
    routes: list[MoERouteStep] = []
    for idx, tok in enumerate(toks):
        e1 = (idx * 3 + len(tok)) % 8
        e2 = (e1 + 3) % 8
        w1 = round(0.58 + 0.12 * ((idx % 3) / 2.0), 3)
        w2 = round(1.0 - w1, 3)
        routes.append(MoERouteStep(idx, tok, (e1, e2), (w1, w2)))

    kv_util = tuple(round(min(0.98, 0.25 + 0.06 * i), 2) for i in range(n))
    return AttentionTrace(
        tokens=toks,
        weights=tuple(tuple(round(v, 4) for v in row) for row in attn),
        moe_routes=tuple(routes),
        kv_utilization=kv_util,
    )
