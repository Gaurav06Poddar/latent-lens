"""Animated SVG exporter for LatentLens attention & MoE routing traces."""

from __future__ import annotations

from html import escape
from .attention import AttentionTrace


def render_attention_svg(trace: AttentionTrace, width: int = 920, height: int = 380) -> str:
    """Render an animated dark-mode SVG showing causal attention arcs & MoE routing."""
    n = len(trace.tokens)
    left_pad = 44
    span_w = width - 88
    step_x = span_w / max(1, n - 1) if n > 1 else 0.0
    token_y = 195
    expert_y = 308

    arcs: list[str] = []
    pulses: list[str] = []
    # Top causal attention arcs (strongest weights per target token)
    for i in range(1, n):
        xi = left_pad + i * step_x
        row = trace.weights[i][:i]
        # pick top 2 attended source tokens
        top_sources = sorted(range(i), key=lambda j: row[j], reverse=True)[:2]
        for rank, j in enumerate(top_sources):
            w = row[j]
            if w < 0.08:
                continue
            xj = left_pad + j * step_x
            arc_h = 26 + (i - j) * 12.5
            cy = token_y - arc_h
            cx = (xi + xj) / 2.0
            color = "#00f0ff" if rank == 0 else "#a855f7"
            opacity = min(0.95, 0.28 + w * 1.4)
            sw = 1.1 + w * 3.0
            pid = f"arc_{i}_{j}"
            d = f"M {xj:.1f} {token_y - 16} Q {cx:.1f} {cy:.1f} {xi:.1f} {token_y - 16}"
            arcs.append(
                f'<path id="{pid}" d="{d}" fill="none" stroke="{color}" '
                f'stroke-width="{sw:.2f}" stroke-opacity="{opacity:.2f}" stroke-linecap="round"/>'
            )
            if rank == 0 and i % 2 == 1:
                dur = 2.0 + (i % 4) * 0.45
                pulses.append(
                    f'<circle r="2.6" fill="#ffffff" filter="url(#glow)">'
                    f'<animateMotion dur="{dur:.2f}s" repeatCount="indefinite" begin="{(i*0.2):.2f}s">'
                    f'<mpath href="#{pid}"/>'
                    f"</animateMotion></circle>"
                )

    # Token nodes + KV cache mini bars
    tok_elems: list[str] = []
    for i, tok in enumerate(trace.tokens):
        x = left_pad + i * step_x
        kv = trace.kv_utilization[i] if i < len(trace.kv_utilization) else 0.5
        bar_w = max(8.0, 44.0 * kv)
        label = escape(tok)
        tok_elems.append(
            f'<g transform="translate({x:.1f},{token_y})">'
            f'<rect x="-26" y="-14" width="52" height="24" rx="6" fill="#0f172a" stroke="#1e293b" stroke-width="1.2"/>'
            f'<text x="0" y="2" text-anchor="middle" fill="#e2e8f0" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">{label}</text>'
            f'<rect x="-22" y="15" width="44" height="4" rx="2" fill="#1e293b"/>'
            f'<rect x="-22" y="15" width="{bar_w:.1f}" height="4" rx="2" fill="url(#kvGrad)"/>'
            f"</g>"
        )

    # MoE Expert nodes (8 experts along bottom)
    expert_xs = [left_pad + (span_w * e / 7.0) for e in range(8)]
    moe_lines: list[str] = []
    for route in trace.moe_routes:
        tx = left_pad + route.token_index * step_x
        for rank, (exp_id, wt) in enumerate(zip(route.experts, route.weights)):
            ex = expert_xs[exp_id]
            c = "#10b981" if rank == 0 else "#38bdf8"
            op = 0.55 if rank == 0 else 0.22
            moe_lines.append(
                f'<path d="M {tx:.1f} {token_y + 22} C {tx:.1f} {token_y + 62}, {ex:.1f} {expert_y - 48}, {ex:.1f} {expert_y - 14}" '
                f'fill="none" stroke="{c}" stroke-width="{1.0 + wt * 1.6:.2f}" stroke-opacity="{op:.2f}"/>'
            )

    expert_elems: list[str] = []
    for e, ex in enumerate(expert_xs):
        expert_elems.append(
            f'<g transform="translate({ex:.1f},{expert_y})">'
            f'<rect x="-32" y="-13" width="64" height="26" rx="7" fill="#091322" stroke="#10b981" stroke-opacity="0.55" stroke-width="1.2"/>'
            f'<text x="0" y="4" text-anchor="middle" fill="#6ee7b7" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">Expert {e}</text>'
            f"</g>"
        )

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="LatentLens Transformer Attention and MoE Routing">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#050811"/>
      <stop offset="100%" stop-color="#0b1222"/>
    </linearGradient>
    <linearGradient id="kvGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#00f0ff"/>
      <stop offset="100%" stop-color="#a855f7"/>
    </linearGradient>
    <filter id="glow" x="-50%" y="-50%" width="200%" height="200%">
      <feGaussianBlur stdDeviation="2.5" result="b"/>
      <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
    </filter>
  </defs>
  <rect width="{width}" height="{height}" rx="14" fill="url(#bg)" stroke="#1e293b" stroke-width="1.5"/>
  <text x="26" y="34" fill="#f8fafc" font-family="system-ui,-apple-system,Segoe UI,sans-serif" font-size="16" font-weight="700">LatentLens • Causal Attention, KV-Cache &amp; Top-2 MoE Router</text>
  <text x="26" y="53" fill="#94a3b8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">tokens={n} • heads=8 • experts=8 (top-2) • live signal trace</text>
  <circle cx="{width - 34}" cy="34" r="5" fill="#10b981">
    <animate attributeName="opacity" values="1;0.25;1" dur="1.8s" repeatCount="indefinite"/>
  </circle>
  <text x="{width - 46}" y="38" text-anchor="end" fill="#6ee7b7" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">TRACE ACTIVE</text>
  {"".join(arcs)}
  {"".join(pulses)}
  {"".join(moe_lines)}
  {"".join(tok_elems)}
  {"".join(expert_elems)}
  <text x="26" y="{height - 18}" fill="#64748b" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10">Top arcs: causal softmax(QK^T/sqrt(d_k))  |  Bars: KV page occupancy  |  Bottom lanes: MoE expert routing</text>
</svg>
'''
