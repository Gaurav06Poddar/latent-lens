"""CLI for generating LatentLens SVG visualizations."""

from __future__ import annotations

import argparse
from pathlib import Path

from .attention import build_sample_trace
from .svg_export import render_attention_svg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render LatentLens attention & MoE SVG.")
    parser.add_argument("--out", type=Path, default=Path("assets/attention-flow.svg"))
    parser.add_argument("--tokens", nargs="*", default=None)
    args = parser.parse_args(argv)

    trace = build_sample_trace(args.tokens)
    svg = render_attention_svg(trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(svg, encoding="utf-8")
    print(f"Wrote {args.out} ({len(svg)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
