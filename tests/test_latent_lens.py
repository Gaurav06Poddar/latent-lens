import xml.etree.ElementTree as ET

from latent_lens.attention import build_sample_trace, compute_scaled_attention
from latent_lens.svg_export import render_attention_svg


def test_causal_attention_rows_sum_to_one_and_mask_future() -> None:
    q = [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]]
    weights = compute_scaled_attention(q, q, causal=True)
    assert len(weights) == 3
    for i, row in enumerate(weights):
        assert abs(sum(row) - 1.0) < 1e-6
        for j in range(i + 1, len(row)):
            assert row[j] == 0.0


def test_render_attention_svg_is_valid_xml() -> None:
    trace = build_sample_trace()
    svg = render_attention_svg(trace)
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert "LatentLens" in svg
