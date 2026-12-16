# LatentLens

**Interactive Transformer Attention, KV-Cache & MoE Expert Routing Visualizer**

[Launch Live Canvas Explorer](https://gaurav06poddar.github.io/latent-lens/)

<div align="center">
  <img src="./assets/attention-flow.svg" alt="LatentLens Animated Attention & MoE Routing" width="100%" />
</div>

## Highlights

- **Pure-Python Attention & Routing Engine** (`latent_lens/attention.py`): Computes causal scaled dot-product attention (`softmax(QK^T / sqrt(d_k))`), KV page occupancy metrics, and Top-2 Mixture-of-Experts routing traces.
- **Animated SVG Export** (`latent_lens/svg_export.py`): Generates zero-JavaScript, GitHub-safe dark-mode SVGs with `<animateMotion>` token pulses for embedding directly in READMEs and reports.
- **Interactive Canvas Explorer** (`docs/index.html`): Scrub across layers (`1..32`), switch attention heads, and hover tokens to inspect causal attention arcs and active MoE experts in real time.

## Quickstart

```bash
python3 -m latent_lens.cli --out assets/attention-flow.svg
pytest -v
```
