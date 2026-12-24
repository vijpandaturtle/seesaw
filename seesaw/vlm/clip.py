"""CLIP: which heads write the predicted label, and does removing them change the prediction?

CLIP has no vocabulary: it classifies by cosine similarity between the image
embedding and text embeddings of candidate labels. So here `prompts` are those
labels ("a photo of a dog", "a photo of a cat", ...), and every image is scored
against all of them.

- direct_effects (descriptive) — lever's exact decomposition of the image
  embedding into embed + per-head + per-MLP terms (Gandelsman et al. 2023),
  each projected onto the labels: how much each component *directly* pushes the
  predicted label above the average label. Direct only; a head that matters by
  feeding later layers shows up small.
- head_ablation (causal) — zero named heads (each alone, then all together) and
  measure the drop in the predicted label's probability and how often the
  prediction flips.

Head names follow seesaw's convention, "L<layer>H<head>", e.g. "L11H4".
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import torch

matplotlib.use("Agg")

from lever.text.result import InterpResult

from .inputs import load_image

TOP_K = 12


def _component_name(name: str) -> str:
    """lever's "L3.H5" / "L3.mlp" -> seesaw's "L3H5" / "L3MLP"."""
    return name.replace(".H", "H").replace(".mlp", "MLP").replace(".attn_bias", "ATTN_BIAS")


def _parse_head(name: str) -> tuple[int, int]:
    m = re.fullmatch(r"L(\d+)H(\d+)", name.strip())
    if not m:
        raise ValueError(f"bad head name {name!r}; expected e.g. 'L11H4'")
    return int(m[1]), int(m[2])


def _pixels(clip, ref: str) -> torch.Tensor:
    from lever import pixels

    return pixels(clip, load_image(ref))


def _label_embeddings(clip, labels: list[str]) -> torch.Tensor:
    """Unit-norm text embeddings [n_labels, d]."""
    from lever.evaluate.readouts import encode_text

    return encode_text(clip, clip.processor.tokenizer, labels)


def _scale(clip) -> float:
    return clip.model.logit_scale.exp().item()


def _scores(clip, text: torch.Tensor, pv: torch.Tensor) -> torch.Tensor:
    """Label probabilities [n_labels] for one preprocessed image."""
    with clip.record(["vision.out"]) as cache:
        clip.model.get_image_features(pixel_values=pv)
    emb = cache["vision.out"][0]
    return (_scale(clip) * (emb / emb.norm()) @ text.T).softmax(-1).cpu()


@torch.no_grad()
def direct_effects(clip, prompts: list[str], images: list[str], output_dir: Path) -> InterpResult:
    from lever import decompose_image_embedding

    output_dir.mkdir(parents=True, exist_ok=True)
    text = _label_embeddings(clip, prompts)
    n_layers, n_heads = clip.n_layers("vision"), clip.tower("vision").n_heads
    grid = torch.zeros(n_layers, n_heads)
    totals: dict[str, float] = {}
    predictions = []
    for ref in images:
        pv = _pixels(clip, ref)
        comps, names = decompose_image_embedding(clip, pv)       # [1, n, d], sums to the embedding
        emb = comps.sum(1)
        contrib = _scale(clip) * (comps[0] @ text.T) / emb.norm()   # [n, labels]: sums to the label logits
        logits = contrib.sum(0)
        pred = int(logits.argmax())
        probs = logits.softmax(-1)
        predictions.append({"image": ref, "label": prompts[pred], "prob": round(probs[pred].item(), 4)})
        margin = (contrib[:, pred] - contrib.mean(1)).cpu()      # push toward the prediction over the average label
        for name, v in zip(names, margin.tolist()):
            key = _component_name(name)
            totals[key] = totals.get(key, 0.0) + v / len(images)
            if m := re.fullmatch(r"L(\d+)H(\d+)", key):
                grid[int(m[1]), int(m[2])] += v / len(images)

    ranked = sorted(((k, v) for k, v in totals.items() if k not in ("embed", "ln_bias")),
                    key=lambda kv: -abs(kv[1]))[:TOP_K]
    top_heads = [k for k, v in sorted(((k, v) for k, v in totals.items() if re.fullmatch(r"L\d+H\d+", k)),
                                      key=lambda kv: -kv[1])[:TOP_K]]

    fig, ax = plt.subplots(figsize=(max(5, 0.45 * n_heads + 2), max(4, 0.35 * n_layers + 1)))
    lim = grid.abs().max().item() or 1.0
    im = ax.imshow(grid.numpy(), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xlabel("Head")
    ax.set_ylabel("Layer")
    ax.set_title("CLIP Direct Effects — push toward the predicted label")
    fig.colorbar(im, ax=ax, fraction=0.04)
    plt.tight_layout()
    plot_path = output_dir / "clip_direct_effects.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return InterpResult(
        plot_paths=[plot_path],
        data={
            "predictions":    predictions,
            "top_components": [{"component": k, "direct_effect": round(v, 4)} for k, v in ranked],
            "top_heads":      top_heads,
            "head_grid":      [[round(v, 4) for v in row] for row in grid.tolist()],
            "labels":         prompts,
        },
    )


def _zero_heads(clip, heads: list[tuple[int, int]]):
    """Zero these heads' outputs at every position, while the block runs."""
    by_layer: dict[int, list[int]] = {}
    for l, h in heads:
        by_layer.setdefault(l, []).append(h)

    def zero(hs):
        def fn(z):                      # [batch, tokens, heads, d_head]
            z = z.clone()
            z[..., hs, :] = 0
            return z
        return fn

    return clip.patch({f"vision.blocks.{l}.attn.z": zero(hs) for l, hs in by_layer.items()})


@torch.no_grad()
def head_ablation(clip, prompts: list[str], images: list[str], heads: list[str], output_dir: Path) -> InterpResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    parsed = [_parse_head(h) for h in heads]
    n_layers, n_heads = clip.n_layers("vision"), clip.tower("vision").n_heads
    for l, h in parsed:
        if l >= n_layers or h >= n_heads:
            raise ValueError(f"L{l}H{h} is out of range for {n_layers} layers x {n_heads} heads")
    text = _label_embeddings(clip, prompts)
    conditions = [(h, [p]) for h, p in zip(heads, parsed)] + [("all together", parsed)]
    drop = {c: 0.0 for c, _ in conditions}
    flips = {c: 0 for c, _ in conditions}
    for ref in images:
        pv = _pixels(clip, ref)
        base = _scores(clip, text, pv)
        pred = int(base.argmax())
        for cond, hs in conditions:
            with _zero_heads(clip, hs):
                after = _scores(clip, text, pv)
            drop[cond] += (base[pred] - after[pred]).item() / len(images)
            flips[cond] += int(after.argmax() != pred)

    fig, ax = plt.subplots(figsize=(max(6, 0.5 * len(conditions) + 2), 4))
    ax.bar(range(len(conditions)), [drop[c] for c, _ in conditions],
           color=["#4575b4"] * len(heads) + ["#d73027"])
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels([c for c, _ in conditions], rotation=45, ha="right", fontsize=8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("drop in predicted label's probability")
    ax.set_title("CLIP Head Ablation (zero)")
    plt.tight_layout()
    plot_path = output_dir / "clip_head_ablation.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return InterpResult(
        plot_paths=[plot_path],
        data={
            "prob_drop":     {c: round(v, 4) for c, v in drop.items()},
            "flip_rate":     {c: round(flips[c] / len(images), 4) for c in flips},
            "heads":         heads,
            "n_images":      len(images),
            "labels":        prompts,
        },
    )
