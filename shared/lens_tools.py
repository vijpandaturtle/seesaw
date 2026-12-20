"""The Lens tool catalog: every tool's name, what kind of evidence it gives, and one line on what it does.

The single list Scout's plan template, Quill's follow-up prompt, Lens's own
prompts and the eval graders all read, so adding a tool to Lens means adding it
here once rather than in five hand-kept copies. No torch import: Scout, Quill
and the graders run without the experiment stack.

Seesaw is about probes as runtime monitors, so the catalog is small: tools
that train and stress-test a probe, and the interventions that check whether
the probe's direction is one the model actually uses. There is one backend,
`seesaw` (seesaw.interp on TransformerLens text models); SEESAW_INTERP_BACKEND
may name it and nothing else.

tests/test_lens_tools.py checks the catalog matches Lens's registry exactly.

Kinds:
- descriptive — shows what the model represents or attends to; no causal claim.
- estimate    — a gradient-based approximation of a causal effect. Ranks
                candidates cheaply; never report its numbers as effects.
- causal      — an intervention: changes the model and measures what follows.
"""

from __future__ import annotations

import os
from typing import Literal, NamedTuple

Kind = Literal["descriptive", "estimate", "causal"]
Backend = Literal["seesaw"]
BACKENDS: tuple[Backend, ...] = ("seesaw",)


class LensTool(NamedTuple):
    kind: Kind
    summary: str


LENS_TOOLS: dict[str, LensTool] = {
    # ── descriptive ──────────────────────────────────────────────────────────
    "answer_scores": LensTool(
        "descriptive", "the answer token's probability on each prompt, and its logit diff over negative_tokens: "
                       "does the model do the task at all?"),
    "counterfactual": LensTool(
        "descriptive", "swap one attribute in the input (counterfactual_prompts) and measure how far the "
                       "output moves; inputs and outputs only"),
    "linear_probe": LensTool(
        "descriptive", "is a concept linearly decodable from the residual stream, and from which layer "
                       "(prompts vs counterfactual_prompts)"),
    "probe_transfer": LensTool(
        "descriptive", "train a probe on prompts vs counterfactual_prompts and score it on held-out test_prompts vs "
                       "test_counterfactual_prompts, against shuffled labels, embeddings alone and bag-of-words"),
    # ── causal ───────────────────────────────────────────────────────────────
    "steering_vector": LensTool(
        "causal", "add the prompts-minus-counterfactuals direction to the counterfactual prompts at a layer and "
                  "sweep its strength"),
    "directional_ablation": LensTool(
        "causal", "remove that direction from the residual stream everywhere: does the gap between prompts and "
                  "counterfactuals close, vs random directions?"),
}

_CATALOGS: dict[str, dict[str, LensTool]] = {"seesaw": LENS_TOOLS}

# The model a job runs on when the user names none (CLI without --model).
# Open on Hugging Face, so a first job needs no token or license approval.
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B"

# The models Lens runs (TransformerLens names), with what each can and can't
# do. The dashboard offers the same list. GPU sizes are shared/gpus.py's.
MODELS: dict[str, str] = {
    "google/gemma-2-2b": "gated (needs the HF token)",
    "meta-llama/Llama-3.2-1B": "gated",
    "meta-llama/Llama-3.2-3B": "gated",
    "Qwen/Qwen2.5-0.5B": "small and fast; open",
    "Qwen/Qwen2.5-1.5B": "open",
    "Qwen/Qwen2.5-3B": "open",
    "Qwen/Qwen2.5-7B": "runs on an A100 (costs about 3x more per second); open",
    "Qwen/Qwen2.5-7B-Instruct": "the instruction-tuned 7B; A100; open",
}


def models_brief() -> str:
    """The supported models as a bullet list, for Scout's prompts."""
    return "\n".join(f"- `{m}`: {note}" for m, note in MODELS.items())

# What Scout and Lens's planner are told about models and inputs, per backend.
PLANNING_NOTES: dict[str, str] = {
    "seesaw": (
        "Experiments run with TransformerLens on Modal GPUs, on the models the user chose for the job "
        "(each experiment names one of them, written in full). What each model supports: "
        + "; ".join(f"{m}: {note}" for m, note in MODELS.items()) + ". "
        "A probe is only as good as its held-out texts: give probe_transfer test texts from a different "
        "source, topic or phrasing than the training texts."
    ),
}


# Nominate-then-verify chains: what follows what.
TOOL_CHAINS: dict[str, str] = {
    "seesaw": (
        "answer_scores or counterfactual (is there a behaviour at all?) -> linear_probe (where is it "
        "decodable?) -> probe_transfer (does the probe hold up on held-out texts, beyond text-only "
        "baselines?) -> directional_ablation or steering_vector (does the model use that direction?)."
    ),
}


def active_backend() -> Backend:
    """SEESAW_INTERP_BACKEND, defaulting to seesaw. Read per call, so tests can switch it."""
    backend = (os.environ.get("SEESAW_INTERP_BACKEND") or "seesaw").strip().lower()
    if backend not in BACKENDS:
        raise ValueError(f"SEESAW_INTERP_BACKEND={backend!r}; expected one of {BACKENDS}")
    return backend  # type: ignore[return-value]


def catalog(backend: Backend | None = None) -> dict[str, LensTool]:
    """The tool catalog for `backend`, or for the active backend."""
    return _CATALOGS[backend or active_backend()]


def planning_notes(backend: Backend | None = None) -> str:
    return PLANNING_NOTES[backend or active_backend()]


def tool_chains(backend: Backend | None = None) -> str:
    return TOOL_CHAINS[backend or active_backend()]


def names(kind: Kind | None = None, backend: Backend | None = None) -> list[str]:
    """Tool names, optionally of one kind, in catalog order."""
    return [n for n, t in catalog(backend).items() if kind is None or t.kind == kind]


def markdown_table(backend: Backend | None = None) -> str:
    """| Tool | Kind | What it does | — for prompts that list the toolset."""
    rows = ["| Tool | Kind | What it does |", "|---|---|---|"]
    rows += [f"| `{n}` | {t.kind} | {t.summary} |" for n, t in catalog(backend).items()]
    return "\n".join(rows)


def bullet_list(backend: Backend | None = None) -> str:
    """- `name` (kind) — summary"""
    return "\n".join(f"- `{n}` ({t.kind}) — {t.summary}" for n, t in catalog(backend).items())
