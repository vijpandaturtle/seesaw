"""Seesaw's mechanistic interpretability toolkit — the actual science.

This package has no knowledge of agents, MCP, or LangGraph. Every function
here takes a loaded model plus plain arguments and returns an `InterpResult`
(raw numbers and, where relevant, saved plot paths) — nothing agent-shaped.

`lens/mcp_server/src/tools/` is the thin layer on top: it calls into here and
wraps the result into an `ExperimentResult` (adds a `summary` slot for the
LLM's interpretation, a `status`, and registers as an MCP tool). That means
every function in this package is independently usable — from a notebook,
from an eval grader, or from a future agent that isn't Lens — without pulling
in any of that.

Seesaw is about probes as runtime monitors, so the toolkit is what a probe
needs:

    interp/
    ├── metrics.py      — logit diff and last-token positions, shared by every tool
    ├── probing/        — linear probes, difference-of-means directions, and
    │                     transfer to held-out texts against text-only baselines
    ├── black_box/      — counterfactual evaluation (inputs and outputs only)
    ├── steering/       — steering vectors along a probe's direction
    └── model_editing/  — directional ablation: does the model use the probe's direction?

Needs the `[experiments]` extra (torch, transformer-lens, matplotlib). Nothing
in this package is imported eagerly by plain `import seesaw` — see
seesaw/__init__.py's lazy attribute resolution.
"""
