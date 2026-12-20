"""Hand-coded pathways — expert recipes that chain Lens's tools to answer an interp question.

A single `seesaw.interp` function answers a narrow question ("at which layer is
this concept decodable?"). A pathway is the sequence a researcher would
actually run, where each step's output decides the next step's inputs: a probe
finds the layer, held-out texts test whether it transfers, and removing its
direction tests whether the model uses it.

Pathways sit between the library and the agents:

    seesaw.interp      — single techniques, pure functions
    lens tool registry — those techniques as tools, run in-process or on Modal
    seesaw.pathways    — fixed, hand-written chains of those tools  ← here
    lens (the graph)   — an LLM choosing tools on its own

Every step is a call to a tool in Lens's registry, through
seesaw.pathways.tools: the same tools, run the same way (on the GPU app when
SEESAW_LENS_BACKEND=modal), as Lens's own experiments. Nothing else of Lens's
is used (no MCP, LangGraph or LLM), so a pathway is the expert baseline Lens
can be evaluated against: the same tools, chained by hand instead of by the
agent.

Each pathway is a module exposing `run(model, ..., output_dir) -> PathwayResult`,
where `model` is a loaded HookedTransformer or a model name,
and follows the same shape: measure (is there an effect?) → nominate (cheap
ranking of every candidate) → verify (real interventions on the shortlist) →
conclude (fixed thresholds, named as module constants, produce a verdict).

Built:
    probe_monitor      — would a probe on the activations make a good detector for X?
    concept_direction  — is the probe's concept a direction the model uses, and can it be
                         removed or steered?

Each is checked against a known answer in tests/test_pathways_models.py.
"""

from .result import PathwayResult

__all__ = ["PathwayResult"]
