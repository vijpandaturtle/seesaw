"""Lens's tool wiring: the catalog agrees with the registry, and every tool runs through dispatch.

shared/lens_tools.py is what Scout, Quill and the graders read; TOOL_REGISTRY
is what Lens runs. If they disagree, Scout plans experiments Lens can't run
or the graders reject ones it can — so they're checked against each other.

The dispatch test sends each tool through normalize_tool_kwargs and
run_in_sandbox exactly as run_experiment does, on a tiny random model, so a
wrapper whose signature, kwargs contract or result shape is wrong fails here
rather than mid-pipeline.
"""

from __future__ import annotations

import json

import pytest

from shared.evidence import trust
from shared.lens_tools import BACKENDS, LENS_TOOLS, catalog, names


@pytest.fixture(autouse=True)
def _default_backend(monkeypatch):
    """Dispatch reads SEESAW_INTERP_BACKEND; these tests are about the default one."""
    monkeypatch.delenv("SEESAW_INTERP_BACKEND", raising=False)


@pytest.mark.parametrize("backend", BACKENDS)
def test_catalog_kinds_are_known(backend):
    assert {t.kind for t in catalog(backend).values()} <= {"descriptive", "estimate", "causal"}
    assert names("causal", backend) and names("descriptive", backend)


def test_backend_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv("SEESAW_INTERP_BACKEND", raising=False)
    assert catalog() is LENS_TOOLS
    monkeypatch.setenv("SEESAW_INTERP_BACKEND", "seesaw")
    assert catalog() is LENS_TOOLS
    monkeypatch.setenv("SEESAW_INTERP_BACKEND", "lever")
    with pytest.raises(ValueError):
        catalog()


torch = pytest.importorskip("torch")
pytest.importorskip("transformer_lens")

from transformer_lens import HookedTransformer, HookedTransformerConfig  # noqa: E402

from lens.mcp_server.src.app.sandbox import run_in_sandbox  # noqa: E402
from lens.mcp_server.src.tools import (  # noqa: E402
    TOOL_REGISTRY, normalize_tool_kwargs, prompt_pairs_from_specs, registry,
)

PROMPTS   = ["When Mary and John went to the store, John gave a drink to",
             "When Alice and Bob went to the park, Bob handed a book to"]
CORRUPTED = ["When Mary and John went to the store, Mary gave a drink to",
             "When Alice and Bob went to the park, Alice handed a book to"]

# What a plan would supply, by argument name. Deliberately one shared pool:
# normalize_tool_kwargs must drop what a tool doesn't take.
PLAN_KWARGS = {
    "positive_tokens":   [" Mary"],         # one pair, broadcast across prompts
    "negative_tokens":   [" John"],
    "corrupted_prompts": CORRUPTED,         # routed to counterfactual_prompts where needed
    "heads":             ["L1H2", "L0H1"],
    "edges":             ["L0H1->L1H2.q", "L1H2->logits"],
    "subjects":          ["When Mary and John", "When Alice and Bob"],
    "target_tokens":     [" Paris", " Rome"],
    "test_prompts":      PROMPTS,
    "test_counterfactual_prompts": CORRUPTED,
}


@pytest.mark.parametrize("backend", BACKENDS)
def test_catalog_matches_registry(backend):
    assert list(catalog(backend)) == list(registry(backend))


# Two architectures: GPT-2's (learned positions, LayerNorm, one KV head per
# head), and the one Gemma-2, Llama-3.2 and Qwen2.5 share (rotary positions,
# RMSNorm, gated MLP, grouped-query attention with two query heads per KV head).
ARCHITECTURES = {
    "gpt2-style": dict(act_fn="gelu", normalization_type="LN"),
    "llama-style": dict(act_fn="silu", normalization_type="RMS", gated_mlp=True, n_key_value_heads=2,
                        positional_embedding_type="rotary", rotary_dim=8),
}


@pytest.fixture(scope="module", params=list(ARCHITECTURES))
def model(request):
    cfg = HookedTransformerConfig(
        n_layers=2, d_model=32, d_head=8, n_heads=4, d_mlp=64, n_ctx=64,
        tokenizer_name="gpt2", seed=0, **ARCHITECTURES[request.param])
    return HookedTransformer(cfg).eval()


@pytest.mark.parametrize("tool", list(LENS_TOOLS))
def test_every_tool_runs_through_dispatch(tool, model, tmp_path):
    # model_diff loads other_model by name; in-process it can take the model itself.
    plan = dict(PLAN_KWARGS, other_model=model) if tool == "model_diff" else PLAN_KWARGS
    kwargs, missing, _ = normalize_tool_kwargs(tool, plan, len(PROMPTS))
    assert not missing, f"{tool} needs {missing}, which a plan using the documented names would provide"
    result = run_in_sandbox(
        TOOL_REGISTRY[tool],
        tool_kwargs={"model": model, "prompts": PROMPTS, "output_dir": tmp_path, **kwargs},
        experiment_name=tool, tool=tool,
    )
    assert result.status == "success", result.error
    assert result.tool == tool
    json.dumps(result.data)                                  # goes into the bundle as JSON
    assert all(p.exists() for p in result.plot_paths)
    # Every control shared/evidence.py looks for has to be a key the tool returns,
    # or every result would be labelled incomplete.
    missing = [c.key for c in trust(tool, "seesaw").controls if c.key not in result.data]
    assert not missing, f"{tool} doesn't return its controls {missing}"


def test_other_names_for_the_contrast_prompts_are_accepted():
    for name in ("corrupted_prompts", "contrast_prompts", "counterfactuals"):
        kwargs, _, dropped = normalize_tool_kwargs("linear_probe", {name: CORRUPTED}, 2)
        assert kwargs == {"counterfactual_prompts": CORRUPTED} and not dropped


def test_follow_ups_can_recover_a_plans_prompt_pairs():
    specs = [
        {"prompts": PROMPTS, "tool_kwargs": {"corrupt_prompts": CORRUPTED}},
        {"prompts": ["The nurse said that"], "tool_kwargs": {"counterfactual_prompts": ["The pilot said that"]}},
        {"prompts": ["x"], "tool_kwargs": {}},
    ]
    pairs = prompt_pairs_from_specs(specs)
    assert pairs == {"\n".join(PROMPTS): CORRUPTED, "The nurse said that": ["The pilot said that"]}
