"""What Lens needs to run Gemma-2, Llama-3.2 and Qwen2.5: GPU routing and circuit tracing.

The techniques themselves are tested on this architecture in Lever
(tests/test_text_modern_models.py). Known answers on the real models are in
tests/test_pathways_models.py.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformer_lens")

from transformer_lens import HookedTransformer, HookedTransformerConfig  # noqa: E402

from lens.mcp_server.src.config.settings import GPU_LARGE, GPU_SMALL, gpu_for  # noqa: E402
from lens.mcp_server.src.tools import circuit_tracing as tracing_tool  # noqa: E402

PROMPTS   = ["When Mary and John went to the store, John gave a drink to",
             "When Alice and Bob went to the park, Bob handed a book to"]
CORRUPTED = ["When Mary and John went to the store, Mary gave a drink to",
             "When Alice and Bob went to the park, Alice handed a book to"]
POS, NEG  = [" Mary", " Alice"], [" John", " Bob"]


@pytest.fixture(scope="module")
def model():
    cfg = HookedTransformerConfig(
        n_layers=2, d_model=32, d_head=8, n_heads=4, n_key_value_heads=2, d_mlp=64, n_ctx=64,
        act_fn="silu", gated_mlp=True, positional_embedding_type="rotary", rotary_dim=8,
        normalization_type="RMS", tokenizer_name="gpt2", seed=0)
    return HookedTransformer(cfg).eval()


# ── routing and loading ──────────────────────────────────────────────────────
def test_models_route_to_a_gpu_by_size():
    for name in ("google/gemma-2-2b", "meta-llama/Llama-3.2-1B", "meta-llama/Llama-3.2-3B",
                 "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B"):
        assert gpu_for(name) == GPU_SMALL, name
    for name in ("Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct"):
        assert gpu_for(name) == GPU_LARGE, name


# ── circuit tracing's model ──────────────────────────────────────────────────
@pytest.mark.parametrize("name,expected", [("gemma-2-2b", "gemma-2-2b"), ("Qwen3-4B", "qwen3-4b"),
                                           ("Llama-3.2-1B", "gemma-2-2b")])
def test_circuit_tracing_traces_on_the_plans_model_when_neuronpedia_can(name, expected, model, tmp_path,
                                                                       monkeypatch):
    seen = []

    def fake(output_dir, prompt, slug, model_id, allow_generate, top_k):
        seen.append(model_id)
        from lever.text.result import InterpResult
        return InterpResult(data={})

    monkeypatch.setattr(tracing_tool._circuit_tracing, "compute", fake)
    monkeypatch.setattr(model.cfg, "model_name", name)
    r = tracing_tool.run_circuit_tracing(model, PROMPTS, output_dir=tmp_path)
    assert seen == [expected]
    assert ("note" in r.data) == (expected != tracing_tool.GRAPH_MODELS.get(name))
