"""Pathways run end to end, on tiny random models.

The techniques they chain are tested in Lever (tests/test_text_tools.py); the known
answers on real models are in tests/test_pathways_models.py.

Skipped when torch / transformer-lens aren't installed (the CI checks tier).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformer_lens")

from transformer_lens import HookedTransformer, HookedTransformerConfig  # noqa: E402

from seesaw.pathways import (  # noqa: E402
    attribute_audit, circuit_discovery, concept_direction, editing_comparison, factual_recall,
    feature_explain, model_diffing, probe_monitor, spurious_audit,
)
from seesaw.pathways.result import PathwayResult  # noqa: E402

PROMPTS   = ["When Mary and John went to the store, John gave a drink to",
             "When Alice and Bob went to the park, Bob handed a book to"]
CORRUPTED = ["When Mary and John went to the store, Mary gave a drink to",
             "When Alice and Bob went to the park, Alice handed a book to"]
POS, NEG  = [" Mary", " Alice"], [" John", " Bob"]


def _model(**overrides) -> HookedTransformer:
    cfg = dict(n_layers=2, d_model=32, d_head=8, n_heads=4, d_mlp=64, n_ctx=64,
               act_fn="gelu", tokenizer_name="gpt2", normalization_type="LN", seed=0)
    cfg.update(overrides)
    return HookedTransformer(HookedTransformerConfig(**cfg)).eval()


@pytest.fixture(scope="module")
def model():
    return _model()


class FakeSAE:
    """Identity 'SAE' on resid_pre of layer 1: features are the residual coordinates."""

    class _Cfg:
        class metadata:  # noqa: N801
            hook_name = "blocks.1.hook_resid_pre"
            neuronpedia_id = None

    cfg = _Cfg()

    def __init__(self, d_model: int):
        self.W_dec = torch.eye(d_model)

    def encode(self, x):
        return x


class FakeSAE0(FakeSAE):
    """The same identity 'SAE', on layer 0, for sweeping layers."""

    class _Cfg:
        class metadata:  # noqa: N801
            hook_name = "blocks.0.hook_resid_pre"
            neuronpedia_id = None

    cfg = _Cfg()


# Six aligned pairs: enough for concept_direction to hold half out.
_NAMES = [("Mary", "John"), ("Alice", "Bob"), ("Sarah", "Tom"), ("Anna", "James"),
          ("Kate", "Mark"), ("Lisa", "David")]
PAIRS_A = [f"When {a} and {b} went to the store, {b} gave a drink to" for a, b in _NAMES]
PAIRS_B = [f"When {a} and {b} went to the store, {a} gave a drink to" for a, b in _NAMES]
PAIR_POS, PAIR_NEG = [f" {a}" for a, _ in _NAMES], [f" {b}" for _, b in _NAMES]
CONCEPT_VERDICTS = {"uses_direction", "partly_uses_direction", "encoded_not_used", "not_encoded",
                    "inconclusive"}


# ── pathways (mechanics only; known answers are in test_pathways_models.py) ─────
def test_pathway_result_reports_early_stops():
    r = PathwayResult(pathway="x").stop("no_effect", "nothing moved")
    assert r.verdict == "no_effect" and r.stopped_early == "nothing moved"
    assert "`no_effect`" in r.to_markdown()


def test_pathways_run_end_to_end(model, tmp_path, monkeypatch):
    # Random weights rarely clear the effect thresholds, so lower them: this
    # checks the plumbing, not the science.
    monkeypatch.setattr(circuit_discovery, "EFFECT_MIN", -1e9)
    monkeypatch.setattr(concept_direction, "EFFECT_MIN", 0.0)
    monkeypatch.setattr(feature_explain, "EFFECT_MIN", -1e9)
    # The feature tools load the SAE for a layer; here, an identity one.
    from lens.mcp_server.src.tools import features
    fakes = {1: FakeSAE(model.cfg.d_model), 0: FakeSAE0(model.cfg.d_model)}
    monkeypatch.setattr(features, "_load", lambda m, layer: (layer, fakes[layer]))

    cd = circuit_discovery.run(model, PROMPTS, POS, NEG, tmp_path / "cd", corrupted_prompts=CORRUPTED)
    assert cd.verdict in {"circuit_found", "partial_circuit", "no_circuit"}
    roles = cd.findings
    assert not set(roles["confirmed_writers"]) & set(roles["writes_but_redundant"])
    assert set(roles["necessary_but_indirect"]) <= set(roles["confirmed_heads"])

    cd_ = concept_direction.run(model, PAIRS_A, PAIRS_B, PAIR_POS, PAIR_NEG, tmp_path / "cdir")
    assert cd_.verdict in CONCEPT_VERDICTS
    assert list(cd_.steps)[0] == "counterfactual" and "bake_check" in cd_.steps
    assert cd_.findings["split"] == {"fit": 3, "held_out": 3}
    # The old name runs the same pathway, recorded under its own name.
    aa = attribute_audit.run(model, PAIRS_A, PAIRS_B, PAIR_POS, PAIR_NEG, tmp_path / "aa")
    assert aa.pathway == "attribute_audit" and aa.verdict in CONCEPT_VERDICTS
    # Too few pairs to hold any out is a stop, not a verdict drawn from in-sample numbers.
    short = concept_direction.run(model, PROMPTS, CORRUPTED, POS, NEG, tmp_path / "short")
    assert short.verdict == "inconclusive" and short.stopped_early

    fe = feature_explain.run(model, 1, PROMPTS, POS, NEG, tmp_path / "fe")
    assert fe.verdict in {"features_explain", "partial", "not_explained"} or fe.stopped_early
    sweep = feature_explain.run(model, [1, 0], PROMPTS, POS, NEG, tmp_path / "fe2", search_neuronpedia=False)
    assert sweep.stopped_early or set(sweep.findings["explained_by_layer"]) <= {
        "blocks.1.hook_resid_pre", "blocks.0.hook_resid_pre"}
    assert "confirmed_mlps" in cd.findings


# ── tools behind the newer pathways ──────────────────────────────────────────
FACTS = ["The Eiffel Tower is located in the city of", "The Colosseum is located in the city of"]
SUBJECTS = ["The Eiffel Tower", "The Colosseum"]
ANSWERS, NEW = [" Paris", " Rome"], [" London", " Berlin"]


def test_model_diffing_finds_the_changed_block(model, tmp_path):
    import copy
    other = copy.deepcopy(model)
    with torch.no_grad():
        other.blocks[1].mlp.W_out.add_(torch.randn_like(other.blocks[1].mlp.W_out))
    assert model_diffing.run(model, other, PROMPTS, tmp_path).verdict == "localized"
    assert model_diffing.run(model, model, PROMPTS, tmp_path).verdict == "no_change"


def test_newer_pathways_run_end_to_end(model, tmp_path, monkeypatch):
    # Random weights rarely clear the thresholds; this checks the plumbing, not the science.
    monkeypatch.setattr(spurious_audit, "TASK_MIN", -1e9)
    monkeypatch.setattr(spurious_audit, "RELIANCE_MIN", 0.0)
    monkeypatch.setattr(factual_recall, "P_MIN", 0.0)
    monkeypatch.setattr(factual_recall, "CORRUPTION_MIN", -1e9)

    pm = probe_monitor.run(model, PAIRS_A, PAIRS_B, PAIRS_A[:2], PAIRS_B[:2], tmp_path / "pm")
    assert pm.verdict in {"no_signal", "does_not_transfer", "lexical_only", "monitor_works"}

    sa = spurious_audit.run(model, PAIRS_A, PAIRS_B, PAIR_POS, PAIR_NEG, tmp_path / "sa")
    assert sa.verdict in {"removable", "entangled", "not_removed"}
    assert "leace_erasure" in sa.steps

    fr = factual_recall.run(model, FACTS, SUBJECTS, ANSWERS, tmp_path / "fr")
    # Random weights give the answer ~1/vocab probability, which noise can't lower.
    assert fr.verdict in {"subject_mlp_recall", "late_site", "not_localized", "corruption_too_weak"}

    ec = editing_comparison.run(model, FACTS, SUBJECTS, ANSWERS, NEW, FACTS, FACTS[::-1],
                                ANSWERS[::-1], tmp_path / "ec")
    assert ec.verdict in {"edits_fail", "tracing_predicts_editing", "tracing_does_not_predict"}
    assert set(ec.findings["edit_scores"]) == {"0", "1"}
