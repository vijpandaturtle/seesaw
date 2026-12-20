"""Mechanics of the seesaw.interp techniques behind probes, on tiny random models.

Every test here holds for any weights, so it runs in seconds and needs no
download. Skipped when torch / transformer-lens aren't installed (the CI
checks tier).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformer_lens")

from transformer_lens import HookedTransformer, HookedTransformerConfig  # noqa: E402

from seesaw.interp._helpers import parse_head, top_heads  # noqa: E402
from seesaw.interp.black_box import counterfactual  # noqa: E402
from seesaw.interp.metrics import logit_diff, recovery  # noqa: E402
from seesaw.interp.model_editing import directional_ablation  # noqa: E402
from seesaw.interp.probing import linear_probe, transfer  # noqa: E402
from seesaw.interp.steering import steering_vector  # noqa: E402
from seesaw.pathways import concept_direction, probe_monitor  # noqa: E402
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


# Six aligned pairs: enough for concept_direction to hold half out.
_NAMES = [("Mary", "John"), ("Alice", "Bob"), ("Sarah", "Tom"), ("Anna", "James"),
          ("Kate", "Mark"), ("Lisa", "David")]
PAIRS_A = [f"When {a} and {b} went to the store, {b} gave a drink to" for a, b in _NAMES]
PAIRS_B = [f"When {a} and {b} went to the store, {a} gave a drink to" for a, b in _NAMES]
PAIR_POS, PAIR_NEG = [f" {a}" for a, _ in _NAMES], [f" {b}" for _, b in _NAMES]
CONCEPT_VERDICTS = {"uses_direction", "partly_uses_direction", "encoded_not_used", "not_encoded",
                    "inconclusive"}


# ── helpers and metrics ──────────────────────────────────────────────────────
def test_head_names_round_trip():
    assert parse_head("L9H9") == (9, 9)
    assert top_heads(torch.tensor([[3.0, -5.0], [1.0, 2.0]]), 2) == [("L0H0", 3.0), ("L1H1", 2.0)]
    assert top_heads(torch.tensor([[-1.0, -2.0]]), 3) == []


def test_logit_diff_reads_per_prompt_positions():
    logits = torch.zeros(2, 3, 5)
    logits[0, 1, 2], logits[1, 2, 4] = 4.0, 7.0
    out = logit_diff(logits, [2, 4], [0, 0], torch.tensor([1, 2]))
    assert out.tolist() == [4.0, 7.0]
    assert recovery(patched=1.0, corrupt=0.0, clean=2.0) == 0.5


# ── causal interventions ─────────────────────────────────────────────────────
# ── probes, steering and directional ablation ───────────────────────────────
def test_counterfactual_of_itself_has_no_effect(model, tmp_path):
    r = counterfactual.compute(model, PROMPTS, PROMPTS, POS, NEG, tmp_path)
    assert r.data["mean_effect"] == pytest.approx(0.0, abs=1e-5)


def test_probe_fits_separable_data():
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(40, 16, generator=gen)
    y = (x[:, 0] > 0).float()
    pred = linear_probe._fit_predict(x, y, x, weight_decay=1e-3)
    assert (pred.float() == y).float().mean().item() >= 0.95


def test_probe_reports_a_shuffled_label_control(model, tmp_path):
    r = linear_probe.compute(model, PROMPTS + CORRUPTED, CORRUPTED + PROMPTS, tmp_path, n_shuffles=2)
    assert 0.0 <= r.data["shuffled_accuracy"] <= 1.0
    assert linear_probe.compute(model, PROMPTS, CORRUPTED, tmp_path, n_shuffles=0).data[
        "shuffled_accuracy"] is None


def test_steering_controls(model, tmp_path):
    direction = torch.randn(model.cfg.d_model).tolist()
    r = steering_vector.compute(model, PROMPTS, POS, NEG, direction, 0, tmp_path, alphas=[-1.0, 0.0, 1.0])
    assert r.data["random_abs_slope"] >= 0 and r.data["control_loss_alpha"] == -1.0
    # With no push at all, the loss check has nothing to change.
    still = steering_vector.compute(model, PROMPTS, POS, NEG, direction, 0, tmp_path, alphas=[0.0, 0.0])
    assert still.data["control_loss_after"] == pytest.approx(still.data["control_loss_before"])


def test_directional_ablation_removes_the_component(model):
    unit = torch.nn.functional.normalize(torch.randn(model.cfg.d_model), dim=0)
    (name, project_out), *_ = directional_ablation._hooks(model, unit)
    x = torch.randn(2, 5, model.cfg.d_model)
    assert (project_out(x, None) @ unit).abs().max().item() < 1e-5


def test_removing_a_zero_effect_direction_reports_nothing_removed(model, tmp_path):
    r = directional_ablation.compute(
        model, PROMPTS, POS, NEG, torch.randn(model.cfg.d_model).tolist(), tmp_path,
        counterfactual_prompts=PROMPTS, n_random=1)
    assert r.data["fraction_removed"] == 0.0     # gap is 0, so nothing to remove


def test_baked_weights_match_the_hooks(model):
    direction = torch.randn(model.cfg.d_model).tolist()
    tokens = model.to_tokens(PROMPTS)
    unit = torch.tensor(direction) / torch.tensor(direction).norm()
    with torch.no_grad(), model.hooks(fwd_hooks=directional_ablation._hooks(model, unit)):
        hooked = model(tokens)
    with torch.no_grad(), directional_ablation.orthogonalized(model, direction):
        baked = model(tokens)
    assert torch.allclose(hooked, baked, atol=1e-4)


def test_probe_transfer_reports_its_baselines(model, tmp_path):
    a = ["I love this", "This is great", "Wonderful day", "So happy now"]
    b = ["I hate this", "This is awful", "Terrible day", "So sad now"]
    r = transfer.compute(model, a, b, a[:2], b[:2], tmp_path, n_shuffles=2)
    for key in ("test_accuracy", "shuffled_accuracy", "embedding_accuracy", "text_baseline_accuracy"):
        assert 0.0 <= r.data[key] <= 1.0


# ── pathways ─────────────────────────────────────────────────────────────────
def test_pathway_result_reports_early_stops():
    r = PathwayResult(pathway="x").stop("no_effect", "nothing moved")
    assert r.verdict == "no_effect" and r.stopped_early == "nothing moved"
    assert "`no_effect`" in r.to_markdown()


def test_pathways_run_end_to_end(model, tmp_path, monkeypatch):
    # Random weights rarely clear the effect thresholds, so lower them: this
    # checks the plumbing, not the science.
    monkeypatch.setattr(concept_direction, "EFFECT_MIN", 0.0)

    cd = concept_direction.run(model, PAIRS_A, PAIRS_B, PAIR_POS, PAIR_NEG, tmp_path / "cdir")
    assert cd.verdict in CONCEPT_VERDICTS
    assert list(cd.steps)[0] == "counterfactual" and "bake_check" in cd.steps
    assert cd.findings["split"] == {"fit": 3, "held_out": 3}
    # Too few pairs to hold any out is a stop, not a verdict drawn from in-sample numbers.
    short = concept_direction.run(model, PROMPTS, CORRUPTED, POS, NEG, tmp_path / "short")
    assert short.verdict == "inconclusive" and short.stopped_early

    pm = probe_monitor.run(model, PAIRS_A, PAIRS_B, PAIRS_A[:2], PAIRS_B[:2], tmp_path / "pm")
    assert pm.verdict in {"no_signal", "does_not_transfer", "lexical_only", "monitor_works"}
