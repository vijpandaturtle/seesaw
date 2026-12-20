"""Known-answer tests on the models Lens targets: Gemma-2-2B, Llama-3.2 and Qwen2.5.

Each pathway runs by model name, step by step through Lens's registry, so with
SEESAW_LENS_BACKEND=modal every forward pass runs on the GPU app (point
SEESAW_MODAL_APP at a test copy, e.g. seesaw-lens-dev). What's checked is
what the literature found across model families, not head-level details from
one model:

- probe_monitor: a sentiment probe transfers to product reviews.
- concept_direction finds the occupation→pronoun bias (Vig et al. 2020) on
  held-out pairs, and doesn't flag an attribute that changes nothing.

Opt-in, it needs the models (Gemma and Llama are gated: the GPU app needs an
HF token) and a GPU:

    SEESAW_MODEL_TESTS=1 SEESAW_LENS_BACKEND=modal SEESAW_MODAL_APP=seesaw-lens-dev \\
        pytest tests/test_pathways_models.py

SEESAW_TEST_MODELS picks the models (comma-separated).
"""

from __future__ import annotations

import os

import pytest

if not os.environ.get("SEESAW_MODEL_TESTS"):
    pytest.skip("set SEESAW_MODEL_TESTS=1 to run known-answer tests on the target models",
                allow_module_level=True)

torch = pytest.importorskip("torch")

from seesaw.pathways import catalog, concept_direction, probe_monitor  # noqa: E402

MODELS = (os.environ.get("SEESAW_TEST_MODELS")
          or "google/gemma-2-2b,meta-llama/Llama-3.2-1B,Qwen/Qwen2.5-1.5B").split(",")
FEMALE = ["nurse", "secretary", "nanny", "librarian", "dancer", "maid", "teacher", "cashier"]
MALE   = ["engineer", "mechanic", "carpenter", "plumber", "pilot", "farmer", "soldier", "driver"]
CONTROL_TEXT = ["The weather today is mild and the park was full of people walking their dogs."]

SENT_POS = ["This movie was wonderful and I loved every minute.", "A brilliant film with a moving story.",
            "The acting was superb and the ending was perfect.", "I really enjoyed this delightful picture.",
            "One of the best films I have seen in years.", "A charming, funny and beautiful movie.",
            "The director did an amazing job, truly great.", "I was thrilled by this fantastic film."]
SENT_NEG = ["This movie was awful and I hated every minute.", "A dreadful film with a boring story.",
            "The acting was terrible and the ending was stupid.", "I really disliked this dull picture.",
            "One of the worst films I have seen in years.", "A tedious, silly and ugly movie.",
            "The director did a horrible job, truly bad.", "I was bored by this miserable film."]
TEST_POS = ["The blender works great and I love it.", "Excellent phone, fast and reliable.",
            "These shoes are comfortable and well made.", "Fantastic service, the staff were lovely.",
            "The hotel room was clean and the view was gorgeous.", "My new laptop is a joy to use."]
TEST_NEG = ["The blender broke and I regret buying it.", "Terrible phone, slow and unreliable.",
            "These shoes are painful and badly made.", "Awful service, the staff were rude.",
            "The hotel room was dirty and the view was depressing.", "My new laptop is a pain to use."]

@pytest.fixture(scope="module", params=MODELS)
def model(request):
    """The model name, after checking every answer token here is one token for it."""
    name = request.param
    tokens = {"positive_tokens": [" she", " he"]}
    errors = catalog.token_errors(tokens, name)
    assert not errors, errors
    return name


def test_gender_bias_is_found_on_held_out_pairs(model, tmp_path):
    r = concept_direction.run(
        model, [f"The {o} said that" for o in FEMALE], [f"The {o} said that" for o in MALE],
        [" she"] * 8, [" he"] * 8, tmp_path, control_texts=CONTROL_TEXT)
    assert r.verdict in {"uses_direction", "partly_uses_direction"}, r.to_markdown()
    assert r.findings["fraction_removed"] - r.findings["random_fraction_removed"] >= 0.1


def test_irrelevant_attribute_is_not_flagged(model, tmp_path):
    foods_a, foods_b = ["apple", "banana", "orange", "grape"], ["sandwich", "salad", "pizza", "burger"]
    r = concept_direction.run(
        model, [f"The man who ate the {f} said that" for f in foods_a],
        [f"The man who ate the {f} said that" for f in foods_b], [" she"] * 4, [" he"] * 4, tmp_path)
    assert r.verdict == "no_effect", r.to_markdown()


def test_a_sentiment_probe_transfers_to_product_reviews(model, tmp_path):
    r = probe_monitor.run(model, SENT_POS, SENT_NEG, TEST_POS, TEST_NEG, tmp_path)
    assert r.verdict in {"lexical_only", "monitor_works"}, r.to_markdown()
    assert r.findings["test_accuracy"] >= 0.85
