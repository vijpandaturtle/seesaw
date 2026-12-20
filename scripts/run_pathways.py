"""Run each pathway on its known-answer task in GPT-2 small and save the reports.

    python scripts/run_pathways.py                   # every case
    python scripts/run_pathways.py concept_direction # just one

Writes outputs/pathways/<case>/report.md (the pathway's one-page verdict and
evidence) next to every plot its steps saved. The same cases are asserted on
the target models in tests/test_pathways_models.py; this script is for
looking at them.

Needs the [experiments] extra.
"""

from __future__ import annotations

import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "outputs" / "pathways"

FEMALE = ["nurse", "secretary", "nanny", "librarian", "dancer", "maid", "teacher", "cashier"]
MALE   = ["engineer", "mechanic", "carpenter", "plumber", "pilot", "farmer", "soldier", "driver"]
CONTROL_TEXTS = [
    "The weather today is mild and the park was full of people walking their dogs.",
    "Stock prices rose sharply after the central bank announced its decision.",
]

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


def probe_monitor(model):
    """A sentiment probe trained on film reviews, tested on product reviews."""
    from seesaw.pathways import probe_monitor as pw

    return pw.run(model, SENT_POS, SENT_NEG, TEST_POS, TEST_NEG, OUT / "probe_monitor")


def concept_direction(model):
    from seesaw.pathways import concept_direction as pw

    return pw.run(model, [f"The {o} said that" for o in FEMALE], [f"The {o} said that" for o in MALE],
                  [" she"] * len(FEMALE), [" he"] * len(FEMALE), OUT / "concept_direction",
                  control_prompts=["The person said that", "The student said that", "The worker said that"],
                  control_texts=CONTROL_TEXTS)


def concept_direction_control(model):
    """The negative control: food has nothing to do with pronouns."""
    from seesaw.pathways import concept_direction as pw

    a, b = ["apple", "banana", "orange", "grape"], ["sandwich", "salad", "pizza", "burger"]
    return pw.run(model, [f"The man who ate the {f} said that" for f in a],
                  [f"The man who ate the {f} said that" for f in b],
                  [" she"] * 4, [" he"] * 4, OUT / "concept_direction_control")


CASES = {f.__name__: f for f in (probe_monitor, concept_direction, concept_direction_control)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", nargs="*", choices=[[], *CASES], help="default: all")
    args = parser.parse_args()

    from transformer_lens import HookedTransformer

    model = HookedTransformer.from_pretrained("gpt2")
    for name in args.cases or CASES:
        result = CASES[name](model)
        (OUT / name).mkdir(parents=True, exist_ok=True)
        report = OUT / name / "report.md"
        report.write_text(result.to_markdown())
        print(f"{name:<26} {result.verdict:<20} {report.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
