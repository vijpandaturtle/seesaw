"""What Seesaw is for: probes as runtime monitors, as use cases with a job to do, a score and a baseline.

A pathway is a method (train and transfer a probe, remove its direction). A use
case is the job someone wants done with it, scored by an outcome metric and
compared with the best way to do it without interpretability. Each sits in an
area: monitor (build a probe that flags a behavior at runtime) or check (test
whether what the probe reads is something the model actually uses, rather
than a shortcut). The pathways are how a use case gets done.

Each use case says honestly how far Seesaw gets with it:

- `runnable`: a pathway does the job and measures the outcome against its baseline.
- `partial`: a pathway does the job, but the outcome metric or the baseline arm
  isn't there yet. `gap` says what's missing.
- `planned`: no pathway yet. `gap` says what it needs.

The job store and Scout read this without importing torch.
`seesaw use-cases --json PATH` writes it as JSON.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, NamedTuple

from seesaw.pathways.catalog import PATHWAYS

Status = Literal["runnable", "partial", "planned"]
Area = Literal["monitor", "check"]

STATUSES: tuple[Status, ...] = ("runnable", "partial", "planned")
# What a use case does for safety, in the order the dashboard shows them.
AREAS: dict[Area, str] = {
    "monitor": "Monitor: build a probe that flags a behavior at runtime",
    "check": "Check: does the probe read something the model actually uses?",
}


class UseCase(NamedTuple):
    title: str
    # The question someone brings, in their words.
    question: str
    # How a result is scored.
    metric: str
    # The best way to do the job without interpretability, which the metric is compared with.
    baseline: str
    status: Status
    # monitor (build a probe) or check (test what it reads).
    area: Area
    # The pathways that do the job, the main one first. Empty when planned.
    pathways: tuple[str, ...] = ()
    # What stands between the use case and `runnable`. Empty when runnable.
    gap: str = ""
    # A question to start from, ideally one whose answer is already known.
    example: str = ""


USE_CASES: dict[str, UseCase] = {
    # ── Monitor: build a probe that flags a behavior at runtime ──────────────
    "build_a_safety_monitor": UseCase(
        "Build a safety monitor",
        "Would a monitor on the model's activations flag deception, prompt injection or harmful "
        "intent on new texts, better than the words alone?",
        metric="held-out accuracy of the activation probe, on texts from a different source",
        baseline="bag-of-words and embeddings-only probes on the same texts, and shuffled labels",
        status="runnable",
        area="monitor",
        pathways=("probe_monitor",),
        example="Would a linear probe on the residual stream flag prompt-injection attempts better "
                "than a bag-of-words baseline?",
    ),
    "ship_a_probe": UseCase(
        "Ship a probe",
        "Is this probe ready to deploy: does it hold up at a low false-positive rate, on shifted "
        "and adversarial texts, and against an LLM classifier?",
        metric="true-positive rate at 1% and 0.1% false-positive rate on shifted and adversarial "
               "held-out texts, with a calibrated threshold",
        baseline="a small LLM classifier, and bag-of-words, on the same texts",
        status="planned",
        area="monitor",
        gap="needs activations captured as served (Hugging Face hooks, parity-tested against "
            "TransformerLens), token pooling, low false-positive metrics, an LLM-classifier "
            "baseline, adversarial test sets, and a probe card a runtime can load",
    ),
    "detect_sandbagging": UseCase(
        "Detect sandbagging",
        "Can a probe tell when the model is deliberately underperforming on a capability "
        "evaluation?",
        metric="accuracy at telling sandbagging model organisms from honest ones, and false alarms",
        baseline="behavioral evals: elicitation with fine-tuning or few-shot prompting",
        status="planned",
        area="monitor",
        gap="needs model organisms trained to hide a capability, labelled for training and "
            "testing a probe",
    ),
    # ── Check: does the probe read something the model actually uses? ────────
    "check_what_a_probe_reads": UseCase(
        "Check what a probe reads",
        "Is the direction a probe finds one the model uses for the behavior, or only something "
        "that happens to be decodable?",
        metric="share of the held-out gap closed by removing the probe's direction, at little "
               "cost to loss on control text",
        baseline="random directions removed the same way",
        status="runnable",
        area="check",
        pathways=("concept_direction",),
        example="Is grammatical gender in occupation words a direction the model uses, and does "
                "removing it stop gendered pronoun predictions?",
    ),
}


def names() -> list[str]:
    return list(USE_CASES)


def for_pathway(pathway: str | None) -> str | None:
    """The use case a pathway serves: the one that lists it first, else any that lists it."""
    if not pathway:
        return None
    for name, case in USE_CASES.items():
        if case.pathways[:1] == (pathway,):
            return name
    return next((n for n, c in USE_CASES.items() if pathway in c.pathways), None)


def main_pathway(name: str) -> str | None:
    """The pathway a job for this use case runs, or None when the use case is planned."""
    case = USE_CASES[name]
    return case.pathways[0] if case.pathways else None


def problems() -> list[str]:
    """What's inconsistent in the catalog; empty when it's sound."""
    found = []
    for name, case in USE_CASES.items():
        found += [f"{name}: unknown pathway {p}" for p in case.pathways if p not in PATHWAYS]
        if case.status == "planned" and case.pathways:
            found.append(f"{name}: planned but lists pathways")
        if case.status != "planned" and not case.pathways:
            found.append(f"{name}: {case.status} but lists no pathway")
        if (case.status == "runnable") == bool(case.gap):
            found.append(f"{name}: a gap goes with partial or planned, and only with those")
        if case.area not in AREAS:
            found.append(f"{name}: unknown area {case.area}")
    return found


def as_json() -> dict:
    """The catalog as JSON."""
    return {
        "statuses": list(STATUSES),
        "areas": [{"name": a, "label": label} for a, label in AREAS.items()],
        "use_cases": [
            {"name": name, **{k: list(v) if isinstance(v, tuple) else v
                              for k, v in case._asdict().items()}}
            for name, case in USE_CASES.items()
        ],
    }


def write_json(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(as_json(), indent=2) + "\n")
    return out
