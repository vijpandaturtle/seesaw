"""What each pathway takes as input, for running one inside a job.

The job store, the worker and the dashboard all need to know a pathway's
inputs without importing torch, so they live here rather than being read off
each module's `run()` signature. `run_from_params` is the one place that does
import the experiment stack, and only when a job actually runs.

Every pathway is given aligned lists: one positive/negative token per prompt,
and one contrast prompt per prompt where it takes them. `validate` checks
that; `check_inputs` also checks every answer token is one token for the
model.

A research job either names a pathway or asks Scout to choose one (AUTO).
A named pathway is binding: Scout only chooses its inputs. `scout_brief`
tells Scout what they are, and `extract_inputs` reads them back out of the
saved plan and checks them. Under AUTO, `choice_brief` lists every pathway
and Scout picks one (or none, if nothing fits) along with its inputs and a
reason; `extract_choice` reads that back. Either way the choice and inputs
stop at the human gate, and a rerun keeps them fixed. A rerun checks the
saved inputs again against its own model before queueing.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from shared.lens_tools import DEFAULT_MODEL, MODELS


class Pathway(NamedTuple):
    summary: str
    required: tuple[str, ...]
    optional: tuple[str, ...] = ()
    # Optional inputs that must line up one-to-one with `prompts` when given.
    aligned_optional: tuple[str, ...] = ()
    # Bump when a change to the pathway's steps or thresholds would change its
    # verdict on the same inputs: results are only comparable within a version.
    version: str = "1"


PATHWAYS: dict[str, Pathway] = {
    "probe_monitor": Pathway(
        "would a probe on the activations make a good detector for X? train on some texts, test on "
        "held-out ones, compare with text-only baselines",
        required=("prompts", "contrast_prompts", "test_prompts", "test_contrast_prompts"),
    ),
    "concept_direction": Pathway(
        "is a concept a direction the model uses, and can it be steered safely? fit the direction "
        "on half the pairs, remove and steer on the other half, check it can be baked into the weights",
        required=("prompts", "counterfactual_prompts", "positive_tokens", "negative_tokens"),
        optional=("control_prompts", "control_texts"),
    ),
}

# Inputs that have to line up with `prompts`, entry for entry.
_ALIGNED = ("positive_tokens", "negative_tokens", "counterfactual_prompts")

# Inputs that are two groups the pathway compares (a direction or a
# probe is fitted to tell them apart). A sentence in both groups carries both
# labels: mirrored pairs (the second half of prompts repeating the first half of
# counterfactual_prompts, answers flipped) make the groups identical, so a probe
# can only anti-predict and the job ends inconclusive however the model works.
_GROUPS = (("prompts", "counterfactual_prompts"), ("prompts", "contrast_prompts"),
           ("test_prompts", "test_contrast_prompts"))

# Inputs that are answer tokens, scored as one vocab id each.
_TOKENS = ("positive_tokens", "negative_tokens")

# What each input means, for Scout choosing them. Pathways share names, so one
# table covers both.
INPUTS: dict[str, str] = {
    "prompts": "prompts the behaviour shows up on; each ends right before the answer token",
    "positive_tokens": "the correct (or attribute-consistent) next token, one per prompt",
    "negative_tokens": "the distractor (or attribute-opposite) next token, one per prompt",
    "counterfactual_prompts": "the same prompt with the attribute swapped (e.g. 'nurse' -> "
                              "'engineer'), one per prompt. Keep the direction fixed: every "
                              "prompt has one value of the attribute, every counterfactual the "
                              "other; never mirror a pair, so no sentence is in both lists",
    "control_prompts": "attribute-free prompts ('The person said that') showing the model's "
                       "baseline preference; any number",
    "control_texts": "ordinary text for checking an edit doesn't damage the model; any number",
    "contrast_prompts": "training texts without the property the probe should detect; any number",
    "test_prompts": "held-out texts with the property, ideally from a different source or topic "
                    "than `prompts`; any number",
    "test_contrast_prompts": "held-out texts without it, from the same source as `test_prompts`; any number",
}

def _short(model: str) -> str:
    """'google/gemma-2-2b' → 'gemma-2-2b': the name TransformerLens records."""
    return model.split("/", 1)[-1]


def as_models(models: str | list[str] | None) -> list[str]:
    """A job's models as a list: one name, a list, or none (the default model)."""
    if not models:
        return [DEFAULT_MODEL]
    return [models] if isinstance(models, str) else list(models)


def models_brief(models: str | list[str]) -> str:
    """Tell Scout the models the user chose: every experiment runs on one of them."""
    models = as_models(models)
    notes = [f"- `{m}`: {MODELS[m]}" if m in MODELS else f"- `{m}`" for m in models]
    return "\n".join([
        "## Models",
        "",
        "The user chose the models this job runs on. Give every experiment's **Model** as one of",
        "them, written exactly so; no other model will run. Cover each of them where the question",
        "allows, and keep in mind what each supports:",
        *notes,
    ])


def _on(models: list[str]) -> str:
    return models[0] if len(models) == 1 else ", ".join(models[:-1]) + " and " + models[-1]


def names() -> list[str]:
    return list(PATHWAYS)


def validate(name: str, params: dict, model: str = DEFAULT_MODEL) -> list[str]:
    """Everything wrong with these inputs, or [] when the job can run."""
    pathway = PATHWAYS.get(name)
    if pathway is None:
        return [f"unknown pathway {name!r}; expected one of {names()}"]
    if not isinstance(params, dict):
        return ["params must be an object"]

    errors: list[str] = []
    allowed = set(pathway.required) | set(pathway.optional)
    for key in sorted(set(params) - allowed):
        errors.append(f"{name} does not take {key!r}")

    for key in pathway.required:
        value = params.get(key)
        if not _is_str_list(value) or not value:
            errors.append(f"{key} must be a non-empty list of strings")
    for key in pathway.optional:
        if key in params and params[key] is not None and not _is_str_list(params[key]):
            errors.append(f"{key} must be a list of strings")
    prompts = params.get("prompts")
    if _is_str_list(prompts) and prompts:
        for key in (*_ALIGNED, *pathway.aligned_optional):
            value = params.get(key)
            if _is_str_list(value) and value and len(value) != len(prompts):
                errors.append(f"{key} has {len(value)} entries but prompts has {len(prompts)}")

    for a, b in _GROUPS:
        if a in params and b in params and _is_str_list(params[a]) and _is_str_list(params[b]):
            shared = [t for t in dict.fromkeys(params[a]) if t in set(params[b])]
            if shared:
                errors.append(
                    f"{len(shared)} text(s) are in both {a} and {b} (e.g. {shared[0]!r}); the two "
                    f"groups must not overlap. Don't mirror pairs: every entry of {a} should have the "
                    f"attribute and every entry of {b} the other one, with the answer tokens to match")
    return errors


def check_inputs(name: str, params: dict, model: str = DEFAULT_MODEL) -> list[str]:
    """Everything stopping these inputs running on this model, tokenizer included."""
    return validate(name, params, model) or token_errors(params, model)


def version(name: str) -> str:
    return PATHWAYS[name].version


# A job's pathway param that asks Scout to choose the pathway.
AUTO = "auto"


def _describe(key: str, kind: str) -> str:
    return f"- `{key}` ({kind}): {INPUTS[key]}."


def _input_rules(models: list[str]) -> list[str]:
    model = (f"{models[0]}'s tokenizer" if len(models) == 1 else
             f"every chosen model's tokenizer ({_on(models)}): the inputs run on each")
    return [
        "Rules for the inputs:",
        "- Every value is a list of strings. \"One per prompt\" means exactly as many entries as",
        "  `prompts`, in the same order.",
        "- Answer tokens need a leading space (\" Mary\", not \"Mary\") and must each be a",
        f"  single token in {model}; prefer short, common words.",
        "- Each prompt should end right before the answer, so the answer is the next token.",
        "- Use at least 8 prompts where the task allows it; vary names and wording.",
        "- Paired groups (prompts / counterfactual_prompts, prompts / contrast_prompts) are two",
        "  separate groups: no text may appear in both, so don't add each pair again the other way round.",
    ]


def choice_brief(models: str | list[str] = DEFAULT_MODEL) -> str:
    """Tell Scout it may choose one of the pathways for this job, or none.

    Scout writes its choice as one fenced json block: {"pathway": name or
    null, "why": ..., "params": {...}}, which `extract_choice` reads back.
    """
    models = as_models(models)
    lines = [
        "## Choose a pathway (or none)",
        "",
        "A pathway is a hand-coded investigation with a fixed verdict, checked against known",
        f"results. If one of these answers the question on {_on(models)}, choose it: it runs first,",
        "exactly on the inputs you give, and is the job's primary evidence. You choose its inputs",
        "and say why it fits. If none answers the question, choose none and plan the experiments",
        "yourself; don't bend the question to fit a pathway."
        + (" It runs once on each model." if len(models) > 1 else ""),
        "",
    ]
    for name, pathway in PATHWAYS.items():
        needs = ", ".join(f"`{k}`" for k in pathway.required)
        end = "" if pathway.summary.endswith("?") else "."
        lines.append(f"- `{name}`: {pathway.summary}{end} Needs {needs}"
                     + (f"; optional {', '.join(f'`{k}`' for k in pathway.optional)}" if pathway.optional else "")
                     + ".")
    used = dict.fromkeys(k for pw in PATHWAYS.values()
                         for k in (*pw.required, *pw.optional))
    lines += ["", "What the inputs mean:", *(_describe(k, "input") for k in used), "",
              *_input_rules(models), "",
              "Put your choice in the plan you save, as exactly one fenced ```json block:",
              "",
              "```json",
              json.dumps({"pathway": "<name>", "why": "<one sentence: why it answers the question>",
                          "params": {"prompts": ["..."], "...": ["..."]}}),
              "```",
              "",
              'or, if no pathway fits: {"pathway": null, "why": "<why none fits>"}.',
              "",
              "The block is checked before the job continues; if it is invalid you will be told why",
              "and asked to save a corrected plan."]
    return "\n".join(lines)


def scout_brief(name: str, models: str | list[str] = DEFAULT_MODEL) -> str:
    """Tell Scout which pathway will run and what it has to choose.

    The pathway is fixed: Scout's job is only to pick its inputs, written as
    one fenced json block in the plan, which `extract_inputs` reads back.
    """
    pathway = PATHWAYS[name]
    describe = _describe
    models = as_models(models)
    each = "" if len(models) == 1 else " It runs once on each of them, on the same inputs."

    lines = [
        f"## Required pathway: `{name}` (version {pathway.version})",
        "",
        f"This job must run the hand-coded `{name}` pathway on {_on(models)}: {pathway.summary}.{each}",
        "Lens runs it first, exactly as you specify it, so the result is comparable across",
        "models. You do not design its steps; you choose its inputs. You may still propose",
        "extra experiments in the plan; they will be run after the pathway and labelled extras.",
        "",
        "Inputs:",
        *(describe(k, "required") for k in pathway.required),
        *(describe(k, "optional") for k in pathway.optional),
        "",
        *_input_rules(models),
    ]
    lines += [
        "",
        "Put the inputs in the plan you save, as exactly one fenced ```json block of the form:",
        "",
        "```json",
        json.dumps({"pathway": name, "params": {k: ["..."] for k in pathway.required}}),
        "```",
        "",
        "The block is checked before the job continues; if it is invalid you will be told why",
        "and asked to save a corrected plan.",
    ]
    return "\n".join(lines)


_JSON_BLOCK = re.compile(r"```json\s*\n(.*?)\n\s*```", re.DOTALL)


def _pathway_blocks(plan_text: str) -> tuple[list[dict], list[str]]:
    """Every ```json block in the plan that names a pathway (key present, even if null)."""
    blocks = []
    for raw in _JSON_BLOCK.findall(plan_text):
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            return [], [f"the ```json block is not valid JSON: {exc}"]
        if isinstance(value, dict) and "pathway" in value:
            blocks.append(value)
    return blocks, []


def check_models(name: str, params: dict, models: str | list[str]) -> list[str]:
    """check_inputs on every model the pathway runs on, each problem naming its model."""
    models = as_models(models)
    errors = []
    for model in models:
        problems = check_inputs(name, params, model)
        errors += [p if len(models) == 1 else f"{model}: {p}" for p in problems]
    return list(dict.fromkeys(errors))


_MODEL_LINE = re.compile(r"^\s*[-*]\s*\*\*Model\*\*\s*:\s*(.+?)\s*$", re.MULTILINE)


def _canonical(name: str) -> str:
    """'Qwen2.5-1.5B' or '`Qwen/Qwen2.5-1.5B`' → 'Qwen/Qwen2.5-1.5B' when it's a model Lens runs."""
    name = name.strip("`* ").split(" (")[0].strip()
    return next((m for m in MODELS if name in (m, _short(m))), name)


def plan_model_errors(plan_text: str, models: str | list[str]) -> list[str]:
    """Experiments in the plan ("- **Model**: ..." lines) on a model the user didn't choose."""
    allowed = {_canonical(m) for m in as_models(models)}
    stray = list(dict.fromkeys(m for m in (_canonical(x) for x in _MODEL_LINE.findall(plan_text))
                               if m not in allowed))
    if not stray:
        return []
    return [f"the plan runs experiments on {stray}, but this job's models are {sorted(allowed)}: "
            "use only those"]


def extract_choice(plan_text: str, models: str | list[str] = DEFAULT_MODEL) -> tuple[str | None, dict | None, str, list[str]]:
    """Read the pathway Scout chose (or declined) under AUTO, with its inputs, and check them.

    Returns:
        (name, params, why, []) for a usable choice; (None, None, why, []) when
        Scout chose none; (None, None, "", errors) when the block can't be used.
    """
    blocks, errors = _pathway_blocks(plan_text)
    if errors:
        return None, None, "", errors
    if not blocks:
        return None, None, "", ['no ```json block with {"pathway": ..., "why": ...} found in the plan']
    if len(blocks) > 1:
        return None, None, "", [f"found {len(blocks)} pathway ```json blocks; write exactly one"]
    block = blocks[0]
    name, why = block.get("pathway"), str(block.get("why") or "").strip()
    if not why:
        return None, None, "", ['the block needs a "why": one sentence on why this pathway (or none) fits']
    if name is None:
        return None, None, why, []
    if name not in PATHWAYS:
        return None, None, "", [f"unknown pathway {name!r}; choose one of {names()}, or null"]
    params = block.get("params") or {}
    errors = check_models(name, params, models)
    return (None, None, "", errors) if errors else (name, params, why, [])


def extract_inputs(name: str, plan_text: str, models: str | list[str] = DEFAULT_MODEL) -> tuple[dict | None, list[str]]:
    """Read the pathway inputs Scout wrote into its plan, and check them.

    Returns:
        (params, []) when they can run, else (None, everything wrong with them).
    """
    blocks = []
    for raw in _JSON_BLOCK.findall(plan_text):
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            return None, [f"the ```json block is not valid JSON: {exc}"]
        if isinstance(value, dict) and "params" in value:
            blocks.append(value)
    if not blocks:
        return None, ['no ```json block with {"pathway": ..., "params": {...}} found in the plan']
    if len(blocks) > 1:
        return None, [f"found {len(blocks)} pathway ```json blocks; write exactly one"]

    block = blocks[0]
    if block.get("pathway") != name:
        return None, [f"the block names pathway {block.get('pathway')!r}, but this job runs {name!r}"]
    params = block["params"]
    errors = check_models(name, params, models)
    return (None, errors) if errors else (params, [])


def without_inputs(plan_text: str) -> str:
    """The plan with its pathway ```json block replaced by a one-line note.

    For Lens, once the pathway has run: left in, its prompts read like one
    more experiment to run. Other json blocks are left alone.
    """
    def replace(match: re.Match) -> str:
        try:
            value = json.loads(match.group(1))
        except json.JSONDecodeError:
            return match.group(0)
        if isinstance(value, dict) and "params" in value:
            return "_(Pathway inputs removed: the pathway has already been run on them.)_"
        if isinstance(value, dict) and "pathway" in value:
            return "_(Pathway choice removed: Scout chose not to run a pathway.)_"
        return match.group(0)

    return _JSON_BLOCK.sub(replace, plan_text)


def token_errors(params: dict, model: str) -> list[str]:
    """Answer tokens that aren't one token for this model's tokenizer.

    Loads only the tokenizer, not the weights. Returns [] (skipping the
    check) when the tokenizer can't be loaded, e.g. offline: the pathway
    itself still refuses multi-token answers when it runs.
    """
    tokenizer = _tokenizer(model)
    if tokenizer is None:
        return []
    errors = []
    for key in _TOKENS:
        for token in params.get(key) or []:
            ids = tokenizer.encode(token, add_special_tokens=False)
            if len(ids) != 1:
                pieces = tokenizer.convert_ids_to_tokens(ids)
                errors.append(f"{key} entry {token!r} is {len(ids)} tokens for {model} ({pieces}); "
                              "pick a single-token word, with a leading space")
    return errors


@lru_cache(maxsize=8)
def _tokenizer(model: str):
    try:
        from transformer_lens.loading_from_pretrained import get_official_model_name
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(get_official_model_name(model))
    except Exception as exc:                         # noqa: BLE001 — the check is best-effort
        print(f"   (skipping single-token check: no tokenizer for {model}: {exc})")
        return None


def run_from_params(name: str, model_name: str, params: dict, output_dir: Path):
    """Run the pathway by model name. Imports torch.

    Every step goes through Lens's tool registry by model name (see
    seesaw.pathways.tools): with SEESAW_LENS_BACKEND=modal each step runs on
    the GPU app, as Lens's experiments do; otherwise in this process on
    Lens's cached copy of the model.
    """
    problems = validate(name, params, model_name)
    if problems:
        raise ValueError("; ".join(problems))

    import importlib

    module = importlib.import_module(f"seesaw.pathways.{name}")
    kwargs = {k: v for k, v in params.items() if v}
    return module.run(model_name, output_dir=output_dir, **kwargs)


def _is_str_list(value) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)
