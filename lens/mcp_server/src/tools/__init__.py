import inspect

from .answer_scores import run_answer_scores
from .counterfactual import run_counterfactual
from .linear_probe import run_linear_probe
from .probe_transfer import run_probe_transfer
from .steering_vector import run_steering_vector
from .directional_ablation import run_directional_ablation

from shared.lens_tools import Backend, active_backend

# Keys must match shared/lens_tools.py, the catalog Scout, Quill and the
# graders read (tests/test_lens_tools.py checks they agree).
SEESAW_REGISTRY: dict = {
    "answer_scores":            run_answer_scores,
    "counterfactual":           run_counterfactual,
    "linear_probe":             run_linear_probe,
    "probe_transfer":           run_probe_transfer,
    "steering_vector":          run_steering_vector,
    "directional_ablation":     run_directional_ablation,
}

_REGISTRIES = {"seesaw": SEESAW_REGISTRY}


def registry(backend: Backend | None = None) -> dict:
    """The tools Lens runs for `backend`, or for SEESAW_INTERP_BACKEND."""
    return _REGISTRIES[backend or active_backend()]


# Modal's runner uses this directly. Everything else goes through registry().
TOOL_REGISTRY = SEESAW_REGISTRY

# run_experiment supplies these from the spec; the LLM never provides them
# as tool_kwargs.
_NODE_SUPPLIED = ("model", "prompts")

# What each extra argument means, for the parse_plan prompt. Keys must match
# real parameter names — required_tool_kwargs() is derived from the actual
# signatures, so a rename here can't silently drift from the tools.
ARG_HELP = {
    "positive_tokens":   "tokens to boost, e.g. [' Mary'] for IOI or [' she'] for gender bias",
    "negative_tokens":   "tokens to suppress, e.g. [' John'] for IOI or [' he'] for gender bias",
    "counterfactual_prompts": "each prompt with only the attribute under study swapped, same "
                              "length, e.g. 'The nurse said that' -> 'The engineer said that'",
    "test_prompts":      "held-out texts with the property, ideally from another source or topic",
    "test_counterfactual_prompts": "held-out texts without it, from the same source as test_prompts",
}

# Plausible names an LLM reaches for, mapped to the real parameter. The old
# parse_plan prompt asked for io_tokens/subject_tokens, which no tool accepts.
KWARG_ALIASES = {
    "io_tokens":         "positive_tokens",
    "subject_tokens":    "negative_tokens",
    "correct_tokens":    "positive_tokens",
    "incorrect_tokens":  "negative_tokens",
    "answer_tokens":     "positive_tokens",
    "wrong_tokens":      "negative_tokens",
    "contrast_prompts":  "counterfactual_prompts",
    "corrupted_prompts": "counterfactual_prompts",
    "corrupt_prompts":   "counterfactual_prompts",
    "swapped_prompts":   "counterfactual_prompts",
    "counterfactuals":   "counterfactual_prompts",
}

_TOKEN_ARGS = ("positive_tokens", "negative_tokens")
# Per-prompt arguments a single value broadcasts across.
_BROADCAST_ARGS = _TOKEN_ARGS


def required_tool_kwargs(tool_name: str) -> list[str]:
    """Extra arguments a tool needs beyond model and prompts.

    Read off the live signature, so adding a tool or renaming a parameter
    updates both the parse_plan prompt and dispatch validation.
    """
    fn = registry()[tool_name]
    return [
        p.name
        for p in inspect.signature(fn).parameters.values()
        if p.default is inspect.Parameter.empty and p.name not in _NODE_SUPPLIED
    ]


def tool_kwargs_guide() -> str:
    """Per-tool tool_kwargs contract, formatted for the parse_plan prompt.

    Tools first, each with the arguments it requires; then each argument's
    meaning once, rather than repeated under every tool that takes it.
    """
    lines, used = [], []
    for name in registry():
        req = required_tool_kwargs(name)
        lines.append(f"- {name}: " + (f"tool_kwargs MUST include {req}" if req else "no tool_kwargs needed"))
        used += [a for a in req if a not in used]
    lines.append("\nWhat each argument means:")
    lines += [f"- {a}: {ARG_HELP.get(a, 'required')}" for a in used]
    return "\n".join(lines)


def normalize_tool_kwargs(
    tool_name: str, kwargs: dict, n_prompts: int
) -> tuple[dict, list[str], list[str]]:
    """Coerce LLM-produced tool_kwargs into what the tool actually accepts.

    Renames known aliases, broadcasts a single token pair across all prompts
    (ablation and activation_patching zip tokens against prompts, so a short
    list would silently measure only the first few), and drops arguments the
    tool doesn't take.

    Args:
        tool_name: Key into the active backend's registry().
        kwargs: The spec's tool_kwargs, as parsed from the plan.
        n_prompts: How many prompts the experiment runs on.

    Returns:
        (cleaned kwargs, required arguments still missing, arguments dropped).
        Dropped names are reported so an unsupported request — asking ablation
        to target specific heads, say — is visible rather than silent.
    """
    accepted = set(inspect.signature(registry()[tool_name]).parameters)
    out: dict = {}
    dropped: list[str] = []
    for key, value in (kwargs or {}).items():
        canonical = KWARG_ALIASES.get(key, key)
        if canonical in accepted and canonical not in _NODE_SUPPLIED:
            out[canonical] = value
        else:
            dropped.append(key)

    for arg in _BROADCAST_ARGS:
        value = out.get(arg)
        if isinstance(value, str):
            value = [value]
        if isinstance(value, list) and len(value) == 1 and n_prompts > 1:
            value = value * n_prompts          # one pair, applied to every prompt
        if value is not None:
            out[arg] = value

    missing = [a for a in required_tool_kwargs(tool_name) if a not in out]
    return out, missing, dropped


def token_defaults_from_specs(specs: list[dict]) -> dict:
    """Pull the question-level token pair out of a parsed plan.

    positive_tokens/negative_tokens describe the behaviour under study, not
    one experiment, so the first spec that names them supplies the default
    for follow-ups whose own kwargs omit them.
    """
    for spec in specs:
        kwargs = {
            KWARG_ALIASES.get(k, k): v for k, v in (spec.get("tool_kwargs") or {}).items()
        }
        if all(a in kwargs for a in _TOKEN_ARGS):
            return {a: kwargs[a] for a in _TOKEN_ARGS}
    return {}


def prompt_pairs_from_specs(specs: list[dict]) -> dict[str, list[str]]:
    """Map each planned prompt set to its swapped counterpart, keyed by the prompts joined with newlines.

    A follow-up reruns the previous experiment's prompts, and the planning LLM
    that writes it never sees their corrupted/counterfactual partners — so
    they're remembered here and filled in when the follow-up's tool needs them.
    """
    pairs: dict[str, list[str]] = {}
    for spec in specs:
        kwargs = {KWARG_ALIASES.get(k, k): v for k, v in (spec.get("tool_kwargs") or {}).items()}
        if kwargs.get("counterfactual_prompts"):
            pairs.setdefault("\n".join(spec["prompts"]), kwargs["counterfactual_prompts"])
    return pairs


__all__ = [
    "run_answer_scores",
    "run_counterfactual",
    "run_linear_probe",
    "run_probe_transfer",
    "run_steering_vector",
    "run_directional_ablation",
    "TOOL_REGISTRY",
    "SEESAW_REGISTRY",
    "registry",
    "ARG_HELP",
    "KWARG_ALIASES",
    "required_tool_kwargs",
    "tool_kwargs_guide",
    "normalize_tool_kwargs",
    "token_defaults_from_specs",
    "prompt_pairs_from_specs",
]
