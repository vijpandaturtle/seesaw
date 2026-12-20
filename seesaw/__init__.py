"""Seesaw — will this activation probe hold up as a runtime monitor? Agents that build and stress-test probes.

Public API (everything else in this repo is internal):

    import seesaw

    # Full pipeline (Scout → Lens → Quill, writes artifacts to */outputs/)
    seesaw.run_pipeline("Would a probe on Qwen2.5-1.5B flag prompt-injection attempts?", skip_hitl=True)

    # Individual agents
    plan_path            = seesaw.run_scout("…question…")
    bundle, bundle_path  = seesaw.run_lens(plan_text)
    report, report_path  = seesaw.run_quill(bundle_path)

    # Eval suite
    from seesaw import evals
    evals.check_offline()
    evals.run_task(evals.load_tasks()["quill_weak_bundle_1"])

    # The interp toolkit directly — no agent framing, just the science
    # (this is what Lens's tools wrap)
    from seesaw import interp
    from seesaw.interp.probing import linear_probe, transfer

    # Hand-coded pathways — expert chains of interp tools, the baseline Lens is judged against
    from seesaw.pathways import probe_monitor

Attributes are resolved lazily (PEP 562): `import seesaw` is fast and pulls in
neither torch nor langgraph until the corresponding function is first touched.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = [
    "run_pipeline", "run_scout", "run_lens", "run_quill",
    "evals", "interp", "pathways", "__version__",
]

_LAZY = {
    "run_pipeline": ("orchestrator.src.pipeline", "run_pipeline"),
    "run_scout": ("orchestrator.src.clients.scout_client", "run_scout"),
    "run_lens": ("orchestrator.src.clients.lens_client", "run_lens"),
    "run_quill": ("orchestrator.src.clients.quill_client", "run_quill"),
}


def __getattr__(name: str):
    if name in _LAZY:
        import importlib

        module, attr = _LAZY[name]
        return getattr(importlib.import_module(module), attr)
    if name in ("evals", "interp", "pathways"):
        import importlib

        return importlib.import_module(f"seesaw.{name}")
    raise AttributeError(f"module 'seesaw' has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
