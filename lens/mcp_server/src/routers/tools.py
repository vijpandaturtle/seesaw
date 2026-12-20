"""MCP tool registration for Lens.

Every Lens tool (answer scores, counterfactuals, linear probes, probe
transfer, steering, directional ablation) goes through `run_tool`, which
takes the tool's name and its arguments and validates them exactly as the
workflow does. A client can call experiments one at a time rather than going
through the full research-plan workflow. The orchestrator uses the workflow
graph directly for the automated pipeline; this tool is for ad-hoc / external
use (e.g. calling Lens from Claude Desktop or another agent).
"""

import json
from dataclasses import asdict

from fastmcp import FastMCP

from ..app.model_session import get_model
from ..app.sandbox import run_in_sandbox
from ..tools import normalize_tool_kwargs, registry


def _to_json(result) -> str:
    d = asdict(result)
    d["plot_paths"] = [str(p) for p in d["plot_paths"]]
    return json.dumps(d, default=str)


def register_mcp_tools(mcp: FastMCP) -> None:
    @mcp.tool()
    def run_tool(model_name: str, tool: str, prompts: list[str], tool_kwargs: dict | None = None) -> str:
        """Run any Lens tool by name. The tool_selection_guide prompt lists them.

        Args:
            model_name: TransformerLens model name (e.g. 'Qwen/Qwen2.5-1.5B').
            tool: Tool name, e.g. 'probe_transfer'.
            prompts: Input prompts (for the probe tools, texts with the property).
            tool_kwargs: The tool's other arguments, e.g. {"counterfactual_prompts": [...],
                "test_prompts": [...], "test_counterfactual_prompts": [...]}.

        Returns:
            JSON ExperimentResult, or a JSON error naming missing arguments.
        """
        if tool not in registry():
            return json.dumps({"status": "failed", "error": f"unknown tool {tool!r}; "
                               f"available: {sorted(registry())}"})
        kwargs, missing, dropped = normalize_tool_kwargs(tool, tool_kwargs or {}, len(prompts))
        if missing:
            return json.dumps({"status": "failed", "error": f"{tool} needs {missing}",
                               "ignored": dropped})
        result = run_in_sandbox(
            registry()[tool],
            tool_kwargs={"model": get_model(model_name), "prompts": prompts, **kwargs},
            experiment_name=tool, tool=tool, model_name=model_name, prompts=prompts,
        )
        return _to_json(result)
