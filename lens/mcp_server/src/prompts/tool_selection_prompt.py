"""tool_selection_guide — how to choose a Lens tool for a given research question."""

from fastmcp import FastMCP

from shared.lens_tools import markdown_table, planning_notes, tool_chains


def register_tool_selection_prompt(mcp: FastMCP) -> None:
    @mcp.prompt()
    def tool_selection_guide() -> str:
        """Guidance for picking which Lens tool to run first.

        Lets a generic MCP client (not just the orchestrated workflow)
        decide which of the individually-callable tools to use.
        """
        return (
            "Available Lens tools:\n\n" + markdown_table() + "\n\n"
            + planning_notes() + "\n\n"
            "Nominate with a cheap tool, then verify with a causal one: " + tool_chains() + "\n\n"
            "A probe is descriptive: decodable is not the same as used. Only directional "
            "ablation or steering shows the model relies on the probe's direction, and only "
            "held-out texts from another source show the probe will hold up as a monitor."
        )
