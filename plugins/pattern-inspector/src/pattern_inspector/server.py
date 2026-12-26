"""Local, stateless MCP tools. No file reads or writes from tool arguments."""
from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from .draft import draft_pattern
from .export import export_pattern
from .inspect import measure_pattern, validate_pattern
from .mesh import check_mesh_transfer

server = MCPServer(
    "pattern-inspector",
    instructions=(
        "Keep the original body and ease brief separate from the draft. "
        "Use validate_pattern on the actual sewing lines after each edit. "
        "Only export_pattern can return an inspected SVG. "
        "The 2D report never establishes 3D fit."
    ),
)

for operation in (draft_pattern, measure_pattern, validate_pattern, check_mesh_transfer, export_pattern):
    server.tool(annotations=ToolAnnotations(
        readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False,
    ))(operation)
