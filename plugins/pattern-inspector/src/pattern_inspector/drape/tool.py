"""Return the geometry checks and a compact visual proof in one MCP response."""
import base64

from mcp.types import CallToolResult, ImageContent, TextContent

from ..models import Pattern, Spec
from .body import Settings


def simulate_pattern(pattern: Pattern, spec: Spec, settings: Settings | None = None) -> CallToolResult:
    """Revalidate and drape this straight skirt on an elliptical form. Returns metrics and PNG views.

    Uses a fixed waist ring, welded seams, uncalibrated fabric and gravity. Check status,
    settled and alerts before interpreting strain. This is a diagnostic, not a fit certificate.
    """
    from .simulation import simulate
    from .views import preview

    report, scene = simulate(pattern, spec, settings)
    content = [TextContent(type="text", text=report.model_dump_json())]
    if scene is not None:
        image = base64.b64encode(preview(report, scene)).decode("ascii")
        content.append(ImageContent(type="image", mime_type="image/png", data=image))
    return CallToolResult(content=content, structured_content=report.model_dump(mode="json"))
