"""Return a vector proof at 1:1. No paths or user-supplied markup are accepted."""
import math

from .inspect import validate_pattern
from .models import Model, Pattern, Piece, Report, Spec


class Export(Model):
    report: Report
    svg: str | None = None


def _bounds(piece: Piece):
    points = [p for n in piece.outline for p in [n.p, *(n.c or [])]]
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)


def _svg(pattern: Pattern) -> str:
    # Use millimetres throughout the viewBox. Reserve room for labels outside
    # the geometry, including when a panel has a negative origin.
    items = []
    offset = 18
    bottom = 0
    for piece in sorted(pattern.pieces, key=lambda x: x.name, reverse=True):
        x0, y0, w, h = _bounds(piece)
        top = 102

        def xy(p):
            return f"{offset + 10 * (p[0] - x0):.6f} {top + 10 * (p[1] - y0):.6f}"

        nodes = piece.outline
        front = piece.name == "Skirt front"
        caption = "01   ПЕРЕД   /   половина со сгибом" if front else "02   СПИНКА   /   половина"
        items.append(f'<text x="{offset}" y="89" font-size="5">{caption}</text>')
        path = ["M " + xy(nodes[0].p)]
        for a, b in zip(nodes, nodes[1:]):
            if a.c:
                path.append(f"C {xy(a.c[0])} {xy(a.c[1])} {xy(b.p)}")
            else:
                path.append("L " + xy(b.p))
        path.append("Z")
        items.append(f'<path d="{" ".join(path)}" fill="none" stroke="#152b33" stroke-width=".38"/>')
        hip = nodes[-3].p
        mid = nodes[0].p[0]
        items.append(f'<path d="M {xy([mid, hip[1]])} L {xy(hip)}" fill="none" '
                     'stroke="#11746c" stroke-width=".26" stroke-dasharray="4 2"/>')
        for i, n in enumerate(nodes):
            if n.dart:
                items.append(f'<path d="M {xy(nodes[i-1].p)} L {xy(nodes[i+1].p)}" '
                             'stroke="#a55734" stroke-width=".24" stroke-dasharray="1 1"/>')
        bottom = max(bottom, top + 10 * h)
        offset += max(w * 10, 130) + 26

    width = max(320, math.ceil(offset))
    height = math.ceil(bottom + 18)
    drawing = "\n".join(items)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}mm" height="{height}mm" viewBox="0 0 {width} {height}">
<title>Pattern Inspector · Контрольный чертёж прямой юбки</title>
<rect width="100%" height="100%" fill="#ffffff"/>
<g font-family="DejaVu Sans, sans-serif" fill="#152b33">
<text x="18" y="24" font-size="5" letter-spacing="1" fill="#11746c">PATTERN INSPECTOR    /    1:1</text>
<text x="18" y="39" font-size="9" font-weight="bold">Прямая юбка</text>
<text x="18" y="51" font-size="4.5">Линии швов без припусков и пояса. Посадка требует примерки.</text>
<text x="18" y="61" font-size="4.5">Пунктиром показаны линия бёдер и растворы вытачек.</text>
<rect id="calibration" x="{width-68}" y="14" width="50" height="50" stroke="#152b33" stroke-width=".25" fill="none"/>
<text x="{width-43}" y="41" font-size="4" text-anchor="middle">50 × 50 мм</text>
<path d="M 18 75 H {width-18}" stroke="#11746c" stroke-width=".3"/>
{drawing}
</g></svg>
'''


def export_pattern(pattern: Pattern, spec: Spec) -> Export:
    """Recheck these exact coordinates. Return a full-scale sewing-line SVG only on success."""
    report = validate_pattern(pattern, spec)
    return Export(report=report, svg=_svg(pattern) if report.passed else None)
