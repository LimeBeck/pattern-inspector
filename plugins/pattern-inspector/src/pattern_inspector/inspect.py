"""Measure the coordinates supplied by the caller, independently of drafting."""
import math
from itertools import pairwise

from shapely import Polygon

from .models import Check, Model, Node, Pattern, Piece, Report, Spec


class Half(Model):
    waist: float
    hip: float
    hip_depth: float
    upper_side: float
    lower_side: float
    dart_differences: list[float]

    @property
    def side(self) -> float:
        return self.upper_side + self.lower_side


class Measurements(Model):
    unit: str = "cm"
    front: Half
    back: Half
    waist: float
    hip: float


def _mid(a, b):
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def _curve(a, b, c, d, points, eps=1e-4, depth=0):
    """Bound arc length between chord and control polygon. eps is in cm."""
    low = math.dist(a, d)
    high = math.dist(a, b) + math.dist(b, c) + math.dist(c, d)
    # Also subdivide long, nearly straight segments for the intersection test.
    if high - low <= 2 * eps and high <= 0.25:
        points.append(d)
        return (high + low) / 2
    if depth >= 18 or len(points) > 50_000:
        raise ValueError("Cannot resolve curve within inspection budget")
    u, v, w = _mid(a, b), _mid(b, c), _mid(c, d)
    r, s = _mid(u, v), _mid(v, w)
    mid = _mid(r, s)
    return (_curve(a, u, r, mid, points, eps / 2, depth + 1)
            + _curve(mid, s, w, d, points, eps / 2, depth + 1))


def _length(a: Node, b: Node, points: list) -> float:
    if a.p == b.p:
        raise ValueError(f"Zero-length segment at {a.name}")
    if a.c:
        return _curve(a.p, *a.c, b.p, points)
    points.append(b.p)
    return math.dist(a.p, b.p)


def _measure_half(piece: Piece) -> Half:
    nodes = piece.outline
    names = [v.name for v in nodes]
    if len(names) != len(set(names)):
        raise ValueError("Point names must be unique per piece")
    if names[0] != "center_waist" or names[-4:] != ["side_waist", "hip", "side_hem", "center_hem"]:
        raise ValueError("Missing or out-of-order waist, hip or hem landmark")
    top, hip, hem, center = nodes[-4:]
    if any(v.dart for v in (nodes[0], top, hip, hem, center)):
        raise ValueError("A landmark cannot be a dart apex")
    if any(v.c for v in (hip, hem, center)):
        raise ValueError("Only the waist and upper side can contain curves")
    if center.p[0] != nodes[0].p[0] or hem.p[1] != center.p[1]:
        raise ValueError("Require vertical center and horizontal hem")
    if hem.p[0] != hip.p[0] or hem.p[1] <= hip.p[1]:
        raise ValueError("Require a straight vertical side below the hip")
    if hip.p[0] <= center.p[0] or top.p[0] > hip.p[0]:
        raise ValueError("Invalid hip or side waist position")
    if any(p[1] >= hip.p[1] for v in nodes[:-4] for p in [v.p, *(v.c or [])]):
        raise ValueError("Waist or dart reaches the hip level")
    ys = [top.p[1], *(p[1] for p in top.c or []), hip.p[1]]
    if ys != sorted(ys) or ys[0] >= ys[-1]:
        raise ValueError("Upper side must descend from waist to hip")

    points = [nodes[0].p]
    lengths = [_length(a, b, points) for a, b in pairwise(nodes)]
    poly = Polygon(points)
    if not poly.is_valid or poly.area <= 0:
        raise ValueError("Degenerate or self-intersecting outline")
    waist = 0.0
    differences = []
    for i, (a, b) in enumerate(pairwise(nodes[:-3])):
        if a.dart:
            left = nodes[i - 1]
            if left.dart or b.dart or a.c or left.c:
                raise ValueError("Darts require two straight legs and one apex")
            if not (left.p[0] < a.p[0] < b.p[0] and a.p[1] > max(left.p[1], b.p[1])):
                raise ValueError("Dart apex must be below and between the two waist points")
            differences.append(abs(lengths[i - 1] - lengths[i]))
        elif not b.dart:
            if b.p[0] <= a.p[0]:
                raise ValueError("Waist must progress from center to side")
            waist += lengths[i]
    if waist <= 0:
        raise ValueError("Missing sewn waist")
    return Half(waist=waist, hip=hip.p[0] - center.p[0],
                hip_depth=hip.p[1] - top.p[1], upper_side=lengths[-3],
                lower_side=lengths[-2], dart_differences=differences)


def measure_pattern(pattern: Pattern) -> Measurements:
    """Measure two symmetric half-pieces in cm, excluding dart legs and allowances."""
    parts = {p.name: _measure_half(p) for p in pattern.pieces}
    f, b = parts["Skirt front"], parts["Skirt back"]
    return Measurements(front=f, back=b, waist=2 * (f.waist + b.waist), hip=2 * (f.hip + b.hip))


def validate_pattern(pattern: Pattern, spec: Spec) -> Report:
    """Check the sewing lines against a separate brief. All check values are in mm."""
    m = measure_pattern(pattern)
    checks = []
    tol = spec.tol_mm

    def compare(code: str, actual: float, target: float, limit: float):
        delta = (actual - target) * 10
        checks.append(Check(code=code, measured_mm=round(actual * 10, 5),
                            target_mm=round(target * 10, 5), delta_mm=round(delta, 5),
                            tolerance_mm=limit, passed=abs(delta) <= limit + 1e-8))

    compare("waist", m.waist, spec.target.waist, tol.girth)
    compare("hip", m.hip, spec.target.hip, tol.girth)
    if spec.front:
        compare("front.waist", m.front.waist * 2, spec.front.waist, tol.girth)
        compare("front.hip", m.front.hip * 2, spec.front.hip, tol.girth)
        compare("back.waist", m.back.waist * 2, spec.target.waist - spec.front.waist, tol.girth)
        compare("back.hip", m.back.hip * 2, spec.target.hip - spec.front.hip, tol.girth)
    for label, p in (("front", m.front), ("back", m.back)):
        compare(f"{label}.hip_depth", p.hip_depth, spec.hip_depth, tol.level)
        compare(f"{label}.side_length", p.side, spec.side_length, tol.length)
        for i, diff in enumerate(p.dart_differences, start=1):
            compare(f"{label}.dart_{i}.leg_difference", diff, 0, tol.pair)
    for part in ("upper_side", "lower_side", "side"):
        compare(f"seams.{part}", getattr(m.front, part) - getattr(m.back, part), 0, tol.pair)
    return Report(passed=all(c.passed for c in checks), checks=checks)
