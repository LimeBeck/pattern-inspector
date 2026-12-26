"""A geometric fitting block. This module never reads the inspection results."""
import math

from .models import Layout, Node, Pattern, Piece, Spec


def _upper_length(depth: float, intake: float) -> float:
    # Upper side has y(t) = depth*t and x(t) = x0 + intake*(3t² - 2t³).
    # Integrate its speed independently of the inspector's Bezier subdivision.
    def speed(t):
        return math.hypot(depth, 6 * intake * t * (1 - t))

    n = 256
    return math.fsum(speed(i / n) * (1 if i in (0, n) else 4 if i % 2 else 2)
                     for i in range(n + 1)) / (3 * n)


def _half(name, waist, hip, depths, side, level, hem_y):
    dart_total = hip - waist - side
    if dart_total < -1e-8 or bool(depths) != (dart_total > 1e-8):
        raise ValueError(f"{name}: dart count or side intake conflicts with available waist shaping")
    if any(d >= level for d in depths):
        raise ValueError(f"{name}: dart depths must be above the hip")
    nodes = [Node(name="center_waist", p=[0, 0])]
    for i, depth in enumerate(depths):
        width = dart_total / len(depths)
        start = waist * (i + 1) / (len(depths) + 1) + width * i
        nodes.extend([
            Node(name=f"dart{i}_1", p=[start, 0]),
            Node(name=f"dart{i}", p=[start + width / 2, depth], dart=True),
            Node(name=f"dart{i}_2", p=[start + width, 0]),
        ])
    nodes.extend([
        Node(name="side_waist", p=[hip - side, 0],
             c=[[hip - side, level / 3], [hip, 2 * level / 3]]),
        Node(name="hip", p=[hip, level]),
        Node(name="side_hem", p=[hip, hem_y]),
        Node(name="center_hem", p=[0, hem_y]),
    ])
    return Piece(name=name, outline=nodes)


def draft_pattern(spec: Spec, layout: Layout) -> Pattern:
    """Draft a symmetric straight-skirt block in cm. Provide explicit side intake and dart depths."""
    level = spec.hip_depth
    side = layout.side_intake
    hem_y = level + (spec.side_length - _upper_length(level, side))
    if hem_y <= level:
        raise ValueError("The upper side consumes the entire side length")
    total = spec.target
    waist = spec.front.waist / 2 if spec.front else total.waist / 4
    hip = spec.front.hip / 2 if spec.front else total.hip / 4
    return Pattern(unit="cm", pieces=[
        _half("Skirt front", waist, hip, layout.front_darts, side, level, hem_y),
        _half("Skirt back", total.waist / 2 - waist, total.hip / 2 - hip,
              layout.back_darts, side, level, hem_y),
    ])
