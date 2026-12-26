"""Triangulate the seam lines in mm. Keep a flat rest triangle for each sewn face."""
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import shapely
from scipy.spatial import Delaunay

from ..inspect import _length, measure_pattern
from ..mesh import RestMesh, TransferReport, check_mesh_transfer
from ..models import Pattern, Piece


@dataclass
class Panel:
    points: np.ndarray
    faces: np.ndarray
    waist: np.ndarray
    side: np.ndarray
    center: np.ndarray
    hem: np.ndarray
    darts: list[tuple[np.ndarray, np.ndarray]]
    transfer: TransferReport
    deviation_mm: float
    # Material coordinate along a horizontal row, after closing the wedges.
    fraction: np.ndarray


@dataclass
class Shell:
    # All physical lengths from here on are in metres.
    rest: np.ndarray       # (faces, 3, 2) in the original cutting plane
    faces: np.ndarray      # (faces, 3) in the welded mesh
    drop: np.ndarray       # initial vertical distance from the side waist
    fraction: np.ndarray   # signed fraction of a turn at the waist and hips
    waist: np.ndarray
    hem: np.ndarray
    seams: list[np.ndarray]
    panels: tuple[Panel, Panel]


def _resample(path, count):
    distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    samples = np.linspace(0., distances[-1], count + 1)
    return np.column_stack([np.interp(samples, distances, c) for c in path.T])


def _triangulate(boundary, step):
    region = shapely.Polygon(boundary)
    if not region.is_valid or region.area < 1:
        raise ValueError("Invalid panel after curve sampling")
    xmin, ymin, xmax, ymax = region.bounds
    yy, xx = np.mgrid[ymin:ymax:step * .8660254, xmin:xmax:step]
    xx[1::2] += step / 2
    candidates = np.c_[xx.ravel(), yy.ravel()]
    inside = shapely.contains_xy(region.buffer(-step * .52), *candidates.T)
    points = np.vstack((boundary, candidates[inside]))
    if len(points) > 3800:
        raise ValueError("Panel exceeds the simulation mesh budget")
    faces = Delaunay(points).simplices
    tri = points[faces]
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area2 = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    faces = faces[(area2 > 1e-6) & shapely.contains_xy(region, *tri.mean(axis=1).T)]
    report = check_mesh_transfer(
        boundary.tolist(), RestMesh(points_mm=points.tolist(), faces=faces.tolist())
    )
    if not report.passed or len(np.unique(faces)) != len(points):
        raise ValueError("Flat mesh does not cover the original panel, including dart cuts")
    return points, faces, report


def _panel(piece: Piece, step, upper, lower):
    nodes = piece.outline
    paths, segments, darts, waist = [], [], [], []
    deviation = 0.
    count = 0
    for i, (a, b) in enumerate(pairwise(nodes + nodes[:1])):
        trace = [a.p]
        length = _length(a, b, trace) * 10
        dense = np.asarray(trace) * 10.
        size = max(1, round(length / step))
        if i == len(nodes) - 4:
            size = upper
        elif i == len(nodes) - 3:
            size = lower
        elif a.dart:
            size = len(segments[-1]) - 1
        elif a.c:
            size = max(size, 12)
        sampled = _resample(dense, size)
        if a.c:
            errors = shapely.distance(shapely.points(dense), shapely.LineString(sampled))
            deviation = max(deviation, float(errors.max()))
        segments.append(np.arange(count, count + size + 1))
        count += size
        paths.append(sampled[:-1])
        if a.dart:
            darts.append((segments[-2], segments[-1][::-1]))
        elif not b.dart and i < len(nodes) - 4:
            waist.extend(segments[-1])
    if deviation > .4:
        raise ValueError("Curve approximation deviates from the original by over 0.4 mm")
    segments[-1][-1] = 0
    center = segments[-1][::-1]
    side = np.r_[segments[-4][:-1], segments[-3]]
    points, faces, report = _triangulate(np.vstack(paths), step)
    # This placement is only the initial state. The solver uses the original
    # triangles, including their full leg lengths and rest areas.
    x, y = points.T
    mid = points[0, 0]
    span = np.interp(y, points[side, 1], points[side, 0]) - mid
    u = x - mid
    for left, right in darts:
        apex = points[left[-1]]
        l, r = points[left[0]], points[right[0]]
        width = np.interp(y, [min(l[1], r[1]), apex[1]], [r[0] - l[0], 0])
        u = u - width * (x > apex[0])
        span -= width
    if np.min(span) < 1:
        raise ValueError("Degenerate panel width after dart closure")
    return Panel(points, faces, np.unique(waist), side, center, segments[-2], darts,
                 report, deviation, np.clip(u / span, 0., 1.))


def sew(pattern: Pattern, step_mm: float) -> Shell:
    measured = measure_pattern(pattern)
    pieces = sorted(pattern.pieces, key=lambda item: item.name, reverse=True)
    upper = max(18, round(measured.front.upper_side * 10 / step_mm))
    lower = max(1, round(measured.front.lower_side * 10 / step_mm))
    panels = tuple(_panel(p, step_mm, upper, lower) for p in pieces)
    # Four panels: front right, front left, back right, back left.
    total = sum(len(p.points) * 2 for p in panels)
    if total > 10000:
        raise ValueError("Garment exceeds the simulation mesh budget")
    parent = np.arange(total)

    def root(i):
        while i != parent[i]:
            i = parent[i]
        return i

    def join(a, b):
        for i, j in zip(a, b, strict=True):
            parent[root(i)] = root(j)

    rest, faces, drops, fractions, seams, waist, hem = [], [], [], [], [], [], []
    offset = 0
    size_front = len(panels[0].points)
    front_ratio = np.array([measured.front.waist / measured.waist,
                            measured.front.hip / measured.hip])
    for back, panel in enumerate(panels):
        base = offset
        size = len(panel.points)
        for sign in (1, -1):
            for left, right in panel.darts:
                join(left + offset, right + offset)
                seams.append(left + offset)
            # Winding is outward with positive Z at the front and Y up.
            f = panel.faces if (sign == -1) != bool(back) else panel.faces[:, ::-1]
            rest.append(panel.points[f] * .001)
            faces.append(f + offset)
            waist.extend(panel.waist + offset)
            hem.extend(panel.hem + offset)
            drop = (panel.points[:, 1] - panel.points[panel.side[0], 1]) * .001
            drops.extend(drop)
            ratio = .5 - front_ratio if back else front_ratio
            u = panel.fraction[:, None] * ratio
            # At the back center +0.5 and -0.5 describe the same position.
            if back:
                u = .5 - u
            fractions.extend(u * sign)
            if back:
                side = panel.side + offset
                join(side, panels[0].side + (size_front if sign < 0 else 0))
                seams.append(side)
            offset += size
        join(panel.center + base, panel.center + base + size)
    _, ids = np.unique([root(i) for i in range(total)], return_inverse=True)
    faces = ids[np.vstack(faces)]
    edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    unique, counts = np.unique(edges, return_counts=True, axis=0)
    waist, hem = np.unique(ids[waist]), np.unique(ids[hem])
    rim = unique[counts == 1]
    if (np.any(counts > 2) or np.any(unique[:, 0] == unique[:, 1])
            or not np.all(np.isin(rim, waist).all(axis=1) | np.isin(rim, hem).all(axis=1))
            or len(rim) != len(waist) + len(hem)
            or len(np.unique(ids)) - len(unique) + len(faces) != 0):
        raise ValueError("Sewn shell has a gap, non-manifold edge or collapsed face")
    # Shared vertices are identical by construction, not joined with slack springs.
    first = np.unique(ids, return_index=True)[1]
    return Shell(np.vstack(rest), faces, np.asarray(drops)[first],
                 np.asarray(fractions)[first], waist, hem, [ids[s] for s in seams], panels)
