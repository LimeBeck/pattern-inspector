"""Compare a single panel with its flat rest mesh before any draping."""
import math
from typing import Annotated, Literal

from pydantic import Field
from shapely import Polygon, union_all

from .models import Model

Coordinate = Annotated[float, Field(ge=-100_000, le=100_000)]
PointMM = Annotated[list[Coordinate], Field(min_length=2, max_length=2)]
Face = Annotated[list[Annotated[int, Field(ge=0)]], Field(min_length=3, max_length=8)]


class RestMesh(Model):
    """Flat coordinates in the SAME frame as outline_mm. Each face uses zero-based vertex indices."""

    points_mm: list[PointMM] = Field(min_length=3, max_length=20_000)
    faces: list[Face] = Field(min_length=1, max_length=20_000)


class TransferReport(Model):
    scope: Literal["flat_panel_coverage"] = "flat_panel_coverage"
    passed: bool
    source_mm2: float
    mesh_mm2: float
    missing_mm2: float
    added_mm2: float
    overlap_mm2: float
    tolerance_mm2: float


def _polygon(points):
    poly = Polygon(points)
    if not poly.is_valid or poly.area <= 0:
        raise ValueError("Invalid polygon or mesh face")
    return poly


def check_mesh_transfer(
    outline_mm: Annotated[list[PointMM], Field(min_length=3, max_length=5_000)],
    mesh: RestMesh,
    tolerance_mm2: Annotated[float, Field(gt=0, le=100, allow_inf_nan=False)] = 1.0,
) -> TransferReport:
    """Compare a simple polygon against flat mesh faces in mm. Draped 3D coordinates are invalid."""
    source = _polygon(outline_mm)
    faces = []
    for face in mesh.faces:
        if len(set(face)) != len(face) or min(face) < 0 or max(face) >= len(mesh.points_mm):
            raise ValueError("Repeated or out-of-range index in face")
        faces.append(_polygon([mesh.points_mm[i] for i in face]))
    actual = union_all(faces)
    missing = source.difference(actual).area
    added = actual.difference(source).area
    overlap = max(0.0, math.fsum(p.area for p in faces) - actual.area)
    return TransferReport(
        passed=missing + added + overlap <= tolerance_mm2,
        source_mm2=source.area, mesh_mm2=actual.area,
        missing_mm2=missing, added_mm2=added, overlap_mm2=overlap,
        tolerance_mm2=tolerance_mm2,
    )
