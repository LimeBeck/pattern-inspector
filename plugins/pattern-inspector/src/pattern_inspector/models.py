"""Validated inputs. Keep the design brief separate from measured geometry."""
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


Length = Annotated[float, Field(gt=0, le=500)]
Signed = Annotated[float, Field(ge=-500, le=500)]
Point = Annotated[list[Signed], Field(min_length=2, max_length=2)]


class Girths(Model):
    waist: Length
    hip: Length


class Ease(Model):
    """Additions to FULL body circumferences in cm."""

    waist: Signed
    hip: Signed


class Tolerances(Model):
    """Diagnostic limits in mm. A job can tighten the default limits."""

    girth: float = Field(default=2, gt=0, le=2)
    level: float = Field(default=2, gt=0, le=2)
    length: float = Field(default=2, gt=0, le=2)
    pair: float = Field(default=1, gt=0, le=1)


class Spec(Model):
    unit: Literal["cm"]
    body: Girths
    ease: Ease
    hip_depth: Length = Field(description="Vertical drop from the side waist point.")
    side_length: Length = Field(description="Sewing-line length from side waist to hem.")
    front: Girths | None = Field(
        default=None, description="Optional finished full-front arcs, including ease."
    )
    tol_mm: Tolerances = Field(default_factory=Tolerances)

    @property
    def target(self) -> Girths:
        return Girths(waist=self.body.waist + self.ease.waist, hip=self.body.hip + self.ease.hip)

    @model_validator(mode="after")
    def check_dimensions(self) -> Self:
        target = self.target
        if self.hip_depth >= self.side_length:
            raise ValueError("Hip depth must be smaller than the side seam length")
        if self.front and (self.front.waist >= target.waist or self.front.hip >= target.hip):
            raise ValueError("Finished front arcs must leave room for the back")
        return self


class Layout(Model):
    """Side intake per half and dart depths in cm. The draft divides intake equally."""

    side_intake: float = Field(ge=0, le=100)
    front_darts: list[Length] = Field(max_length=6)
    back_darts: list[Length] = Field(max_length=6)


class Node(Model):
    name: str = Field(min_length=1, max_length=64)
    p: Point
    c: list[Point] | None = Field(
        default=None, min_length=2, max_length=2,
        description="Cubic Bezier controls from this node to the next.",
    )
    dart: bool = Field(default=False, description="True only at a dart apex.")


class Piece(Model):
    name: Literal["Skirt front", "Skirt back"]
    outline: list[Node] = Field(min_length=5, max_length=64)


class Pattern(Model):
    unit: Literal["cm"]
    pieces: list[Piece] = Field(min_length=2, max_length=2)

    @model_validator(mode="after")
    def check_pair(self) -> Self:
        if self.pieces[0].name == self.pieces[1].name:
            raise ValueError("Supply one half front and one half back")
        return self


class Check(Model):
    code: str
    measured_mm: float
    target_mm: float
    delta_mm: float
    tolerance_mm: float
    passed: bool


class Report(Model):
    scope: Literal["straight_skirt_sewing_lines"] = "straight_skirt_sewing_lines"
    passed: bool
    checks: list[Check]
    unverified: list[str] = Field(default_factory=lambda: [
        "waist truing after closing darts", "waistband", "seam allowances",
        "fabric and fit on the wearer", "printed scale",
    ])
