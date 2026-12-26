"""Simulate only a validated revision. No garment files or external processes."""
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..inspect import validate_pattern
from ..mesh import TransferReport
from ..models import Model, Pattern, Report, Spec
from .body import Form, Settings
from .panels import Shell, sew
from .physics import DT, ITERATIONS, STEPS, area, norm, settle


class Peak(Model):
    panel: Literal["front", "back"]
    flat_x_mm: float
    flat_y_mm: float
    strain_pct: float
    touches_fixed_waist: bool


class Diagnostics(Model):
    vertices: int
    triangles: int
    closed_darts: int
    closed_side_seams: int
    transfer_front: TransferReport
    transfer_back: TransferReport
    curve_deviation_mm: float
    settled: bool
    tail_mean_speed_cm_s: float
    tail_peak_speed_cm_s: float
    tensile_p95_pct: float
    peak: Peak
    area_over_5pct: float
    sampled_penetration_mm: float
    hem_range_mm: float
    alerts: list[str]


class SimulationReport(Model):
    status: Literal["blocked_2d", "simulated"]
    inspection: Report
    settings: Settings
    diagnostics: Diagnostics | None = None
    duration_s: float = STEPS * DT
    steps: int = STEPS
    iterations_per_step: int = ITERATIONS
    assumptions: tuple[str, ...] = (
        "Elliptical standing form from body waist, hips and hip depth",
        "Fixed waist ring, welded seams and darts, gravity, radial body contact",
        "Uncalibrated isotropic springs, no cloth self-contact, motion or sitting test",
        "Peak strain depends on mesh size, particularly near the fixed waist",
        "Diagnostics describe the simulation only and do not certify physical fit",
    )


@dataclass
class Scene:
    shell: Shell
    frames: np.ndarray
    strain: np.ndarray
    form_xyz: np.ndarray
    form_faces: np.ndarray


def tensile(rest, deformed):
    """Largest principal extension per triangle, invariant to rigid motion."""
    gradients = np.linalg.solve(rest[:, 1:] - rest[:, :1], deformed[:, 1:] - deformed[:, :1])
    stretch = np.linalg.svd(gradients, compute_uv=False)[:, 0]
    return np.maximum(0., (stretch - 1) * 100)


def _diagnose(shell, frames, form):
    triangles = frames[-1][shell.faces]
    strain = tensile(shell.rest, triangles)
    weights = area(shell.rest)
    order = strain.argsort()
    p95 = strain[order[np.searchsorted(weights[order].cumsum(), .95 * weights.sum())]]
    high = 100 * weights[strain > 5].sum() / weights.sum()
    peak = int(np.argmax(strain))
    x, y = shell.rest[peak].mean(axis=0) * 1000
    front, back = shell.panels
    speed = norm(np.diff(frames[-9:], axis=0).reshape(-1, 3)) * (100 / DT)
    settled = bool(speed.mean() < 1. and speed.max() < 5.)
    midpoints = (triangles + np.roll(triangles, 1, axis=1)) / 2
    probes = np.vstack((frames[-1], triangles.mean(axis=1), midpoints.reshape(-1, 3)))
    penetration = max(0., -1000 * form.radial_gap(probes)[0].min())
    alerts = []
    if not settled:
        alerts.append("still_moving")
    if penetration > 1:
        alerts.append("body_penetration")
    if high > 1:
        alerts.append("widespread_stretch")
    if strain[peak] > 5:
        alerts.append("local_stretch")
    if np.any(area_3d(triangles) < .25 * weights):
        alerts.append("collapsed_triangles")
    diagnostics = Diagnostics(
        vertices=len(shell.drop), triangles=len(shell.faces),
        closed_darts=len(shell.seams) - 2, closed_side_seams=2,
        transfer_front=front.transfer, transfer_back=back.transfer,
        curve_deviation_mm=round(max(front.deviation_mm, back.deviation_mm), 4),
        settled=settled, tail_mean_speed_cm_s=round(float(speed.mean()), 3),
        tail_peak_speed_cm_s=round(float(speed.max()), 3),
        tensile_p95_pct=round(float(p95), 3), area_over_5pct=round(float(high), 3),
        peak=Peak(panel="front" if peak < 2 * len(front.faces) else "back",
                  flat_x_mm=round(float(x), 2), flat_y_mm=round(float(y), 2),
                  strain_pct=round(float(strain[peak]), 3),
                  touches_fixed_waist=bool(np.isin(shell.faces[peak], shell.waist).any())),
        sampled_penetration_mm=round(float(penetration), 3),
        hem_range_mm=round(float(np.ptp(frames[-1, shell.hem, 1]) * 1000), 2),
        alerts=alerts,
    )
    return diagnostics, strain


def area_3d(tri):
    return norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])) / 2


def simulate(pattern: Pattern, spec: Spec, settings: Settings | None = None):
    settings = settings or Settings()
    report = validate_pattern(pattern, spec)
    if not report.passed:
        return SimulationReport(status="blocked_2d", inspection=report, settings=settings,
                                duration_s=0., steps=0), None
    if not (.25 < spec.body.waist * .01 < 2 and .3 < spec.body.hip * .01 < 2.5
            and 5 <= spec.hip_depth <= 50 and spec.side_length <= 140):
        raise ValueError("Measurements outside the supported 3D form range")
    shell = sew(pattern, settings.step_mm)
    form = Form(spec, settings)
    initial = form.arrange(shell, spec)
    frames = settle(shell, form, initial, settings)
    diagnostics, strain = _diagnose(shell, frames, form)
    body, faces = form.mesh()
    return SimulationReport(status="simulated", inspection=report, settings=settings,
                            diagnostics=diagnostics), Scene(shell, frames, strain, body, faces)
