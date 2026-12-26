"""Elliptical dress form and collision projection, all distances in metres."""
import numpy as np
from pydantic import Field

from ..models import Model, Spec


class Settings(Model):
    depth_ratio: float = Field(default=.74, ge=.6, le=.98, description="Front-to-back depth / width")
    mass_g_m2: float = Field(default=170, ge=60, le=500)
    stretch_n_m: float = Field(default=280, ge=50, le=900, description="Effective mesh spring stiffness")
    bend_n_m: float = Field(default=.5, ge=.03, le=4, description="Effective hinge stiffness")
    step_mm: float = Field(default=18, ge=15, le=30, description="Nominal triangle spacing")


def smooth(t):
    t = np.clip(t, 0., 1.)
    return t * t * (3. - 2. * t)


class Form:
    """A standing hip form. The arc table normalizes the two specified girths."""

    def __init__(self, spec: Spec, settings: Settings):
        self.hip = spec.body.hip * .01
        self.waist = spec.body.waist * .01
        self.level = spec.hip_depth * .01
        self.bottom = self.level + .20
        self.ratio = settings.depth_ratio
        angles = np.linspace(0., 2 * np.pi, 2049)
        oval = np.column_stack((np.sin(angles), self.ratio * np.cos(angles)))
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(oval, axis=0), axis=1))]
        self.scale = arc[-1]
        self.arc = arc / self.scale
        self.oval = oval

    def profile(self, drop):
        t = smooth(drop / self.level)
        girth = self.waist + (self.hip - self.waist) * t
        girth += self.waist * .13 * smooth(-drop / .15)
        girth -= self.hip * .28 * smooth((drop - self.level) / .32)
        return girth / self.scale, -.023 * self.hip * t

    def radial_gap(self, xyz):
        # Radial clearance in the horizontal plane. The projection points
        # away from the moving centre of the ellipse, not its surface normal.
        radius, offset = self.profile(-xyz[:, 1])
        x, z = xyz[:, 0], xyz[:, 2] - offset
        distance = np.sqrt(x * x + z * z)
        scaled = np.maximum(np.sqrt(x * x + (z / self.ratio) ** 2), 1e-12)
        gap = distance * (1 - radius / scaled)
        gap[(-xyz[:, 1] > self.bottom) | (xyz[:, 1] > .132)] = np.inf
        return gap, distance, z

    def project(self, xyz):
        gap, distance, z = self.radial_gap(xyz)
        scale = np.maximum(.0016 - gap, 0.) / np.maximum(distance, 1e-10)
        xyz[:, 0] += scale * xyz[:, 0]
        xyz[:, 2] += scale * z

    def arrange(self, shell, spec):
        # A small lateral displacement of the lower skirt is released at t=0.
        drop = shell.drop
        t = smooth(drop / self.level)
        turn = shell.fraction[:, 0] * (1 - t) + shell.fraction[:, 1] * t
        turn %= 1.
        girth = spec.target.waist * .01 + (spec.target.hip - spec.target.waist) * .01 * t
        _, shift = self.profile(drop)
        lower = smooth((drop - self.level) / max(.05, drop.max() - self.level))
        radius = girth / self.scale + .007 * lower * np.cos(12 * np.pi * turn)
        x, z = (np.interp(turn, self.arc, column) * radius for column in self.oval.T)
        xyz = np.column_stack((x + .036 * lower, -drop + .012 * lower,
                               z + shift + .01 * lower))
        xyz[shell.waist, 1] = 0.
        self.project(xyz)
        return xyz

    def mesh(self, sides=72):
        sections = np.unique(np.r_[np.linspace(-.132, self.bottom, 40), 0., self.level])
        angle = np.arange(sides) * (2 * np.pi / sides)
        radius, offset = self.profile(sections[:, None])
        rings = np.stack((radius * np.sin(angle), np.broadcast_to(-sections[:, None],
                         (len(sections), sides)), radius * self.ratio * np.cos(angle) + offset), axis=2)
        xyz = rings.reshape(-1, 3)
        n = len(xyz)
        a = np.arange(n - sides)
        b = a - a % sides + (a + 1) % sides
        tri = [np.c_[a, a + sides, b], np.c_[b, a + sides, b + sides]]
        for row, y in ((0, 0), (n - sides, 1)):
            v = np.arange(row, row + sides)
            cap = np.c_[np.full(sides, n + y), v, np.roll(v, -1)]
            tri.append(cap if y == 0 else cap[:, ::-1])
        return np.vstack((xyz, rings[0].mean(axis=0), rings[-1].mean(axis=0))), np.vstack(tri)
