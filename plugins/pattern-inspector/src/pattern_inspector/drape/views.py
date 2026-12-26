"""Orthographic software rasterizer. The MCP preview needs no display or GPU."""
import io
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .physics import norm
from .simulation import Scene, SimulationReport

BG = (243, 246, 245)
DYE = (33, 107, 115)
CLAY = (202, 187, 159)
RAMP = np.array([[36, 74, 111], [31, 153, 154], [240, 196, 95], [215, 68, 54]])


def normals(xyz, faces):
    tri = xyz[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    total = np.zeros_like(xyz)
    for col in faces.T:
        np.add.at(total, col, n)
    return total / np.maximum(norm(total)[:, None], 1e-12)


def heat(strain):
    return np.stack([np.interp(strain, [0., 2., 5., 10.], channel)
                     for channel in RAMP.T], axis=-1)


def _paint(rgb, zbuffer, points, faces, colors, light):
    # Interpolate lit vertices at pixel centres. Bound temporary arrays even
    # for very long triangles seen in profile.
    height, width = zbuffer.shape
    tri = points[faces]
    lo = np.maximum(np.ceil(tri[:, :, :2].min(axis=1)).astype(int), 0)
    hi = np.minimum(np.floor(tri[:, :, :2].max(axis=1)).astype(int), [width - 1, height - 1])
    a, b, c = tri.transpose(1, 2, 0)
    u, v = b - a, c - a
    det = u[0] * v[1] - u[1] * v[0]
    visible = np.flatnonzero((det < -1e-8) & (lo <= hi).all(axis=1))
    for block in np.array_split(visible, max(1, len(visible) // 100)):
        if not len(block):
            continue
        sizes = hi[block] - lo[block] + 1
        counts = sizes.prod(axis=1)
        t = np.repeat(block, counts)
        ix = np.arange(len(t)) - np.repeat(counts.cumsum() - counts, counts)
        stride = np.repeat(sizes[:, 0], counts)
        x = lo[t, 0] + ix % stride
        y = lo[t, 1] + ix // stride
        dx, dy = x - a[0, t], y - a[1, t]
        p = (dx * v[1, t] - dy * v[0, t]) / det[t]
        q = (dy * u[0, t] - dx * u[1, t]) / det[t]
        keep = (p >= -1e-7) & (q >= -1e-7) & (p + q <= 1.0000001)
        x, y, t, p, q = (r[keep] for r in (x, y, t, p, q))
        z = a[2, t] + p * u[2, t] + q * v[2, t]
        np.maximum.at(zbuffer, (y, x), z)
        front = z >= zbuffer[y, x]
        x, y, t, p, q = (r[front] for r in (x, y, t, p, q))
        lights = light[faces[t]]
        lum = (1 - p - q) * lights[:, 0] + p * lights[:, 1] + q * lights[:, 2]
        rgb[y, x] = np.clip(colors[t] * lum[:, None], 0, 255)


def _seams(rgb, depth, points, seamlines):
    for line in seamlines:
        for a, b in zip(points[line[:-1]], points[line[1:]]):
            samples = np.linspace(a, b, max(2, int(2 * np.linalg.norm(a[:2] - b[:2]))))
            x, y, z = samples.T
            x, y = np.rint(x).astype(int), np.rint(y).astype(int)
            inside = (x >= 0) & (x < rgb.shape[1]) & (y >= 0) & (y < rgb.shape[0])
            x, y, z = x[inside], y[inside], z[inside]
            shown = (depth[y, x] - z < 2.) & np.isfinite(depth[y, x])
            rgb[y[shown], x[shown]] = [240, 205, 135]


def render(scene: Scene, angle, width, height, scale, *, strain=False):
    rgb = np.full((height, width, 3), BG, dtype=np.uint8)
    depth = np.full((height, width), -np.inf)
    co, si = math.cos(angle), math.sin(angle)
    camera = np.array([[co, 0., si], [0., 1., 0.], [-si, 0., co]])
    fabric = scene.frames[-1]
    for body, xyz, faces in ((True, scene.form_xyz, scene.form_faces),
                             (False, fabric, scene.shell.faces)):
        view = xyz @ camera
        points = view * [scale, -scale, scale] + [width / 2, .15 * scale, 0]
        n = normals(xyz, faces) @ camera
        key = np.maximum(n @ [-.58, .47, .66], 0.)
        edge = np.maximum(n @ [.94, .29, -.28], 0.)
        light = .47 + .70 * key + .42 * edge
        colors = np.broadcast_to(CLAY if body else DYE, (len(faces), 3))
        if strain and not body:
            colors = heat(scene.strain)
            light = .88 + .12 * light
        _paint(rgb, depth, points, faces, colors, light)
        if not body and not strain:
            _seams(rgb, depth, points, scene.shell.seams)
    return Image.fromarray(rgb)


def preview(report: SimulationReport, scene: Scene) -> bytes:
    d = report.diagnostics
    w, h = 560, 1030
    image = Image.new("RGB", (4 * w, h + 238), BG)
    draw = ImageDraw.Draw(image)
    # Latin fallback works on a headless host with no system fonts.
    try:
        regular = ImageFont.truetype("DejaVuSans.ttf", 27)
        bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 32)
        title = "Драпировка прямой юбки"
        labels = ["Перед", "Вид сбоку", "Спинка", "Растяжение"]
        legend = "Растяжение ткани"
        state = "Движение затихло" if d.settled else "Ткань ещё движется"
    except OSError:
        regular, bold = ImageFont.load_default(size=27), ImageFont.load_default(size=32)
        title, legend = "Straight skirt drape", "Tensile strain"
        labels = ["Front", "Side", "Back", "Strain"]
        state = "Settled" if d.settled else "Still moving"
    ink = (30, 57, 61)
    draw.text((52, 28), title, fill=ink, font=bold)
    draw.text((4 * w - 52, 32), state, fill=(25, 110, 110), font=regular, anchor="ra")
    draw.line((52, 91, 4 * w - 52, 91), fill=(170, 185, 181), width=2)
    xyz = np.vstack((scene.frames[-1], scene.form_xyz))
    scale = min((h - 22) / (.15 - xyz[:, 1].min()), (w - 60) / (2 * norm(xyz[:, [0, 2]]).max()))
    for i, angle in enumerate((0., math.pi / 2, math.pi, 0. if d.peak.panel == "front" else math.pi)):
        view = render(scene, angle, w, h, scale, strain=i == 3)
        image.paste(view, (i * w, 104))
        draw.text(((i + .5) * w, h + 104), labels[i], fill=ink, font=bold, anchor="ma")
    draw.line((52, h + 163, 4 * w - 52, h + 163), fill=(170, 185, 181), width=2)
    draw.text((52, h + 182), f"P95   {d.tensile_p95_pct:.2f}%      MAX   {d.peak.strain_pct:.2f}%",
              fill=ink, font=regular)
    draw.text((4 * w - 890, h + 182), legend, fill=ink, font=regular, anchor="ra")
    for i, (color, label) in enumerate(zip(RAMP, ("0%", "2%", "5%", "10%+"))):
        x = 4 * w - 805 + i * 203
        draw.rounded_rectangle((x, h + 181, x + 68, h + 215), radius=7, fill=tuple(color))
        draw.text((x + 80, h + 182), label, fill=ink, font=regular)
    out = io.BytesIO()
    image.resize((2 * w, (h + 238) // 2), Image.Resampling.LANCZOS).save(out, "PNG")
    return out.getvalue()
