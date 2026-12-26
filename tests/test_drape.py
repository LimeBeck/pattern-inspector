import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from pydantic import ValidationError

from pattern_inspector.draft import draft_pattern
from pattern_inspector.drape.body import Form, Settings
from pattern_inspector.drape.export import glb, write_scene
from pattern_inspector.drape.panels import sew
from pattern_inspector.drape.physics import DT, STEPS, area
from pattern_inspector.drape.simulation import simulate, tensile
from pattern_inspector.models import Layout, Spec

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class Drape(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = Spec.model_validate_json((EXAMPLES / "brief.json").read_bytes())
        layout = Layout.model_validate_json((EXAMPLES / "layout.json").read_bytes())
        cls.pattern = draft_pattern(cls.spec, layout)
        cls.report, cls.scene = simulate(cls.pattern, cls.spec)

    def test_bad_2d_revision_does_not_run_physics(self):
        broken = self.pattern.model_copy(deep=True)
        for p in broken.pieces:
            for n in p.outline[-3:-1]:
                n.p[0] += 6
        with patch("pattern_inspector.drape.simulation.sew") as builder:
            report, scene = simulate(broken, self.spec)
        self.assertIsNone(scene)
        self.assertEqual(report.status, "blocked_2d")
        self.assertEqual(report.steps, 0)
        self.assertEqual(report.inspection.checks[1].delta_mm, 240.)
        builder.assert_not_called()

    def test_material_settings_reject_nonphysical_inputs(self):
        for options in [{"depth_ratio": 0}, {"mass_g_m2": "100"}, {"step_mm": 0.1},
                        {"stretch_n_m": float("inf")}, {"gravity": 0}, {"bend_n_m": -1}]:
            with self.assertRaises(ValidationError):
                Settings(**options)

    def test_form_girths_and_contact(self):
        form = Form(self.spec, Settings())
        xyz, _ = form.mesh(sides=180)
        for y, expected in ((0., 72), (-.2, 98)):
            ring = xyz[xyz[:, 1] == y]
            perimeter = np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1).sum()
            self.assertAlmostEqual(perimeter * 100, expected, delta=.02)
        probes = np.array([[.01, 0., .03], [.2, -.2, .3]])
        outside = probes[1].copy()
        form.project(probes)
        self.assertGreater(form.radial_gap(probes)[0].min(), .0015)
        np.testing.assert_allclose(outside, probes[1])

    def test_pattern_area_darts_and_closed_shell(self):
        shell = self.scene.shell
        d = self.report.diagnostics
        self.assertEqual((d.closed_darts, d.closed_side_seams), (6, 2))
        self.assertTrue(d.transfer_front.passed and d.transfer_back.passed)
        self.assertLess(d.curve_deviation_mm, .4)
        expected = 2 * (d.transfer_front.source_mm2 + d.transfer_back.source_mm2)
        self.assertAlmostEqual(area(shell.rest).sum() * 1e6, expected, places=4)
        edges = np.concatenate([shell.faces[:, [i, (i+1) % 3]] for i in range(3)])
        directed = set(map(tuple, edges))
        self.assertEqual(len(directed), len(edges))
        rim = [(a, b) for a, b in edges if (b, a) not in directed]
        self.assertEqual(sorted(a for a, b in rim), sorted([*shell.waist, *shell.hem]))

    def test_zero_darts(self):
        brief = Spec.model_validate(self.spec.model_dump(exclude={"front"}))
        pattern = draft_pattern(brief, Layout(side_intake=7, front_darts=[], back_darts=[]))
        shell = sew(pattern, 24)
        self.assertEqual(len(shell.seams), 2)

    def test_tensile_is_rigid_invariant(self):
        rest = np.array([[[0., 0.], [3., 0.], [0., 1.]]])
        tri = np.array([[[2., 4., 3.], [2., 4., 6.], [2., 3., 3.]]])
        self.assertAlmostEqual(tensile(rest, tri)[0], 0.)
        tri[0, 1, 2] += .3
        self.assertAlmostEqual(tensile(rest, tri)[0], 10.)

    def test_motion_and_clamped_support(self):
        frames, shell = self.scene.frames, self.scene.shell
        self.assertEqual(len(frames), STEPS + 1)
        self.assertAlmostEqual(self.report.duration_s, STEPS * DT)
        self.assertTrue(np.isfinite(frames).all())
        self.assertLess(np.abs(np.diff(frames[:, shell.waist], axis=0)).max(), 1e-9)
        self.assertGreater(frames[0, shell.hem, 0].mean() - frames[-1, shell.hem, 0].mean(), .01)
        self.assertLess(frames[-1, shell.hem, 1].mean(), frames[0, shell.hem, 1].mean())
        self.assertTrue(self.report.diagnostics.settled)
        self.assertLess(self.report.diagnostics.sampled_penetration_mm, 1.)

    def test_same_pattern_on_larger_form_detects_strain_without_hem_collapse(self):
        # Explicit stress test. Keep garment dimensions constant as body girth increases.
        spec = Spec.model_validate_json((EXAMPLES / "form-stress.json").read_bytes())
        report, scene = simulate(self.pattern, spec)
        self.assertTrue(report.inspection.passed)
        self.assertIn("widespread_stretch", report.diagnostics.alerts)
        self.assertGreater(report.diagnostics.tensile_p95_pct,
                           self.report.diagnostics.tensile_p95_pct + 3.)
        self.assertGreater(report.diagnostics.area_over_5pct, 5.)
        self.assertLess(scene.frames[-1, scene.shell.hem, 1].mean(), -.58)
        self.assertLess(report.diagnostics.sampled_penetration_mm, 1.)

    def test_glb_matches_final_frame_in_metres(self):
        data = glb(self.scene)
        magic, version, length, json_length, kind = struct.unpack_from("<4sIIII", data)
        self.assertEqual((magic, version, length, kind), (b"glTF", 2, len(data), 0x4E4F534A))
        doc = json.loads(data[20:20+json_length])
        self.assertEqual(len(doc["meshes"]), 2)
        view = doc["bufferViews"][0]
        pos = np.frombuffer(data, dtype="<f4", count=view["byteLength"] // 4,
                            offset=28 + json_length + view["byteOffset"])
        np.testing.assert_allclose(self.scene.frames[-1], pos.reshape(-1, 3), atol=1e-6)

    def test_offline_bundle(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work) / "scene"
            write_scene(out, self.report, self.scene)
            self.assertEqual({p.name for p in out.iterdir()},
                             {"report.json", "views.png", "drape.glb", "viewer.html"})
            html = (out / "viewer.html").read_text(encoding="utf-8")
            self.assertNotIn("__SCENE_DATA__", html)
            self.assertNotIn("<script src", html)
            png = Image.open(io.BytesIO((out / "views.png").read_bytes()))
            self.assertEqual(png.format, "PNG")
            self.assertGreater(png.width, 1000)
            self.assertEqual(json.loads((out / "report.json").read_bytes()),
                             self.report.model_dump(mode="json"))
            with patch("pattern_inspector.drape.export.preview", return_value=b""):
                with self.assertRaises(FileExistsError):
                    write_scene(out, self.report, self.scene)
