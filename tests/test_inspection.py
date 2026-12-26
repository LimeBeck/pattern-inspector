import math
import unittest
from pathlib import Path
from xml.etree import ElementTree

from pydantic import ValidationError

from pattern_inspector.draft import draft_pattern
from pattern_inspector.export import export_pattern
from pattern_inspector.inspect import _curve, measure_pattern, validate_pattern
from pattern_inspector.models import Layout, Pattern, Spec

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class Inspection(unittest.TestCase):
    def setUp(self):
        self.spec = Spec.model_validate_json((EXAMPLES / "brief.json").read_bytes())
        self.layout = Layout.model_validate_json((EXAMPLES / "layout.json").read_bytes())
        self.pattern = draft_pattern(self.spec, self.layout)
        self.front, self.back = (p.outline for p in self.pattern.pieces)

    def test_asymmetric_distribution_round_trip(self):
        check = validate_pattern(self.pattern, self.spec)
        self.assertTrue(check.passed)
        self.assertEqual(len(check.checks), 16)
        self.pattern.pieces.reverse()
        m = measure_pattern(self.pattern)
        self.assertAlmostEqual(m.front.hip, 25)
        self.assertAlmostEqual(m.back.hip, 26)
        self.assertAlmostEqual(m.hip, 102)
        self.assertAlmostEqual(m.waist, 74)
        self.assertAlmostEqual(m.back.side, 65, places=4)

    def test_draft_is_not_measurement(self):
        # Wrong ease input in the generator. Only the external brief is authoritative.
        bad = self.spec.model_dump()
        bad["ease"]["hip"] += 24
        wrong = draft_pattern(Spec.model_validate(bad), self.layout)
        report = validate_pattern(wrong, self.spec)
        self.assertFalse(report.passed)
        rows = {r.code: r for r in report.checks}
        self.assertEqual(rows["hip"].delta_mm, 240)
        self.assertTrue(rows["seams.side"].passed)
        self.assertIsNone(export_pattern(wrong, self.spec).svg)

    def test_equal_seams_can_both_be_too_long(self):
        for piece in self.pattern.pieces:
            for node in piece.outline[-2:]:
                node.p[1] += 1.25
        rows = {r.code: r for r in validate_pattern(self.pattern, self.spec).checks}
        self.assertTrue(rows["seams.side"].passed)
        self.assertAlmostEqual(rows["front.side_length"].delta_mm, 12.5, places=4)
        self.assertFalse(rows["back.side_length"].passed)

    def test_hip_depth_is_from_side_waist(self):
        for n in self.front[:-3]:
            n.p[1] -= 1
        rows = {r.code: r for r in validate_pattern(self.pattern, self.spec).checks}
        self.assertEqual(rows["front.hip_depth"].delta_mm, 10)

    def test_girth_alone_does_not_check_front_arc(self):
        spec = self.spec.model_dump()
        spec["front"]["waist"] -= 1
        checks = validate_pattern(self.pattern, Spec.model_validate(spec)).checks
        rows = {r.code: r for r in checks}
        self.assertTrue(rows["waist"].passed)
        self.assertFalse(rows["front.waist"].passed)

    def test_shifting_dart_apex_is_detected(self):
        self.front[2].p[0] += 0.8
        check = validate_pattern(self.pattern, self.spec)
        self.assertIn("front.dart_1.leg_difference", {r.code for r in check.checks if not r.passed})

    def test_threshold_is_inclusive_without_rounding_away_errors(self):
        for piece in self.pattern.pieces:
            for node in piece.outline[-2:]:
                node.p[1] += 0.2
        self.assertTrue(validate_pattern(self.pattern, self.spec).passed)
        for node in self.front[-2:]:
            node.p[1] += 0.001
        self.assertFalse(validate_pattern(self.pattern, self.spec).passed)

    def test_invalid_geometry_blocks_rendering(self):
        for error in ("name", "orientation", "negative", "crossing", "empty", "apex", "hip", "curved_hem"):
            with self.subTest(error):
                broken = self.pattern.model_copy(deep=True)
                n = broken.pieces[0].outline
                if error == "name":
                    n[1].name = n[0].name
                elif error == "orientation":
                    n[-4].c[0][1] = -1
                elif error == "negative":
                    n[-1].p[0] += 0.2
                elif error == "crossing":
                    n[0].c = [[-20, 10], [1, 5]]
                elif error == "empty":
                    n[1].p = n[0].p
                elif error == "apex":
                    n[2].p[1] = -2
                elif error == "hip":
                    n[-3].name = "unmarked"
                else:
                    n[-2].c = [[12, 60], [3, 60]]
                with self.assertRaises(ValueError):
                    export_pattern(broken, self.spec)

    def test_input_contract(self):
        for value in ("74", False, float("nan"), float("inf"), -10, 0):
            doc = self.spec.model_dump()
            doc["body"]["waist"] = value
            with self.subTest(value=value), self.assertRaises(ValidationError):
                Spec.model_validate(doc)
        for change in ({"unit": "inch"}, {"passed": True}, {"tol_mm": {"girth": 300}}):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                Spec.model_validate({**self.spec.model_dump(), **change})
        doc = self.pattern.model_dump()
        doc["pieces"][1]["name"] = "Skirt front"
        with self.assertRaises(ValidationError):
            Pattern.model_validate(doc)

    def test_zero_darts(self):
        spec = self.spec.model_dump(exclude={"front"})
        layout = Layout(side_intake=7, front_darts=[], back_darts=[])
        spec = Spec.model_validate(spec)
        p = draft_pattern(spec, layout)
        self.assertTrue(validate_pattern(p, spec).passed)
        self.assertFalse(measure_pattern(p).front.dart_differences)

    def test_incompatible_draft_parameters(self):
        for change in ({"side_intake": 20}, {"back_darts": [30]}, {"front_darts": []}):
            layout = Layout.model_validate({**self.layout.model_dump(), **change})
            with self.subTest(change=change), self.assertRaises(ValueError):
                draft_pattern(self.spec, layout)

    def test_arc_integral(self):
        # Parametric x=3t, y=3t². Closed form for the arc length.
        exact = 1.5 * math.sqrt(5) + 0.75 * math.asinh(2)
        self.assertAlmostEqual(_curve((0, 0), (1, 0), (2, 1), (3, 3), []), exact, delta=1e-4)

    def test_export_remeasures_the_current_shape(self):
        result = export_pattern(self.pattern, self.spec)
        root = ElementTree.fromstring(result.svg)
        _, _, width, height = root.get("viewBox").split()
        self.assertEqual(root.get("width"), f"{width}mm")
        self.assertEqual(root.get("height"), f"{height}mm")
        square = root.find(".//*[@id='calibration']")
        self.assertEqual((square.get("width"), square.get("height")), ("50", "50"))
        paths = [p.get("d") for p in root.findall(".//{*}path") if " C " in p.get("d")]
        self.assertEqual(len(paths), 2)
        self.assertIn("268.000000 302.000000", paths[0])
        for n in self.back[-2:]:
            n.p[1] -= 1
        self.assertIsNone(export_pattern(self.pattern, self.spec).svg)

    def test_demo_is_the_exported_geometry(self):
        expected = (EXAMPLES / "preview.svg").read_text(encoding="utf-8")
        self.assertEqual(export_pattern(self.pattern, self.spec).svg, expected)
