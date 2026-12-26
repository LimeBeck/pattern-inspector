import unittest

from pattern_inspector.mesh import RestMesh, check_mesh_transfer


class Transfer(unittest.TestCase):
    def setUp(self):
        self.rect = [[0, 0], [450, 0], [450, 100], [0, 100]]
        self.mesh = RestMesh(points_mm=self.rect, faces=[[0, 1, 2], [2, 3, 0]])

    def test_same_shape_split_into_triangles(self):
        self.assertTrue(check_mesh_transfer(self.rect, self.mesh).passed)

    def test_filled_v_cut_fails_before_draping(self):
        v = self.rect[:3] + [[240, 100], [225, 20], [210, 100]] + self.rect[3:]
        report = check_mesh_transfer(v, self.mesh)
        self.assertEqual(report.added_mm2, 1200)
        self.assertFalse(report.passed)

    def test_equal_area_but_different_coverage(self):
        shifted = [[x + 1, y] for x, y in self.rect]
        report = check_mesh_transfer(shifted, self.mesh)
        self.assertEqual(report.source_mm2, report.mesh_mm2)
        self.assertEqual(report.missing_mm2, 100)
        self.assertEqual(report.added_mm2, 100)
        self.assertFalse(report.passed)

    def test_duplicate_face(self):
        self.mesh.faces.append([0, 1, 2])
        report = check_mesh_transfer(self.rect, self.mesh)
        self.assertEqual(report.overlap_mm2, 22500)
        self.assertFalse(report.passed)

    def test_invalid_index(self):
        self.mesh.faces.append([1, 2, 4])
        with self.assertRaises(ValueError):
            check_mesh_transfer(self.rect, self.mesh)
