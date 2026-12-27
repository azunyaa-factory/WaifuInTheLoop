import unittest

import numpy as np

from common import geometry, raster
from tests import helpers


class GeometryTest(unittest.TestCase):
    def test_project(self):
        left, front = [.3, 0, 0], [0, -.3, 0]
        self.assertAlmostEqual(geometry.project(left, 'front', 100)[0], 542)
        self.assertAlmostEqual(geometry.project(left, 'back', 100)[0], 482)
        self.assertAlmostEqual(geometry.project(front, 'side', 100)[0], 482)
        self.assertLess(geometry.project(front, 'front', 100)[2], 0)
        self.assertLess(geometry.project(left, 'side', 100)[2], 0)

    def test_bend_count(self):
        t = np.linspace(0, 1, 50)
        for y, count in ((t * 0, 0), (t ** 2 * 40, 0), (np.sin(t * 2 * np.pi) * 10, 1), (np.sin(t * 4 * np.pi) * 10, 3)):
            self.assertEqual(geometry.bend_count(np.stack([t * 100, y], 1)), count)

    def test_one_curve_is_at_most_an_s(self):
        t = np.linspace(0, 1, 50)
        R, _ = geometry.one_curve(np.stack([np.sin(t * 5 * np.pi) * 6, t * 200], 1))
        self.assertLessEqual(geometry.bend_count(R), 1)
        np.testing.assert_allclose(R[0], [0, 0], atol=1e-6)

    def test_one_peak(self):
        v = geometry.one_peak([0, 3, 2, 5, 4, 4.5, 0])
        k = int(v.argmax())
        self.assertTrue((np.diff(v[:k + 1]) >= -1e-9).all() and (np.diff(v[k:]) <= 1e-9).all())

    def test_normals_point_outward(self):
        self.assertLess(geometry.normals(helpers.strip(-.1, .1)['grid'])[5, 5, 1], -.9)


class RasterTest(unittest.TestCase):
    def test_nearest_piece_wins(self):
        painted = [raster.paint_one(geometry.project(helpers.strip(-.1, .1, y)['grid'], 'front', 200), 1024, 1024) for y in (-.5, -.6)]
        depth, owner = raster.gather(painted, 1024, 1024)
        self.assertEqual(owner[200, 512], 1)
        self.assertAlmostEqual(float(depth[200, 512]), -120, places=3)
        self.assertEqual(owner[200, 700], -1)

    def test_rays(self):
        T = np.array([[[-1, -1, -1], [1, -1, -1], [0, -1, 1.]]])
        np.testing.assert_allclose(raster.rays(T, np.array([[0, -1, 0.], [0, 1, 0]])), [1, 0])


class SurfacesTest(unittest.TestCase):
    def test_ball(self):
        ball = helpers.ball(.5)
        self.assertAlmostEqual(float(ball.gap(np.array([0, -.6, 0]))), .1)
        np.testing.assert_allclose(ball.meet([[.3, 0, 0]], 1, -1)[0], [.3, -.4, 0], atol=2e-3)


if __name__ == '__main__':
    unittest.main()
