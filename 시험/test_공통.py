import unittest

import numpy as np

from 공통 import 기하, 셈
from 시험 import 돕기


class 기하시험(unittest.TestCase):
    def test_투영(자):
        왼, 앞 = [.3, 0, 0], [0, -.3, 0]
        자.assertAlmostEqual(기하.투영(왼, '정면', 100)[0], 542)
        자.assertAlmostEqual(기하.투영(왼, '뒤', 100)[0], 482)
        자.assertAlmostEqual(기하.투영(앞, '옆', 100)[0], 482)
        자.assertLess(기하.투영(앞, '정면', 100)[2], 0)
        자.assertLess(기하.투영(왼, '옆', 100)[2], 0)

    def test_휨수(자):
        t = np.linspace(0, 1, 50)
        for y, 수 in ((t * 0, 0), (t ** 2 * 40, 0), (np.sin(t * 2 * np.pi) * 10, 1), (np.sin(t * 4 * np.pi) * 10, 3)):
            자.assertEqual(기하.휨수(np.stack([t * 100, y], 1)), 수)

    def test_한곡선은_S까지(자):
        t = np.linspace(0, 1, 50)
        R, _ = 기하.한곡선(np.stack([np.sin(t * 5 * np.pi) * 6, t * 200], 1))
        자.assertLessEqual(기하.휨수(R), 1)
        np.testing.assert_allclose(R[0], [0, 0], atol=1e-6)

    def test_한봉우리(자):
        v = 기하.한봉우리([0, 3, 2, 5, 4, 4.5, 0])
        k = int(v.argmax())
        자.assertTrue((np.diff(v[:k + 1]) >= -1e-9).all() and (np.diff(v[k:]) <= 1e-9).all())

    def test_겉쪽은_밖을_본다(자):
        자.assertLess(기하.겉쪽(돕기.띠(-.1, .1)['격자'])[5, 5, 1], -.9)


class 셈시험(unittest.TestCase):
    def test_앞의_것이_남는다(자):
        칠 = [셈.한칠(기하.투영(돕기.띠(-.1, .1, y)['격자'], '정면', 200), 1024, 1024) for y in (-.5, -.6)]
        깊, 누 = 셈.모으기(칠, 1024, 1024)
        자.assertEqual(누[200, 512], 1)
        자.assertAlmostEqual(float(깊[200, 512]), -120, places=3)
        자.assertEqual(누[200, 700], -1)

    def test_광선(자):
        T = np.array([[[-1, -1, -1], [1, -1, -1], [0, -1, 1.]]])
        np.testing.assert_allclose(셈.광선(T, np.array([[0, -1, 0.], [0, 1, 0]])), [1, 0])


class 받침면시험(unittest.TestCase):
    def test_공(자):
        공 = 돕기.공(.5)
        자.assertAlmostEqual(float(공.띄움(np.array([0, -.6, 0]))), .1)
        np.testing.assert_allclose(공.만나기([[.3, 0, 0]], 1, -1)[0], [.3, -.4, 0], atol=2e-3)


if __name__ == '__main__':
    unittest.main()
