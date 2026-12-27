"""Fitting the face: filling in values, drawing eyes, measuring what is off. Runs without Blender"""
import json
import os
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

from common import formats
from modules import draw_face, fit_face, face_match

templates = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'templates')
scale = 280


def side_cells():
    """A profile with the crown at y 150 and the front outline at x 380"""
    m = np.zeros((1024, 1024), bool)
    m[150:700, 380:640] = True
    return m


def bald(eye_shift=0):
    """A skin-colored face with two dark eyes on a transparent background"""
    out = {}
    for v in ('front', '45', 'side', 'back'):
        g = Image.new('RGBA', (1024, 1024), (0, 0, 0, 0))
        d = ImageDraw.Draw(g)
        d.ellipse([372, 150, 652, 500], fill=(250, 222, 205, 255))
        if v == 'front':
            for x in (446, 578):
                d.ellipse([x - 24, 340 + eye_shift, x + 24, 390 + eye_shift], fill=(40, 25, 30, 255))
        out[v] = g
    return out


def on_gray(items):
    out = {}
    for v, g in items.items():
        b = Image.new('RGBA', g.size, (200, 200, 204, 255))
        b.alpha_composite(g)
        out[v] = b.convert('RGB')
    return out


class FitTest(unittest.TestCase):
    def test_reads_crown_and_profile_from_the_figure(self):
        given = {'format': 'face/1', 'base': 'default', 'original': {'eye': [[1, 1], [2, 1]]}, 'head': {'profile': 'picture', 'chin': 500}}
        d = fit_face.values(given, scale, side_cells())
        self.assertAlmostEqual(d['head']['top'], 1 - 150 / scale - fit_face.crown_thickness, 3)
        self.assertTrue(all(x == 380 for _, x in d['head']['profile']))
        self.assertNotIn('original', d)
        self.assertEqual(given['head']['profile'], 'picture')  # the input is not changed

    def test_drops_the_profile_without_a_figure(self):
        d = fit_face.values({'base': 'default', 'head': {'profile': 'picture', 'cheek': .9}}, scale)
        self.assertEqual(d['head'], {'cheek': .9})

    def test_rejects_places_read_at_another_scale(self):
        with self.assertRaisesRegex(fit_face.CannotFit, 'scale'):
            fit_face.values({'base': 'default', 'scale': 280}, 400, side_cells())

    def test_faces_exist_and_unknown_names_are_reported(self):
        self.assertGreaterEqual(len(fit_face.available()), 10)
        self.assertTrue(os.path.exists(fit_face.base_path('slim')))
        with self.assertRaisesRegex(fit_face.CannotFit, 'cat-eyes'):
            fit_face.base_path('no-such-face')

    def test_reads_the_template_face(self):
        d = formats.read('face', os.path.join(templates, 'face.json'))
        self.assertIn(d['base'], fit_face.available())


class DrawTest(unittest.TestCase):
    def test_eyes_are_drawn_mirrored(self):
        quad = lambda x0, y0, x1, y1: [[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]]
        d = {'white': quad(548, 348, 602, 388), 'white_shade': quad(548, 348, 602, 358), 'lash': quad(545, 343, 606, 351), 'lines': [],
             'iris': {'contour': [574, 368, 15, 18], 'rim': 2, 'fills': [[574, 368, 15, 18, '100,40,40']], 'highlights': []},
             'color': {'white': '250,250,250', 'shade': '200,190,195', 'lash': '40,20,25', 'rim': '50,20,30'}}
        with tempfile.TemporaryDirectory() as t:
            draw_face.draw(d, scale, os.path.join(t, 'a.png'))
            with Image.open(os.path.join(t, 'a.png')) as im:
                A = np.asarray(im).astype(int)
        self.assertGreater((A[..., 3] > 128).sum(), 1000)
        self.assertLess(np.abs(A - A[:, ::-1]).max(2).astype(bool).mean(), .01)
        json.dumps(d)


class MatchTest(unittest.TestCase):
    def test_passes_when_equal_and_reports_a_lowered_eye(self):
        fig = on_gray(bald())
        _, notes = face_match.measure(fig, bald(), scale)
        self.assertFalse([m for m in notes if m.startswith('△ eye ')], notes)
        self.assertTrue(any('100%' in m for m in notes), notes)
        _, notes = face_match.measure(fig, bald(14), scale)
        self.assertTrue([m for m in notes if m.startswith('△ eye ')], notes)

    def test_keeps_going_when_no_eye_is_found(self):
        blank = {v: Image.new('RGBA', (1024, 1024), (0, 0, 0, 0)) for v in ('front', '45', 'side', 'back')}
        for g in blank.values():
            ImageDraw.Draw(g).ellipse([372, 150, 652, 500], fill=(200, 200, 200, 255))
        face_match.measure(on_gray(blank), blank, scale)


if __name__ == '__main__':
    unittest.main()
