"""얼굴 맞추기: 값 채우기, 눈 그리기, 어긋남 재기. Blender 없이 돈다"""
import json
import os
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

from 공통 import 형식
from 모듈 import 얼굴그리기, 얼굴맞추기, 얼굴일치

틀 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '틀')
배 = 280


def 옆칸():
    """정수리가 y 150이고, 앞 윤곽이 x 380인 옆모습"""
    m = np.zeros((1024, 1024), bool)
    m[150:700, 380:640] = True
    return m


def 민머리(눈옮김=0):
    """살색 얼굴에 짙은 눈 둘. 배경은 투명하다"""
    나 = {}
    for v in ('정면', '45도', '옆', '뒤'):
        g = Image.new('RGBA', (1024, 1024), (0, 0, 0, 0))
        d = ImageDraw.Draw(g)
        d.ellipse([372, 150, 652, 500], fill=(250, 222, 205, 255))
        if v == '정면':
            for x in (446, 578):
                d.ellipse([x - 24, 340 + 눈옮김, x + 24, 390 + 눈옮김], fill=(40, 25, 30, 255))
        나[v] = g
    return 나


def 깔기(들):
    나 = {}
    for v, g in 들.items():
        b = Image.new('RGBA', g.size, (200, 200, 204, 255))
        b.alpha_composite(g)
        나[v] = b.convert('RGB')
    return 나


class 맞추기(unittest.TestCase):
    def test_피규어에서_정수리와_옆선을_읽는다(자):
        적 = {'형식': '얼굴/1', '바탕': '기본', '원화': {'눈': [[1, 1], [2, 1]]}, '두상': {'옆선': '그림', '턱끝': 500}}
        d = 얼굴맞추기.값(적, 배, 옆칸())
        자.assertAlmostEqual(d['두상']['위'], 1 - 150 / 배 - 얼굴맞추기.정수리두께, 3)
        자.assertTrue(all(x == 380 for _, x in d['두상']['옆선']))
        자.assertNotIn('원화', d)
        자.assertEqual(적['두상']['옆선'], '그림')                              # 받은 것은 고치지 않는다

    def test_피규어가_없으면_옆선을_뺀다(자):
        d = 얼굴맞추기.값({'바탕': '기본', '두상': {'옆선': '그림', '볼': .9}}, 배)
        자.assertEqual(d['두상'], {'볼': .9})

    def test_다른_배율에서_읽은_자리는_막는다(자):
        with 자.assertRaisesRegex(얼굴맞추기.못맞춤, '배율'):
            얼굴맞추기.값({'바탕': '기본', '배율': 280}, 400, 옆칸())

    def test_얼굴이_있고_없는_이름은_알려_준다(자):
        자.assertGreaterEqual(len(얼굴맞추기.있는()), 10)
        자.assertTrue(os.path.exists(얼굴맞추기.바탕길('갸름')))
        with 자.assertRaisesRegex(얼굴맞추기.못맞춤, '고양이눈'):
            얼굴맞추기.바탕길('없는얼굴')

    def test_틀의_얼굴을_읽는다(자):
        d = 형식.읽기('얼굴', os.path.join(틀, '얼굴.json'))
        자.assertIn(d['바탕'], 얼굴맞추기.있는())


class 그리기(unittest.TestCase):
    def test_눈은_거울로_그린다(자):
        네 = lambda x0, y0, x1, y1: [[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]]
        d = {'흰자': 네(548, 348, 602, 388), '흰자그늘': 네(548, 348, 602, 358), '속눈썹': 네(545, 343, 606, 351), '선': [],
             '동자': {'둘레': [574, 368, 15, 18], '테': 2, '칠': [[574, 368, 15, 18, '100,40,40']], '빛': []},
             '색': {'흰자': '250,250,250', '그늘': '200,190,195', '속눈썹': '40,20,25', '테': '50,20,30'}}
        with tempfile.TemporaryDirectory() as t:
            얼굴그리기.그리기(d, 배, os.path.join(t, 'a.png'))
            with Image.open(os.path.join(t, 'a.png')) as im:
                A = np.asarray(im).astype(int)
        자.assertGreater((A[..., 3] > 128).sum(), 1000)
        자.assertLess(np.abs(A - A[:, ::-1]).max(2).astype(bool).mean(), .01)
        json.dumps(d)


class 재기(unittest.TestCase):
    def test_같으면_통과하고_눈이_내려가면_알려_준다(자):
        피 = 깔기(민머리())
        _, 말 = 얼굴일치.재기(피, 민머리(), 배)
        자.assertFalse([m for m in 말 if m.startswith('△ 눈 ')], 말)
        자.assertTrue(any('100%' in m for m in 말), 말)
        _, 말 = 얼굴일치.재기(피, 민머리(14), 배)
        자.assertTrue([m for m in 말 if m.startswith('△ 눈 ')], 말)

    def test_눈을_못_찾아도_멈추지_않는다(자):
        빈 = {v: Image.new('RGBA', (1024, 1024), (0, 0, 0, 0)) for v in ('정면', '45도', '옆', '뒤')}
        for g in 빈.values():
            ImageDraw.Draw(g).ellipse([372, 150, 652, 500], fill=(200, 200, 200, 255))
        얼굴일치.재기(깔기(빈), 빈, 배)


if __name__ == '__main__':
    unittest.main()
