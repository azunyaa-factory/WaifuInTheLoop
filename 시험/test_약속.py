"""모듈 사이의 약속: 서로 부르지 않는다, bpy는 블렌더안에만 있다, 자료의 꼴을 검사한다"""
import ast
import glob
import os
import tempfile
import unittest

import numpy as np

from 공통 import 단계, 형식

뿌리 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def 부른것(p):
    with open(p, encoding='utf-8') as f:
        글 = f.read()
    for n in ast.walk(ast.parse(글)):
        if isinstance(n, ast.Import):
            yield from (a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            yield ('.' * n.level) + (n.module or '')


class 약속(unittest.TestCase):
    def test_모듈은_서로_부르지_않는다(자):
        이름들 = {os.path.basename(p)[:-3] for p in glob.glob(os.path.join(뿌리, '모듈', '*.py'))}
        for p in glob.glob(os.path.join(뿌리, '모듈', '*.py')) + glob.glob(os.path.join(뿌리, '공통', '*.py')):
            for n in 부른것(p):
                자.assertNotEqual(n.split('.')[0], '모듈', p)
                if os.sep + '모듈' + os.sep in p:
                    자.assertFalse(n.startswith('.') or n in 이름들, f'{p}: {n}')

    def test_bpy는_블렌더안에만(자):
        for p in glob.glob(os.path.join(뿌리, '**', '*.py'), recursive=True):
            있 = any(n.split('.')[0] in ('bpy', 'mathutils', 'bmesh') for n in 부른것(p))
            자.assertFalse(있 and os.sep + '블렌더안' + os.sep not in p, p)

    def test_형식(자):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, '위아래.json')
            형식.쓰기('위아래', p, {'관계': []})
            자.assertEqual(형식.읽기('위아래', p)['관계'], [])
            with open(p, 'w', encoding='utf-8') as f:
                f.write('{"형식": "위아래/0", "관계": []}')
            with 자.assertRaisesRegex(형식.형식어긋남, '의견'):
                형식.읽기('위아래', p)
            with 자.assertRaises(형식.형식어긋남):
                형식.쓰기('위아래', p, {})

    def test_묶어담기(자):
        들 = [{'이름': 'ㄱ', '격자': np.random.rand(4, 3, 3), 'x': 1}, {'이름': 'ㄴ', '격자': np.random.rand(7, 5, 3), 'x': 2}]
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, '면.npz')
            형식.쓰기('면', p, 형식.묶어담기(들, ['격자']))
            나 = 형식.풀어내기(형식.읽기('면', p), ['격자'])
        자.assertEqual([m['x'] for m in 나], [1, 2])
        np.testing.assert_allclose(나[1]['격자'], 들[1]['격자'])

    def test_문(자):
        with tempfile.TemporaryDirectory() as d:
            def 적(t):
                with open(os.path.join(d, 'a.json'), 'w') as f:
                    f.write(t)
            적('1')
            만 = lambda: 단계.차례(d, [('하나', ['a.json'], True), ('둘', [], False)])
            차 = 만()
            with 자.assertRaises(단계.막힘):
                차.앞확인('둘')
            with 자.assertRaises(단계.막힘):
                차.오케이('하나', '좋아')                                       # 돌리지도 않고 오케이를 적을 수 없다
            차.적기('하나', True)
            자.assertEqual(차.지금(), ('하나', '오케이 기다림'))
            with 자.assertRaises(단계.막힘):
                차.앞확인('둘')
            with 자.assertRaises(단계.막힘):
                차.오케이('하나', ' ')
            차.오케이('하나', '좋아')
            만().앞확인('둘')
            적('2')                                                         # 받은 파일이 바뀌면 다시 해야 하고 오케이도 사라진다
            자.assertEqual(만().어디('하나'), '다시')
            차 = 만()
            차.적기('하나', True)
            자.assertEqual(차.어디('하나'), '오케이 기다림')

    def test_앞_단계를_다시_하면_뒤도_다시다(자):
        with tempfile.TemporaryDirectory() as d:
            차 = 단계.차례(d, [('하나', [], False), ('둘', [], False)])
            차.적기('하나', True)
            차.적기('둘', True)
            자.assertEqual(차.지금()[0], None)
            차.적기('하나', True)
            자.assertEqual(차.지금(), ('둘', '다시'))

if __name__ == '__main__':
    unittest.main()
