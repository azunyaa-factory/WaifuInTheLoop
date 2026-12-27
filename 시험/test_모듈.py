import threading
import unittest
import urllib.error
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

from 공통 import 기하
from 모듈 import 견줌, 결, 규칙, 그림, 눌림, 다발, 맞추기, 받침, 부탁, 색칠, 선, 얼굴, 위아래, 일치, 짓기, 폭, 화면
from 시험 import 돕기

빈칸 = {v: (np.zeros((1024, 1024), bool), np.ones((1024, 1024), bool)) for v in 기하.보기들}


def 판(칸=빈칸):
    return 일치.판(np.zeros((1, 3, 3)) + [0, 0, -5.], 칸, 280)


class 선시험(unittest.TestCase):
    def test_골을_따라간다(자):
        g = Image.new('RGB', (1024, 1024), (240, 180, 100))
        for x in range(20, 1024, 40):
            ImageDraw.Draw(g).line([(x, 0), (x, 1023)], fill=(90, 50, 20), width=3)
        털 = np.ones((1024, 1024), bool)
        d = 선.뽑기({'선': {'정면': {'골': [[504, 200], [505, 300], [504, 400]], '가려진*': [[504, 200], [504, 400]]}}}, {'정면': g}, {'정면': (털, 털)})
        자.assertAlmostEqual(d['선']['정면']['골'][30][0], 500, delta=1.6)
        자.assertAlmostEqual(d['선']['정면']['가려진'][30][0], 504, delta=.1)

    def test_꼬리의_물결은_나눔부터_산다(자):
        y = np.linspace(100, 900, 17)
        물결 = np.stack([500 + 30 * np.sin((y - 100) / 800 * 5 * np.pi), y], 1).tolist()
        털 = np.ones((1024, 1024), bool)
        d = 선.뽑기({'넘김': {'꼬': []}, '선': {'정면': {'꼬a*': 물결, '앞*': 물결}}}, {'정면': Image.new('RGB', (1024, 1024), 'white')}, {'정면': (털, 털)})
        후 = 선.물결로(d)['선']['정면']
        휨 = lambda p: 기하.휨수(np.array(p), 7)
        자.assertGreater(휨(후['꼬a']), 휨(d['선']['정면']['꼬a']))
        자.assertEqual(후['앞'], d['선']['정면']['앞'])
        자.assertLessEqual(휨(후['앞']), 1)


class 색칠시험(unittest.TestCase):
    def test_조각과_경계와_몫(자):
        g = Image.new('RGB', (1024, 1024), (200, 200, 200))
        d = ImageDraw.Draw(g)
        for k, 색 in enumerate(((240, 40, 40), (250, 200, 30), (40, 160, 60))):
            d.rectangle([400 + 60 * k, 200, 459 + 60 * k, 400], fill=색, outline=(20, 20, 20), width=2)
        칠 = 색칠.읽기({'정면': g})
        L = 칠['칸-정면']
        자.assertEqual(len({L[300, 430], L[300, 490], L[300, 550]}), 3)
        자.assertEqual(L[300, 700], 0)
        b = 색칠.경계(칠, '정면')
        자.assertGreater(b[300, 458:463].max(), .9)
        자.assertLess(b[300, 430], .1)
        누 = np.full((512, 512), -1)
        누[100:200, 202:228] = 0
        누[100:200, 215:245] = 1
        r = {x['이름']: x['몫'] for x in 색칠.견주기(칠, {'정면': 누}, ['바른', '걸친'])}
        자.assertGreater(r['바른'], .95)
        자.assertLess(r['걸친'], .8)

    def test_경계도_따라간다(자):
        g = Image.new('RGB', (1024, 1024), (240, 180, 100))
        털 = np.ones((1024, 1024), bool)
        칸 = np.where(np.arange(1024)[None] < 500, 1, 2) * np.ones((1024, 1), int)
        d = 선.뽑기({'선': {'정면': {'골': [[504, 200], [505, 300], [504, 400]]}}}, {'정면': g}, {'정면': (털, 털)}, {'정면': 색칠.경계({'칸-정면': 칸}, '정면')})
        자.assertLess(d['선']['정면']['골'][30][0], 502.5)


class 다발시험(unittest.TestCase):
    def setUp(자):
        자.짓 = 다발.짓개(돕기.계획(), 돕기.선(), 돕기.받침(), 280)

    def test_갈림_위는_한_장이다(자):
        a, b = 자.짓.짓기('묶음')
        k = a['붙음'][1]
        자.assertGreater(k, 3)
        np.testing.assert_allclose(a['오른'][:k + 1], b['왼'][:k + 1], atol=1e-9)
        자.assertGreater(np.linalg.norm(a['오른'][-1] - b['왼'][-1]), .2)

    def test_나눔은_골에서_먼저_갈라진다(자):
        자.assertLess(자.짓.짓기('나눔')[0]['붙음'][1], 자.짓.짓기('묶음')[0]['붙음'][1])

    def test_첫판도_위는_한_장이고_아래만_갈라진다(자):
        a, b = 자.짓.짓기('덩어리')
        자.assertGreater(a['붙음'][1], 3)
        자.assertGreater(np.linalg.norm(a['오른'][-1] - b['왼'][-1]), .2)

    def test_끝들은_흐름을_이어받아_제_끝으로_간다(자):
        계 = 돕기.계획()
        계['덩어리'][0]['다발'] = [{'이름': '장', '왼': '가', '오른': '다', '끝들': [{'몫': [0, .5], '시작': .6, '끝': [470, 330, 340]}, {'몫': [.5, 1], '시작': .7, '끝': [540, 330, 330]}]}]
        a, b = 다발.짓개(계, 돕기.선(), 돕기.받침(), 280).짓기('묶음')
        자.assertEqual([a['이름'], b['이름']], ['장1', '장2'])
        np.testing.assert_allclose(a['왼'][-1], [(470 - 512) / 280, (330 - 512) / 280, 1 - 340 / 280], atol=1e-6)
        k = a['붙음'][1]
        np.testing.assert_allclose(a['오른'][:k + 1], b['왼'][:k + 1], atol=1e-9)

    def test_조개껍질은_가장자리를_두고_안쪽만_부푼다(자):
        계 = 돕기.계획()
        밋 = 짓기.짓기(다발.짓개(계, 돕기.선(), 돕기.받침(), 280).짓기('묶음'), 돕기.받침())
        계['덩어리'][0]['껍질'] = [{'다발': [d['이름'] for d in 계['덩어리'][0]['다발']], '볼록': 12}]
        리 = 다발.짓개(계, 돕기.선(), 돕기.받침(), 280).짓기('묶음')
        부 = 짓기.짓기(리, 돕기.받침())
        거 = [np.linalg.norm(a['격자'] - b['격자'], axis=-1) for a, b in zip(밋, 부)]
        자.assertLess(max(거[0][:, 0].max(), 거[1][:, -1].max()), .004)                    # 장의 바깥 가장자리
        자.assertLess(max(d[-1].max() for d in 거), .004)                                  # 끝점
        자.assertGreater(거[0].max() * 280, 6)
        k = 리[0]['붙음'][1]
        np.testing.assert_allclose(부[0]['격자'][:k, -1], 부[1]['격자'][:k, 0], atol=.004)      # 함께 쓰는 골은 벌어지지 않는다

    def test_조개껍질의_꼭대기를_올리면_위쪽이_더_부푼다(자):
        def 부푼데(**더):
            계 = 돕기.계획()
            이 = [d['이름'] for d in 계['덩어리'][0]['다발']]
            G = []
            for 볼 in (0, 12):
                계['덩어리'][0]['껍질'] = [{'다발': 이, '볼록': 볼, **더}]
                G.append(짓기.짓기(다발.짓개(계, 돕기.선(), 돕기.받침(), 280).짓기('묶음'), 돕기.받침())[0]['격자'])
            return np.linalg.norm(G[1] - G[0], axis=-1).max(1).argmax()
        자.assertLess(부푼데(꼭대기=.25), 부푼데())
        자.assertEqual(부푼데(꼭대기=.42), 부푼데())

    def test_조개껍질의_띄움은_갈라진_뒤에만_앞으로_든다(자):
        계 = 돕기.계획()
        이 = [d['이름'] for d in 계['덩어리'][0]['다발']]
        장 = 계['덩어리'][0]['껍질'] = [{'다발': 이, '볼록': 0}]
        밋 = 짓기.짓기(다발.짓개(계, 돕기.선(), 돕기.받침(), 280).짓기('묶음'), 돕기.받침())[0]['격자']
        장[0]['띄움'] = {이[0]: 3}
        m = 짓기.짓기(다발.짓개(계, 돕기.선(), 돕기.받침(), 280).짓기('묶음'), 돕기.받침())[0]
        차 = (m['격자'] - 밋) * 280
        k = m['붙음'][1]
        자.assertLess(np.abs(차[:k + 1]).max(), .01)                                        # 함께 쓰는 위쪽은 그대로
        자.assertAlmostEqual(-차[-1, 0, 1], 3, delta=.3)                                    # 끝까지 3px 앞으로
        자.assertLess(np.abs(차[..., 0]).max(), .6)                                         # 정면 자리는 그대로

    def test_머리카락은_두피_위에_놓이고_얼굴을_깎을_때만_날것이다(자):
        계, 받 = 돕기.계획(), 돕기.받침()
        선 = 돕기.선()
        속 = 돕기.받침()['머리']
        P = 속.얹기(np.array([[x, -.4, z] for x, z in zip(np.linspace(-.1, -.3, 160), np.linspace(.25, -.1, 160))]), np.full(160, -.03))
        Q = 다발.두피위로(P, 속, .014)
        자.assertGreater(속.띄움(Q).min(), .010)
        np.testing.assert_allclose(Q[:, [0, 2]], P[:, [0, 2]], atol=1e-9)                     # 앞머리는 정면의 자리를 지킨다
        자.assertLess(np.abs(np.diff(Q[:, 1] - P[:, 1], 2)).max(), .002)                       # 걸린 데만 튀어나오지 않는다
        덩 = 계['덩어리'][0]
        이 = 덩['다발'][0]['왼']
        날, 옮 = (다발.짓개(계, 선, 받, 280, 날것=t).가장자리(이, '머리', 덩) for t in (True, False))
        자.assertLessEqual((옮 - 날)[:, 1].max(), 1e-9)

    def test_끝을_주면_두_골이_그_점으로_모인다(자):
        계 = 돕기.계획()
        계['덩어리'][0]['다발'][0]['끝'] = [480, 330, 390]
        a = 다발.짓개(계, 돕기.선(), 돕기.받침(), 280).짓기('묶음')[0]
        np.testing.assert_allclose(a['왼'][-1], [(480 - 512) / 280, (330 - 512) / 280, 1 - 390 / 280], atol=1e-6)

    def test_결은_가운데만_파고_가장자리는_그대로다(자):
        계 = 돕기.계획()
        리 = 자.짓.짓기('묶음')
        새 = 결.넣기(리, 계, 280)
        자.assertTrue(any(o['높이'] < 0 for r in 새 for o in r['결']))
        자.assertEqual([r['결'] for r in 새], [r['결'] for r in 결.넣기(리, 계, 280)])
        전, 후 = 짓기.짓기([{**r, '결': [{**o, '높이': 0.} for o in r['결']]} for r in 새], 돕기.받침()), 짓기.짓기(새, 돕기.받침())
        d = np.linalg.norm(전[0]['격자'] - 후[0]['격자'], axis=-1)
        자.assertGreater(d.max(), .002)
        자.assertLess(d[:, [0, -1]].max(), 1e-3)
        계['덩어리'][0]['결'] = 0
        자.assertEqual(결.넣기(리, 계, 280)[0]['결'], [])

    def test_가운데선에서_거울_쪽과_한_봉우리로_맞닿는다(자):
        def 지은(**더):
            계 = 돕기.계획(거울=True, **더)
            계['덩어리'][0]['무리'] = '넘긴'
            계['덩어리'][0]['다발'] = [{'이름': '장', '왼': '가', '오른': '다'}]
            return {m['이름']: m for m in 짓기.짓기(다발.짓개(계, 돕기.선(), 돕기.받침(), 280).짓기('묶음'), 돕기.받침())}
        들 = 지은(가운데선='다')
        a, b = 들['장'], 들['장-거울']
        자.assertLess(np.abs(a['격자'][:-1, -1, 0]).max(), .002)                              # 가운데에 있다
        np.testing.assert_allclose(a['격자'][:-1, -1], b['격자'][:-1, 0], atol=.004)           # 벌어지지 않는다
        자.assertEqual((a['반쪽'], b['반쪽']), ([False, True], [True, False]))
        k, 뜬 = 10, 돕기.받침()['머리'].띄움(a['격자'])
        자.assertGreater(뜬[k, -1], 뜬[k, 0] + .003)                                           # 가운데가 골이 아니라 꼭대기다
        자.assertEqual(지은()['장']['반쪽'], [False, False])

    def test_끝은_한_점이고_거울은_뒤집힌다(자):
        짓 = 다발.짓개(돕기.계획(거울=True), 돕기.선(), 돕기.받침(), 280)
        a, b, c, d = 짓.짓기('묶음')
        np.testing.assert_allclose(a['왼'][-1], a['오른'][-1])
        np.testing.assert_allclose(c['왼'], a['오른'] * [-1, 1, 1])

    def test_붙은_점은_지은_뒤에도_같다(자):
        면 = 짓기.짓기(자.짓.짓기('묶음'), 돕기.받침())
        k = 면[0]['붙음'][1]
        np.testing.assert_allclose(면[0]['격자'][1:k, -1], 면[1]['격자'][1:k, 0], atol=.006)

    def test_머리끈_위로_솟은_꼬리는_옆_선을_따라_넘어간다(자):
        받 = {**돕기.받침(), '꼬리통-가': 받침.통면(받침.통표([[150, 660, 700, 490, 534], [300, 670, 760, 456, 568], [700, 680, 760, 466, 560]], 280))}
        선들 = {'선': {'옆': {'꼬': [[650, 200], [680, 155], [730, 180], [758, 300], [750, 700]]}, '뒤': {'꼬': [[500, 170], [488, 300], [500, 700]]}}}
        P = 다발.짓개(돕기.계획(), 선들, 받, 280).가장자리('꼬', '꼬리통-가', {'무리': '꼬리', '받침': '꼬리통-가'})
        꼭 = int(P[:, 2].argmax())
        자.assertGreater(P[꼭, 2] - P[0, 2], .14)                             # 뿌리에서 솟았다가
        자.assertGreater(P[-1, 1], P[0, 1] + .3)                              # 뒤로 넘어간다
        자.assertAlmostEqual(P[꼭, 0], 12 / 280, delta=.01)                   # 가로 자리는 뒤 선이 정한다

    def test_두피를_뚫지_않는다(자):
        for m in 짓기.짓기(자.짓.짓기('묶음'), 돕기.받침(), {'왼': np.full((30, 3), -.05), '오': np.full((30, 3), -.05)}):
            자.assertGreater(돕기.공(.5).띄움(m['격자']).min(), -.001)


class 위아래시험(unittest.TestCase):
    def 짓는(자, 높이):
        """가로로 겹친 두 띠. 을이 앞에 있다"""
        나 = [돕기.띠(-.15, .05, -.60, 이름='갑'), 돕기.띠(-.05, .15, -.61, 이름='을')]
        for m in 나:
            h = 높이.get(m['이름'])
            if h is not None:
                u = np.linspace(0, 2, 11)
                m['격자'][..., 1] -= np.array([np.interp(u, [0, 1, 2], q) for q in h])
        return 나

    def 풀(자, 관계):
        펼, 모 = 위아래.펼치기(관계, 자.짓는({}))
        자.assertEqual(모, [])
        return 펼, 위아래.풀기(자.짓는, 판(), 펼, {'갑': 20, '을': 20}, 돕기.공(.3))[1]

    def test_유저의_말대로_뒤집는다(자):
        말 = [{'위': '갑', '아래': '을', '구간': None, '보기': None, '누가': '유저'}]
        자.assertTrue(위아래.점검(자.짓는({}), 판(), 말))
        펼, 면 = 자.풀(말)
        자.assertEqual(위아래.점검(면, 판(), 펼), [])

    def test_위에서는_덮고_아래에서는_파고든다(자):
        말 = [{'위': '갑', '아래': '을', '구간': [0, 265], '누가': '유저'}, {'위': '을', '아래': '갑', '구간': [295, 1024], '누가': '유저'}]
        펼, 면 = 자.풀(말)
        자.assertEqual(위아래.점검(면, 판(), 펼), [])

    def test_유저가_AI보다_앞선다(자):
        펼, _ = 위아래.펼치기([{'위': '을', '아래': '갑', '누가': 'AI'}, {'위': '갑', '아래': '을', '누가': '유저'}], 자.짓는({}))
        자.assertEqual([r['누가'] for r in 펼], ['유저'])

    def test_유저가_일부만_말하면_나머지는_AI의_말이_남는다(자):
        펼, _ = 위아래.펼치기([{'위': '을', '아래': '갑', '구간': None, '누가': 'AI'}, {'위': '갑', '아래': '을', '구간': [280, 1024], '누가': '유저'}], 자.짓는({}))
        자.assertEqual([(r['위'], list(r['구간'])) for r in 펼], [('갑', [280, 1024]), ('을', [0, 280])])
        자.assertFalse(위아래.고리(펼))

    def test_고리를_찾는다(자):
        자.assertTrue(위아래.고리([{'위': a, '아래': b} for a, b in ('가나', '나다', '다가')]))
        자.assertFalse(위아래.고리([{'위': '가', '아래': '나', '구간': [0, 300]}, {'위': '나', '아래': '가', '구간': [305, 900]}]))

    def test_지금(자):
        r, = [r for r in 위아래.지금(자.짓는({}), 판()) if r['보기'] == '정면']
        자.assertEqual((r['갑'], r['을'], r['갑위']), ('갑', '을', 0))


class 재는시험(unittest.TestCase):
    선들 = {'선': {'정면': {'ㄱ': [[484, 196], [484, 280], [484, 364]], 'ㄴ': [[540, 196], [540, 280], [540, 364]]}}}

    def 띠(자, 넓이):
        m = 돕기.띠(-넓이 / 2, 넓이 / 2)
        return {**m, '선이름': ['ㄱ', 'ㄴ'], '끝열림': False}

    def test_두꺼운_가운데를_잡는다(자):
        자.assertEqual([r['판정'] for r in 폭.재기([자.띠(.2)], 자.선들, 280)], ['맞음'])
        줄 = 폭.재기([자.띠(.3)], 자.선들, 280)
        자.assertEqual([r['판정'] for r in 줄], ['두꺼움'])
        자.assertAlmostEqual(줄[0]['비'], 1.5, delta=.03)
        자.assertGreater(폭.벌점(줄), 0)

    def test_규칙(자):
        자.assertEqual(규칙.보기({**돕기.띠(-.1, .1, 끝=.05), '끝열림': False}, 280), [])
        자.assertIn('끝이 뾰족하지 않다', 규칙.보기({**돕기.띠(-.1, .1), '끝열림': False}, 280))
        끌 = 돕기.띠(-.1, .1)
        끌['격자'][-1] = 끌['격자'][-1].mean(0)                               # 마지막 한 줄에서만 모인 끝
        자.assertIn('끝이 끌처럼 뭉툭하다', 규칙.보기({**끌, '끝열림': False}, 280))

    def test_일치와_맞추기(자):
        털 = np.zeros((1024, 1024), bool)
        털[196:364, 490:546] = True                                         # 띠보다 6px 오른쪽에 있는 피규어
        칸 = {v: (털 if v == '정면' else np.zeros_like(털), np.ones_like(털) if v == '정면' else np.zeros_like(털)) for v in 기하.보기들}
        점 = lambda 표: 표['정면']

        def 짓는(이름, 옮):
            k = np.interp(np.linspace(0, 1, 20), [0, .3, .6, .85, 1], [0, *옮.get('정면', {}).get('ㄱ', [0, 0, 0]), 0]) / 280
            m = 돕기.띠(-.1, .1)
            m['격자'][..., 0] += k[:, None]
            return [m]
        옮, 앞, 뒤 = 맞추기.한바퀴(짓는, {'띠': [('정면', 'ㄱ')]}, 판(칸), 점, lambda 면: 0, lambda v, n, k: True, {})
        자.assertGreater(뒤, 앞 + .02)
        자.assertGreater(옮['정면']['ㄱ'][1], 0)
        옮, _, _ = 맞추기.한바퀴(짓는, {'띠': [('정면', 'ㄱ')]}, 판(칸), 점, lambda 면: 0, lambda v, n, k: False, {})
        자.assertEqual(옮['정면'], {})


class 얼굴시험(unittest.TestCase):
    def test_눌림은_정면을_바꾸지_않는다(자):
        머 = 돕기.공(.5)
        선 = 머.얹기(np.stack([np.full(40, .30), np.full(40, -.35), np.linspace(.2, -.05, 40)], 1), -.06)
        표 = 눌림.재기([선], 머)
        자.assertGreater(np.max(표['값']), .04)
        V = np.array([[.3, -.4, .05], [.23, -.3, -.31]])
        W = 눌림.옮기기(V, 표)
        np.testing.assert_allclose(W[:, [0, 2]], V[:, [0, 2]])
        자.assertGreater(W[0, 1], V[0, 1] + .03)
        자.assertAlmostEqual(W[1, 1], V[1, 1], places=3)                       # 눈은 그대로

    def test_옆선(자):
        g = Image.new('RGB', (1024, 1024), (200, 200, 200))
        ImageDraw.Draw(g).rectangle([360, 0, 700, 1023], fill=(240, 200, 180))
        깊 = np.full((1024, 1024), np.inf)
        깊[:, 363:] = 0
        값 = 얼굴.재기({'옆': 깊}, {'옆': g})
        자.assertEqual(값['옆선 차'], 3)


class 그림시험(unittest.TestCase):
    def test_부탁한_자리와_나눈_자리가_같다(자):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            길 = []
            for v in 기하.보기들:
                g = Image.new('RGB', (1024, 1024), (200, 200, 200))
                ImageDraw.Draw(g).rectangle([500, 268, 524, 292], fill=(200, 30, 30))
                길.append(os.path.join(d, v + '.png'))
                g.save(길[-1])
            부탁.모으기(길, os.path.join(d, '판.png'))
            a = np.asarray(그림.펴기(Image.open(os.path.join(d, '판.png')), 2, '긴')).astype(int)
            y, x = np.nonzero(a[..., 0] - a[..., 1] > 90)
            자.assertAlmostEqual(x.mean(), 512, delta=1.5)
            자.assertAlmostEqual(y.mean(), 280, delta=1.5)

    def test_받침은_귀와_어깨를_뺀다(자):
        D = 받침.방향들()
        자.assertEqual(D.shape[2], 3)
        t = 받침.통표([[200, 600, 700, 640, 720], [400, 620, 700, 650, 730]], 280)
        자.assertAlmostEqual(t[0, 4], 50 / 280)

    def test_견줌은_파일을_만든다(자):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            견줌.나란히([('ㄱ', {'정면': Image.new('RGB', (1024, 1024))})], os.path.join(d, 'a.jpg'))
            자.assertTrue(os.path.getsize(os.path.join(d, 'a.jpg')))


class 화면시험(unittest.TestCase):
    def test_받은_말이_관계가_된다(자):
        옛 = [{'위': '가', '아래': '나', '구간': None, '누가': '유저'}, {'위': '나', '아래': '다', '구간': None, '누가': 'AI'}]
        새 = 화면.합치기({'위아래': [{'위': '나', '아래': '가', '구간': [400.4, 300], '말': '여기서부터'}]}, 옛)
        자.assertEqual([(r['위'], r['구간']) for r in 새], [('나', None), ('나', [300, 400])])

    def test_이_컴퓨터에서만_주고받는다(자):
        받은, 주소 = [], []
        줄 = threading.Thread(target=lambda: 화면.열기('<b>글</b>', 받은.append, 띄우기=False, 알림=lambda *a: 주소.append(a[1])), daemon=True)
        줄.start()
        while not 주소:
            줄.join(.02)
        자.assertIn('127.0.0.1', 주소[0])
        자.assertIn('글', urllib.request.urlopen(주소[0]).read().decode('utf-8'))
        with 자.assertRaises(urllib.error.HTTPError):
            urllib.request.urlopen(urllib.request.Request(주소[0], b'{}', {'Origin': 'http://example.com'}))
        urllib.request.urlopen(주소[0], '{"위아래": [], "다했음": true}'.encode('utf-8')).read()
        줄.join(5)
        자.assertFalse(줄.is_alive())
        자.assertEqual(len(받은), 1)


if __name__ == '__main__':
    unittest.main()
