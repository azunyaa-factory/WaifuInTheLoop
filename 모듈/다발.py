"""뽑은 선과 다발표를 3D 리본으로 바꾼다. 리본 = 줄마다 왼쪽 끝과 오른쪽 끝. Blender 없이 돈다

자리는 정면(뒤)의 선이, 깊이는 이름이 같은 옆 선이 정한다. 짝이 없는 선만 받침 면에서 깊이를 얻는다
한 덩어리의 다발은 갈림보다 위에서 가장자리의 점을 함께 쓴다(넓은 면 한 장). 갈림 밑에서 저마다 제 끝으로 간다
판형: '덩어리' = 갈라지지 않은 넓은 면, '나눔' = 골이 시작하는 데부터 가른다, '묶음' = 틈이 정말 보이는 데부터 가르고 그 위의 골은 얕은 홈으로 둔다

다발.json의 덩어리 한 칸
  이름, 무리(앞머리|옆머리|넘긴|꼬리), 받침(머리|덩어리|꼬리통-..), 곁가닥(참이면 덩어리판에서 뺀다), 띄움, 볼록(폭에 대한 비), 거울(반대쪽에도 하나 더)
  다발: 왼쪽부터 [{"이름", "왼": 선이름, "오른": 선이름, "골": y, "갈림": y 또는 null, "속골": [[자리 0~1, 부터 y], ...],
        "숨김": [왼쪽 px, 오른쪽 px](이웃 밑으로 더 들어간 폭), "뿌리뾰족": 0~1(꼬리에서 솟아나는 가닥), "끝들": 넓은 한 장의 아래를 가른다(가지),
        "끝": [정면 x, 옆 x 또는 null, y] 조개껍질처럼 짓는 앞머리. 왼과 오른은 가르마에서 퍼지는 골이고 골짜기(갈림)에서 끝난다. 거기서 이 끝으로 모인다}]
  껍질: [{"다발": [이름, ...], "볼록": px, "띄움": {이름: px}, "꼭대기": .42}] 이웃한 다발 몇을 조개껍질 한 장으로 묶어 그 장의 안쪽만 부풀린다. 장의 바깥 가장자리와 끝점은 그대로다
        띄움은 갈라진 뒤에 위로 올 다발을 끝까지 고르게 앞으로 든다. 2~3px이면 된다. 옆모습에서 맨 앞에 늘어지는 가닥은 10px 넘게 들고, 든 만큼 끝점의 옆 x를 뒤로 적는다
        꼭대기는 가장 부푸는 높이다. 0이 뿌리, 1이 끝. 옆에서 앞머리가 아래쪽에서 뾰족하게 나오면 .3쯤으로 올린다
  가운데선: 선이름. 거울로 짓는 덩어리에서 얼굴 한가운데를 지나는 선. 두 쪽이 그 선에서 맞닿아 한 봉우리로 이어진다. 안 적으면 거기가 골이 된다
  결: 0~2, 안 적으면 1. 면에 새기는 봉우리의 세기. 윤곽이 올록볼록하면 .3쯤으로 낮춘다
  뿌리눌림: {선이름: px, "기본": px} 뿌리를 두피 쪽으로 누른다. 다른 다발 밑에서 시작하는 데와 가르마에 쓴다
     골과 갈림은 오른쪽 이웃과의 경계다. 갈림이 null이면 끝까지 붙어 있다
"""
import copy

import numpy as np
from scipy import ndimage as nd

from 공통 import 기하

줄수, 촘 = 30, 160
뜸 = {'앞머리': .014, '옆머리': .012}                                         # 두피에서 적어도 이만큼


class 깊이표:
    """짝이 있는 선에서 배운 앞쪽 겉면. 덩어리 면에서 얼마나 들고 나는지를 고르게 이어 준다"""

    def __init__(자, 짝점, 덩어리):
        자.덩 = 덩어리
        자.P = np.array(짝점, float).reshape(-1, 3)
        if len(자.P):
            바 = 자._바탕(자.P[:, 0], 자.P[:, 2])
            K = 자._핵(자.P[:, [0, 2]], 자.P[:, [0, 2]])
            자.w = np.linalg.solve(K + .02 * np.eye(len(K)), 자.P[:, 1] - 바)

    @staticmethod
    def _핵(A, B):
        d = (A[:, None] - B[None]) / [.10, .16]
        return np.exp(-.5 * (d ** 2).sum(2))

    def _바탕(자, x, z):
        return 자.덩.만나기(np.stack([x, 0 * x, z], -1), 1, -1)[:, 1]

    def __call__(자, x, z):
        x, z = np.asarray(x, float), np.asarray(z, float)
        y = 자._바탕(x, z)
        if len(자.P):
            y = y + 자._핵(np.stack([np.abs(x), z], 1), 자.P[:, [0, 2]]) @ 자.w
        return y


def _높이로(선, z, 배율):
    """그 높이에서 선의 가로 자리. 선이 없는 높이는 nan"""
    q = np.array(선, float)
    zz = 1 - q[:, 1] / 배율
    o = np.argsort(zz)
    v = np.interp(z, zz[o], q[o, 0])
    return np.where((z < zz.min() - .004) | (z > zz.max() + .004), np.nan, v)


def _옆깊이(선, z, 배율):
    """가르마에서 올라갔다가 넘어가 내려오는 가장자리는 오르는 쪽과 내리는 쪽을 따로 짝짓는다"""
    q = np.array(선, float)
    꼭, 내 = int(q[:, 1].argmin()), int(np.argmax(z))
    if 꼭 < 3 or 내 < 3:
        return _높이로(선, z, 배율)
    오, 뒤 = _높이로(q[:꼭 + 1], z, 배율), _높이로(q[꼭:], z, 배율)
    return np.where(np.arange(len(z)) <= 내, 오, 뒤)


def _솟음(선):
    """뿌리보다 몇 px 위로 올라갔다가 내려오나"""
    y = np.array(선, float)[:, 1]
    return float(y[0] - y.min())


def 두피위로(P, 두피, 여유, 앞만=True):
    """그림의 머리는 우리 두상과 달라서 관자놀이의 깊이가 두피 속으로 들어간다. 걸린 데만 밀지 않고 가닥 전체를 완만하게 옮긴다
    앞머리는 앞으로만(정면의 자리를 지킨다), 옆머리는 두피의 바깥쪽으로(앞으로만 옮기면 옆에서 눈을 가린다)"""
    곳 = (np.linalg.norm(P, axis=1) < .75) & (P[:, 2] > -.45) & (P[:, 1] < .05)
    모, 길 = np.zeros(len(P)), 기하.단위(np.array([0, -1., 0]) + (0 if 앞만 else 1) * 두피.밖(P))
    for _ in range(4):                                                      # 점마다 얼마나 앞으로 가야 하는지부터 구하고, 퍼뜨리는 것은 한 번만 한다
        Q = P + 모[:, None] * 길
        모 = 모 + np.where(곳, np.maximum(여유 - 두피.띄움(Q), 0), 0) / np.maximum((두피.밖(Q) * 길).sum(1), .45)
    if len(P) > 1 and 모.max() > 1e-4:
        폭 = len(P) // 8
        모 = nd.gaussian_filter1d(nd.maximum_filter1d(모, 폭, mode='nearest'), 폭 / 2, mode='nearest')
    return P + 모[:, None] * 길


def 옮긴선(선, 옮김):
    """맞추기가 찾은 옮김. 선의 .3, .6, .85 자리에서 가로로 몇 px. 뿌리와 끝은 끝값을 줄여 따라간다"""
    if not 옮김:
        return 선
    q = np.array(선, float)
    s = 기하.길이표(q)
    q[:, 0] += np.interp(s, [0, .3, .6, .85, 1], [0, *옮김[:3], 옮김[3] if len(옮김) > 3 else 옮김[2]])
    return q


class 짓개:
    def __init__(자, 계획, 선, 받침, 배율, 맞춤=None, 날것=False):
        자.날것 = 날것                                                          # 얼굴을 깎을 때는 두피 위로 옮기지 않은 선을 쓴다. 옮기면 깎을 데가 없어진다
        자.계획, 자.받침, 자.배율 = 계획, 받침, 배율
        자.선 = {v: {n: 옮긴선(p, ((맞춤 or {}).get('옮김', {}).get(v, {})).get(n)) for n, p in 들.items()} for v, 들 in 선['선'].items()}
        딴 = {d[k] for 덩 in 계획['덩어리'] if 덩.get('받침', '머리') != '머리' for d in 덩['다발'] for k in ('왼', '오른')}
        짝 = []
        for n, p in 자.선.get('정면', {}).items():
            if n not in 딴 and n in 자.선.get('옆', {}):                          # 다발에 안 쓴 선도 깊이를 알려 주면 배운다
                q = 기하.고르게(p, 14)
                z = 1 - q[:, 1] / 배율
                y = (_높이로(자.선['옆'][n], z, 배율) - 512) / 배율
                m = np.isfinite(y)
                짝 += [[abs(a), b, c] for a, b, c in zip((q[m, 0] - 512) / 배율, y[m], z[m])]
        for y, x in 계획.get('앞윤곽', []):                                   # 옆 그림의 맨 앞 윤곽 = 정면 가운데의 깊이
            짝 += [[0., (x - 512) / 배율, 1 - y / 배율], [.05, (x - 512) / 배율 + .012, 1 - y / 배율]]
        자.깊이 = 깊이표(짝, 받침['덩어리'])
        자.둔 = {}

    def 매듭(자, 이름):
        """머리끈의 자리와 축"""
        m = 자.계획['묶음'][이름]
        x, y, z = (m['자리'][0] - 512) / 자.배율, (m['자리'][1] - 512) / 자.배율, 1 - m['자리'][2] / 자.배율
        a, b = np.radians(m['기운']), np.radians(m['벌린'])
        축 = np.array([np.sin(b) * np.cos(a), np.cos(b) * np.cos(a), np.sin(a)])
        옆 = np.array([np.cos(b), -np.sin(b), 0.])
        return np.array([x, y, z]), 축, 옆 * m.get('납작', 1.), np.cross(옆, 축), m['굵기'] / 자.배율

    def 고리점(자, 이름, 도):
        """머리끈 위의 자리. 0 위, 90 앞, 180 아래, 270 뒤"""
        c, 축, 옆, 위, r = 자.매듭(이름)
        a = np.radians(도)
        return c + r * (옆 * np.sin(a) + 위 * np.cos(a))

    def 가장자리(자, 이름, 받침이름, 칸):
        """선 하나를 3D로. 뿌리에서 끝까지 촘 개"""
        열쇠 = (이름, 받침이름, 칸.get('무리'))
        if 열쇠 in 자.둔:
            return 자.둔[열쇠]
        면, 배 = 자.받침[받침이름], 자.배율
        있 = {v: 자.선[v][이름] for v in ('정면', '뒤', '옆') if 이름 in 자.선.get(v, {})}
        if not 있:
            raise KeyError(f'선.json에 "{이름}"이 없다. 점.json에 적고 선을 다시 뽑는다')
        가로 = next((v for v in ('정면', '뒤') if v in 있), None)
        if 가로 and 칸.get('무리') == '꼬리' and '옆' in 있 and _솟음(있['옆']) > 20:
            q = 기하.고르게(있['옆'], 촘)                                       # 머리끈 위로 크게 솟았다 넘어가는 꼬리는 뒤에서 보면 제 길로 되돌아온다. 옆 선이 길을, 뒤 선이 가로 자리를 정한다
            z, k = 1 - q[:, 1] / 배, np.arange(촘)
            x = (_높이로(있[가로], z, 배) - 512) / 배 * (1 if 가로 == '정면' else -1)
            m = np.isfinite(x)
            P = np.stack([np.interp(k, k[m], x[m]), (q[:, 0] - 512) / 배, z], 1)
        elif 가로:
            q = 기하.고르게(있[가로], 촘)
            x, z = (q[:, 0] - 512) / 배 * (1 if 가로 == '정면' else -1), 1 - q[:, 1] / 배
            if 가로 == '정면' and 칸.get('받침', '머리') == '머리':
                y0 = 자.깊이(x, z)
            else:
                부호 = -1 if 가로 == '정면' else 1
                y0 = 면.만나기(np.stack([x, 0 * x, z], 1), 1, 부호)[:, 1]
            if '옆' in 있 and 칸.get('무리') != '앞머리':                       # 앞머리는 앞쪽 겉면 한 장에 얹혀야 매끈하다. 옆 선은 그 겉면을 배우는 데 쓰였다
                y = (_옆깊이(있['옆'], z, 배) - 512) / 배
                m = np.isfinite(y)
                if m.any():                                                 # 옆에서 안 보이는 높이는 받침의 깊이로 이어 간다
                    k = np.arange(촘)
                    y = np.interp(k, k[m], (y - y0)[m]) + y0
                    y0 = y
            P = np.stack([x, y0, z], 1)
        else:
            q = 기하.고르게(있['옆'], 촘)
            P = 면.만나기(np.stack([0 * q[:, 0], (q[:, 0] - 512) / 배, 1 - q[:, 1] / 배], 1), 0, 1)
        if 이름 == 칸.get('가운데선'):                                       # 거울 쪽과 맞닿는 선은 한가운데에 있어야 벌어지지 않는다
            P[:, 0] = 0
        if not 자.날것 and 칸.get('받침', '머리') == '머리' and 칸.get('무리') in 뜸 and 가로 == '정면':
            P = 두피위로(P, 자.받침['머리'], 뜸[칸['무리']], 칸['무리'] == '앞머리')
        d = 자.계획.get('고리', {}).get(이름)
        if d:                                                               # 머리끈에서 끝나거나(끝) 시작하는(뿌리) 선
            묶, 도, 어디 = d
            g = 자.고리점(묶, 도)
            남 = 기하.고르게(P, 40)
            P = np.vstack([남, g]) if 어디 == '끝' else np.vstack([g, 남])
            P = 기하.고르게(P, 60)
            for _ in range(6):                                              # 이은 자리의 꺾임을 편다. 두 끝은 그대로
                P[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4
            P = 기하.고르게(P, 촘)
        자.둔[열쇠] = P
        return P

    def 짓기(자, 판형):
        나 = []
        for 덩 in 자.계획['덩어리']:
            들 = 자.덩어리(덩, 판형)
            나 += 들
            if 덩.get('거울'):
                나 += [거울(r) for r in 들]
        for i, r in enumerate(나):
            r['순번'] = i
        return 나

    def 덩어리(자, 덩, 판형):
        if 판형 == '덩어리' and 덩.get('곁가닥'):                               # 큰 면만으로 모양이 서는지 먼저 본다
            return []
        받 = 덩.get('받침', '머리')
        들 = []
        for d in 덩['다발']:
            A, B = 자.가장자리(d['왼'], 받, 덩), 자.가장자리(d['오른'], 받, 덩)
            A, B = A.copy(), B.copy()
            if d.get('끝'):
                A, B = 자.끝으로(A, B, d['끝'])
            옆 = 기하.단위(B - A + 1e-9)
            늘 = 기하.부드(np.linspace(0, 1, 촘), .1, .35)[:, None] * (1 - 기하.부드(np.linspace(0, 1, 촘), .7, 1))[:, None] / 자.배율
            숨 = d.get('숨김', [0, 0])                                       # 이웃 밑으로 더 들어간 폭(px). 틈으로 살이 비치지 않는다
            A, B = A - 옆 * 늘 * 숨[0], B + 옆 * 늘 * 숨[1]
            if d.get('뿌리뾰족'):                                            # 덩어리에서 솟아나는 가닥은 뿌리도 한 점이다
                중, 열 = (A + B) / 2, 기하.부드(np.linspace(0, 1, 촘), 0, d['뿌리뾰족'])[:, None]
                A, B = 중 + (A - 중) * 열, 중 + (B - 중) * 열
            들.append({**d, 'A': A, 'B': B})
        들 = [s for d in 들 for s in 가지(d, 자.배율)]
        if 판형 == '나눔':
            들 = [s for d in 들 for s in 속나누기(d, 자.배율)]
        n, R = len(들), 덩.get('줄수', 줄수)
        K, 골줄 = [0] * (n + 1), [None] * (n + 1)
        길 = [{k: 기하.길이표(d[k]) for k in 'AB'} for d in 들]
        for j in range(n - 1):                                              # 이웃과 함께 쓰는 위쪽
            a, b = 들[j], 들[j + 1]
            골, 갈 = a.get('골'), a.get('갈림')
            갈y = 갈 if 판형 != '나눔' or 골 is None else 골
            fa, fb = (_자리(P, 갈y, 자.배율) if 갈y is not None else 1. for P in (a['B'], b['A']))
            if fa <= .03:
                continue
            K[j + 1] = int(np.clip(round(R * (fa + fb) / 2), 1, R - 1)) if 갈y is not None else R - 1
            u = np.linspace(0, 1, 촘)
            P, Q = (_뜨기(e, u * f) for e, f in ((a['B'], fa), (b['A'], fb)))
            중 = (P + Q) / 2
            for d, k, f in ((a, 'B', fa), (b, 'A', fb)):
                s = 기하.길이표(d[k])
                위 = np.stack([np.interp(np.minimum(s / f, 1), 기하.길이표(중), 중[:, c]) for c in range(3)], 1)
                어 = _뜨기(d[k], np.array([f]))[0] - 중[-1]
                d[k] = np.where((s <= f)[:, None], 위, d[k] - 어 * (1 - 기하.부드(s, f, min(f + .3, 1.001)))[:, None])
            들[j]['fB'], 들[j + 1]['fA'] = fa, fb
            들[j]['함께B'] = 들[j + 1]['함께A'] = 중
            if 골 is not None:
                골줄[j + 1] = int(np.clip(round(R * _자리(a['B'], 골, 자.배율)), 0, R - 1))
        r = np.arange(R) / (R - 1)
        껍 = {}
        for 장 in 덩.get('껍질', []):
            속 = [d for d in 들 if d['이름'] in 장['다발'] or d['이름'].rstrip('0123456789') in 장['다발']]
            위, 밑 = max(d['A'][0][2] for d in 속), min(d['A'][-1][2] for d in 속)
            for i, d in enumerate(속):
                껍[d['이름']] = [장['볼록'] / 자.배율, i / len(속), (i + 1) / len(속), 위, 밑, 장.get('띄움', {}).get(d['이름'], 0) / 자.배율, np.log(.5) / np.log(장.get('꼭대기', .42))]
        나 = []
        for i, d in enumerate(들):
            줄 = {}
            for k, j in (('A', i), ('B', i + 1)):
                f, kk = d.get('f' + k), K[j]
                if f is None or not kk:
                    q = r
                else:                                                       # 갈림까지는 이웃과 같은 줄, 그 밑은 제 끝까지
                    m = np.arange(R)
                    q = np.where(m <= kk, f * m / kk, f + (1 - f) * (m - kk) / max(R - 1 - kk, 1))
                줄[k] = _뜨기(d[k], q)
                if f is not None and kk:                                    # 함께 쓰는 줄은 두 다발이 똑같은 점이다
                    줄[k][:kk + 1] = _뜨기(d['함께' + k], np.arange(kk + 1) / kk)
            A, B = 줄['A'], 줄['B']
            if not (덩.get('무리') == '넘긴' or d.get('끝열림')):
                끝 = (A[-1] + B[-1]) / 2
                A[-1] = B[-1] = 끝
                자.고른폭(A, B, K[i], K[i + 1])
            w = np.linalg.norm(B - A, axis=1)
            홈 = [] if 판형 == '나눔' else [[u, float(np.clip(_자리((A + B) / 2, y0, 자.배율), 0, 1)), .92 if d.get('갈림') is not None else .8] for u, y0 in d.get('속골', [])]
            나.append({'이름': d['이름'], '덩어리': 덩['이름'], '무리': 덩['무리'], '받침': 받, '왼': A, '오른': B, '폭': w,
                      '붙음': [K[i], K[i + 1]], '이웃': [들[i - 1]['이름'] if K[i] else '', 들[i + 1]['이름'] if K[i + 1] else ''], '골줄': [골줄[i], 골줄[i + 1]], '띄움': float(d.get('띄움', 덩.get('띄움', .02))),
                      '볼록': float(d.get('볼록', 덩.get('볼록', .16))), '밀착': float(덩.get('밀착', 0 if 받 == '머리' else 1)), '풀림': 덩.get('풀림'), '솟음': bool(d.get('뿌리뾰족')),
                      '뿌리눌림': [덩.get('뿌리눌림', {}).get(d[k], 덩.get('뿌리눌림', {}).get('기본', 0)) / 자.배율 for k in ('왼', '오른')],
                      '껍질': 껍.get(d['이름']), '반쪽': [d[k] == 덩.get('가운데선') for k in ('왼', '오른')],
                      '덩어리볼록': float(덩.get('덩어리볼록', 0)), '자리': [i / n, (i + 1) / n], '홈': 홈, '선이름': [d['왼'], d['오른']], '숨김': d.get('숨김', [0, 0]), '거울': False, '끝열림': bool(d.get('끝열림') or 덩.get('무리') == '넘긴')})
        return 나

    def 끝으로(자, A, B, 끝):
        """골짜기에서 끝난 두 골을 다발의 끝점까지 매끈하게 잇는다. 이웃과는 골을 함께 쓰므로 위쪽은 이어진 한 장이다"""
        x, y옆, y = 끝
        x, z = (x - 512) / 자.배율, 1 - y / 자.배율
        점 = np.array([x, (y옆 - 512) / 자.배율 if y옆 is not None else float(자.깊이(np.array([x]), np.array([z]))[0]), z])
        점 = 두피위로(점[None], 자.받침['머리'], 뜸['앞머리'])[0]
        흐 = 기하.단위(점 - (A[-1] + B[-1]) / 2)
        나 = []
        for P in (A, B):
            남 = np.linalg.norm(점 - P[-1])
            s = np.linspace(0, 1, 60)[1:, None]
            처 = 기하.단위(P[-1] - P[-12]) * 남 * .35                          # 골의 방향으로 오래 끌면 끝이 부푼다. 골짜기에서 곧 끝으로 향한다
            q = (2 * s ** 3 - 3 * s ** 2 + 1) * P[-1] + (s ** 3 - 2 * s ** 2 + s) * 처 + (3 * s ** 2 - 2 * s ** 3) * 점 + (s ** 3 - s ** 2) * 흐 * 남
            나.append(기하.고르게(np.vstack([P, q]), 촘))
        return 나

    def 고른폭(자, A, B, ka, kb):
        """갈라진 뒤의 폭은 한 번 늘었다가 한 번 줄고, 끝으로 갈수록 가늘어진다. 함께 쓰는 줄은 건드리지 않는다"""
        w = np.linalg.norm(B - A, axis=1)
        v = 기하.한봉우리(w)
        k0 = max(ka, kb)
        남 = 1 - 기하.길이표((A + B) / 2)                                     # 끝에서 끌처럼 잘리지 않게 마지막 길이에서 고르게 가늘어진다
        끝길 = max(min(.40, 남[k0] * .95), 1e-6)                                          # 늦게 줄이면 나뭇잎처럼 뭉툭하다. 갈라진 데서부터 천천히 가늘어진다
        v = np.minimum(v, np.interp(-끝길, -남, v) * (np.minimum(남 / 끝길, 1)) ** .95 + np.where(남 > 끝길, 9., 0))
        몫 = 기하.부드(np.arange(len(w)), k0, k0 + 5) if k0 else np.ones(len(w))
        새 = w + (v - w) * 몫
        c, h = (A + B) / 2, (B - A) / 2 * (새 / np.maximum(w, 1e-9))[:, None]
        m = np.arange(len(w)) > k0 if k0 else np.ones(len(w), bool)
        A[m], B[m] = (c - h)[m], (c + h)[m]


def _뜨기(P, q):
    s = 기하.길이표(P)
    return np.stack([np.interp(q, s, P[:, k]) for k in range(P.shape[1])], 1)


def _자리(P, y, 배율):
    """그림의 높이 y에 처음 닿는 데까지의 길이, 0~1"""
    z = 1 - y / 배율
    밑 = np.nonzero(P[:, 2] <= z)[0]
    return float(기하.길이표(P)[밑[0]]) if len(밑) else 1.


def 가지(d, 배율):
    """넓은 한 장의 아래쪽만 여러 끝으로 가른다. 끝들: [{"몫": [u0, u1], "시작": 0~1, "끝": [정면 x, 옆 x, y], "빠짐": 1~3}]
    가지는 갈라지기 전의 흐름을 그대로 이어받아 나온 뒤에 제 끝으로 간다. 갈라지는 데와 끝이 저마다 달라야 빗살처럼 보이지 않는다"""
    들 = d.get('끝들')
    if not 들:
        return [d]
    u, 나 = np.linspace(0, 1, len(d['A'])), []
    for i, 가 in enumerate(들):
        a, b = 가['몫']
        A, B = d['A'] * (1 - a) + d['B'] * a, d['A'] * (1 - b) + d['B'] * b
        k = int(np.clip(round(가['시작'] * (len(u) - 1)), 4, len(u) - 5))
        c = (A + B) / 2
        x, y옆, y = 가['끝']
        끝 = np.array([(x - 512) / 배율, (y옆 - 512) / 배율, 1 - y / 배율])
        남 = np.linalg.norm(끝 - c[k])
        처 = 기하.단위(c[k] - c[k - 4]) * 남
        막 = 기하.단위(np.array(가.get('방향', (끝 - c[k]) / 남), float)) * 남
        m = int(np.clip(round(len(u) * 남 / (남 + np.linalg.norm(np.diff(c[:k + 1], axis=0), axis=1).sum())), 20, len(u) - 20))
        s = np.linspace(0, 1, m + 1)[1:, None]
        q = (2 * s ** 3 - 3 * s ** 2 + 1) * c[k] + (s ** 3 - 2 * s ** 2 + s) * 처 + (3 * s ** 2 - 2 * s ** 3) * 끝 + (s ** 3 - s ** 2) * 막
        결 = 기하.단위(np.gradient(q, axis=0))
        h = np.repeat((B[k] - A[k])[None] / 2, len(q), 0)
        h = h - (h * 결).sum(1, keepdims=True) * 결 * s                        # 휘면서 폭의 방향도 흐름을 따라 돈다
        h = h * (1 - s ** 가.get('빠짐', 1.8))
        A, B = (np.vstack([기하.고르게(P[:k + 1], len(u) - m), q + 쪽 * h]) for P, 쪽 in ((A, -1), (B, 1)))
        이음 = float((1 - d['A'][k][2] * (1 - b) - d['B'][k][2] * b) * 배율) if i < len(들) - 1 else None
        나.append({**copy.copy(d), '이름': f"{d['이름']}{i + 1}", 'A': A, 'B': B, '끝들': None, '골': 이음 - 30 if 이음 else d.get('골'), '갈림': 이음 if 이음 else d.get('갈림')})
    return 나


def 속나누기(d, 배율):
    """다발 하나를 속골을 따라 더 가늘게 가른다. 가장 넓은 것이 끝까지 가고 나머지는 조금 먼저 끝난다"""
    골 = sorted(d.get('속골', []))
    if not 골:
        return [d]
    자리 = [0, *(g[0] for g in 골), 1]
    큰 = int(np.argmax(np.diff(자리)))
    나, u = [], np.linspace(0, 1, len(d['A']))
    for i, (a, b) in enumerate(zip(자리, 자리[1:])):
        A, B = d['A'] * (1 - a) + d['B'] * a, d['A'] * (1 - b) + d['B'] * b
        if i != 큰:
            L = .90 - .05 * (abs(i - 큰) - 1)
            A, B = _뜨기(A, u * L), _뜨기(B, u * L)
        c = (A + B) / 2
        h = (B - A) / 2 * (1 - 기하.부드(u, .55, 1) ** 1.2)[:, None]
        나.append({**copy.copy(d), '이름': f"{d['이름']}{i + 1}", 'A': c - h, 'B': c + h, '속골': [],
                  '골': 골[i][1] if i < len(골) else d.get('골'), '갈림': 골[i][1] if i < len(골) else d.get('갈림')})
    return 나


def 거울(r):
    """캐릭터의 오른쪽으로 옮긴다. 이름 끝에 -거울"""
    뒤 = lambda P: P * [-1, 1, 1]
    받 = r['받침'] + '-거울' if r['받침'].startswith('꼬리통') else r['받침']
    return {**r, '이름': r['이름'] + '-거울', '덩어리': r['덩어리'] + '-거울', '받침': 받, '왼': 뒤(r['오른']), '오른': 뒤(r['왼']), '붙음': r['붙음'][::-1], '이웃': [n and n + '-거울' for n in r['이웃'][::-1]], '골줄': r['골줄'][::-1],
            '자리': [1 - r['자리'][1], 1 - r['자리'][0]], '반쪽': r['반쪽'][::-1], '껍질': r['껍질'] and [r['껍질'][0], 1 - r['껍질'][2], 1 - r['껍질'][1], *r['껍질'][3:]], '홈': [[1 - u, a, b] for u, a, b in r['홈']], '선이름': r['선이름'][::-1], '숨김': r['숨김'][::-1], '뿌리눌림': r['뿌리눌림'][::-1], '거울': True}
