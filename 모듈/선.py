"""피규어의 골과 색칠의 경계를 따라 다발의 가장자리 선을 뽑는다. Blender 없이 돈다

받는 것: 점.json {"선": {보기: {선이름: [[x, y], ...]}}}. 뿌리에서 끝까지 대충 찍는다
내는 것: 선.json {"선": {보기: {선이름: [[x, y] 60개]}}, "물결": 꼬리의 펴지 않은 선, "벗어남": ...}. 진한 골로 옮긴 뒤 C나 S 하나로 편 선이다
이름이 같은 정면 선과 옆 선은 한 가장자리다. 정면이 자리를, 옆이 깊이를 정한다
"넘김": {"이름의 앞 글자": [y, ...]} 머리끈을 넘어 늘어지는 긴 꼬리는 그 높이들에서 나눠 저마다 C나 S 하나로 편다
이름 끝에 *를 붙이면 골이 안 보이는 데(가려진 데)라 찍은 점 그대로 편다. 다른 파일에서는 * 없이 부른다
"""
import colorsys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

from 공통 import 기하


def 골(그림, 털):
    """어두운 줄과 가장자리의 세기, 0~1"""
    A = np.asarray(그림, float)
    밝 = A @ [.25, .5, .25]
    무 = nd.gaussian_filter(털.astype(float), 6) + 1e-6
    속 = np.where(털, 밝, nd.gaussian_filter(밝 * 털, 6) / 무)
    줄 = np.zeros(털.shape)
    for s in (1.2, 1.8, 2.6):
        yy, xx, xy = (nd.gaussian_filter(속, s, order=o) * s * s for o in ((2, 0), (0, 2), (1, 1)))
        줄 = np.maximum(줄, (xx + yy) / 2 + np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2))
    턱 = np.max([nd.gaussian_gradient_magnitude(A[..., k], 1.2) for k in range(3)], 0)
    곁 = nd.binary_dilation(털, iterations=3)
    고 = lambda v: np.clip(v / (np.percentile(v[털], 97) + 1e-6), 0, 1)
    return np.maximum(고(줄), .8 * 고(턱)) * 곁


def _매끈(V, 폭):
    """두 끝을 지키며 폭(칸)보다 잔 떨림을 없앤다"""
    끝 = V[:1] + (V[-1:] - V[:1]) * np.linspace(0, 1, len(V)).reshape(-1, *[1] * (V.ndim - 1))
    return 끝 + nd.gaussian_filter1d(np.concatenate([-(V - 끝)[::-1], V - 끝, -(V - 끝)[::-1]]), 폭, axis=0)[len(V):2 * len(V)]


def 골로옮기기(P, 세, 살=7, 물결=False):
    """점을 이은 줄에서 옆으로 살 px 안의 가장 진한 골을, 갑자기 건너뛰지 않게 고른다. 물결: 찍은 굽이를 펴지 않는다"""
    n = max(int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / 3), 8)
    Q = _매끈(기하.고르게(P, n), 5) if 물결 else 기하.한곡선(P, n)[0] if len(P) > 2 else 기하.고르게(P, n)
    d = 기하.단위(np.gradient(Q, axis=0))
    옆 = np.stack([-d[:, 1], d[:, 0]], 1)
    칸 = np.arange(-살, 살 + 1)
    자 = Q[:, None] + 옆[:, None] * 칸[None, :, None]
    값 = nd.map_coordinates(세, [자[..., 1], 자[..., 0]], order=1)
    드 = (1 - 값) ** 2 + .25 * (칸 / 살)[None] ** 2
    넘 = .06 * (칸[:, None] - 칸[None]) ** 2
    합, 온 = 드[0].copy(), []
    for k in range(1, n):
        a = 합[None] + 넘
        온.append(a.argmin(1))
        합 = a.min(1) + 드[k]
    j = [int(합.argmin())]
    for b in 온[::-1]:
        j.append(int(b[j[-1]]))
    j = np.array(j[::-1])
    옮 = 칸[j] * np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / 4, 0, 1)                      # 찍은 두 끝은 지킨다
    return Q + 옆 * (_매끈(옮, 8) if 물결 else 옮)[:, None]


def _나눠펴기(Q, 넘):
    """긴 꼬리: 머리끈 위의 굽이, 덩어리에 붙은 데, 떨어진 데를 저마다 편 뒤 이은 자리를 고르게 한다"""
    Q = 기하.고르게(Q, 240)
    끊 = [0]
    for y in sorted(넘):
        k = int(np.nonzero(Q[:, 1] <= y)[0].max(initial=0))
        if 끊[-1] + 12 < k < 228:
            끊.append(k)
    들 = [기하.한곡선(Q[a:b + 1], max(b - a, 12)) for a, b in zip(끊, [*끊[1:], 239])]
    R = 기하.고르게(np.vstack([들[0][0], *(r[1:] for r, _ in 들[1:])]), 200)
    for _ in range(12):                                                     # 더 하면 머리끈을 넘는 어깨까지 녹는다
        R[1:-1] = (R[:-2] + 2 * R[1:-1] + R[2:]) / 4
    return 기하.고르게(R, 100), max(b for _, b in 들)


def 물결로(선들):
    """꼬리의 선을 물결 선으로 바꾼 사본. 나머지는 그대로다"""
    물 = 선들.get('물결', {})
    return {**선들, '선': {v: {n: 물.get(v, {}).get(n, p) for n, p in 들.items()} for v, 들 in 선들['선'].items()}}


def 뽑기(점, 그림들, 칸들, 경계들=None):
    """경계들: {보기: 색칠 조각의 경계 0~1}. 골과 함께 따라간다"""
    나, 벗어, 물 = {}, {}, {}
    for v, 들 in 점['선'].items():
        세 = 골(그림들[v], 칸들[v][0])
        if v in (경계들 or {}):
            세 = np.maximum(세 * .85, 경계들[v])
        나[v] = {}
        for 이름, p in 들.items():
            p, 가려진 = np.array(p, float), 이름.endswith('*')
            이름 = 이름.rstrip('*')
            Q = p if 가려진 else 골로옮기기(p, 세)
            넘 = next((y for k, y in 점.get('넘김', {}).items() if 이름.startswith(k)), None)
            R, 벗 = 기하.한곡선(Q) if 넘 is None else _나눠펴기(Q, 넘)
            나[v][이름] = np.round(R, 2).tolist()
            if 넘 is not None:                                              # 꼬리는 펴기 전의 물결도 남긴다. 나눔부터 이 선을 쓴다
                물.setdefault(v, {})[이름] = np.round(기하.고르게(_매끈(기하.고르게(p, 200), 6) if 가려진 else 골로옮기기(p, 세, 물결=True), 100), 2).tolist()
            if 벗 > 5 and not 가려진:
                벗어[f'{v} {이름}'] = round(벗, 1)
    return {'선': 나, '물결': 물, '벗어남': 벗어}


def 색(k):
    return tuple(int(255 * c) for c in colorsys.hsv_to_rgb(k * .381966 % 1, .95, .75))


def 그리기(선, 그림들, v, 칸, 배=4):
    x0, y0, x1, y1 = 칸
    g = Image.blend(그림들[v], Image.new('RGB', 그림들[v].size, 'white'), .3).crop(칸).resize(((x1 - x0) * 배, (y1 - y0) * 배), 3)
    d = ImageDraw.Draw(g)
    for k, (n, P) in enumerate(선['선'].get(v, {}).items()):
        d.line([((x - x0) * 배, (y - y0) * 배) for x, y in P], fill=색(k), width=4, joint='curve')
    return g
