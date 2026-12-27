"""높이마다 다발의 폭을 피규어와 견준다. 가운데가 두꺼우면 통과하지 못한다. Blender 없이 돈다

피규어의 폭 = 그 보기에서 뽑은 왼쪽 선과 오른쪽 선의 사이. 지은 폭 = 지은 면을 같은 보기에서 본 가로 폭
두 선이 다 있는 보기마다 따로 잰다. 정면만 맞고 옆에서 두꺼운 것을 잡으려는 것이다
"""
import numpy as np

from 공통 import 기하

두꺼움, 얇음, 여유 = 1.18, .70, 3.                                             # 비의 가운뎃값과 px


def _선폭(왼, 오, y들):
    """높이마다 두 선의 (가운데 x, 사이)"""
    def x(P):
        P = np.asarray(P, float)
        k = int(P[:, 1].argmin())                                           # 머리끈을 넘어온 선은 꼭대기부터 센다
        P = P[k:]
        y = np.maximum.accumulate(P[:, 1])
        return np.where((y들 >= y[0]) & (y들 <= y[-1]), np.interp(y들, y, P[:, 0]), np.nan)
    a, b = x(왼), x(오)
    return (a + b) / 2, np.abs(a - b)


def _면폭(격자, 보기, 배율, y들):
    """줄을 촘촘히 이어 높이마다의 양 끝을 찾는다"""
    p = 기하.투영(격자, 보기, 배율)[..., :2]
    q = np.concatenate([p[:-1] * (1 - t) + p[1:] * t for t in np.linspace(0, 1, 9)[:-1]] + [p[-1:]]).reshape(-1, 2)
    걸 = y들[1] - y들[0]
    k = np.round((q[:, 1] - y들[0]) / 걸).astype(int)
    m = (k >= 0) & (k < len(y들))
    lo, hi = np.full(len(y들), np.inf), np.full(len(y들), -np.inf)
    np.minimum.at(lo, k[m], q[m, 0])
    np.maximum.at(hi, k[m], q[m, 0])
    return np.where(hi >= lo, hi - lo, np.nan)


def _숨은폭(m, 보기):
    """일부러 이웃 밑으로 넣은 폭이 이 보기에서 몇 px로 보이나"""
    G = m['격자'][len(m['격자']) // 2]
    d = 기하.투영(기하.단위(G[-1] - G[0]), 보기, 1.) - 기하.투영(np.zeros(3), 보기, 1.)
    return abs(d[0]) * sum(m.get('숨김', [0, 0]))


def 재기(면들, 선들, 배율):
    """다발마다, 보기마다 한 줄: 이름, 보기, 비(가운데 절반의 가운뎃값), 차(px), 높이마다의 두 폭, 판정"""
    나 = []
    for m in 면들:
        a, b = m['선이름']
        if m['거울'] or m['끝열림'] or not a:
            continue
        for v in ('정면', '옆', '뒤'):
            들 = 선들['선'].get(v, {})
            if a not in 들 or b not in 들:
                continue
            y0 = max(min(p[1] for p in 들[n]) for n in (a, b))
            y1 = min(들[a][-1][1], 들[b][-1][1])
            갈 = m['붙음'][0] or m['붙음'][1]
            y들 = np.arange(np.ceil(y0), y1, 4.)
            if len(y들) < 6:
                continue
            _, 피 = _선폭(들[a], 들[b], y들)
            재는 = m['격자'][:, [0, -1]] if m.get('껍질') else m['격자']      # 조개껍질의 배는 일부러 부풀린 것이라 가장자리 사이만 잰다
            지 = _면폭(재는, v, 배율, y들) - _숨은폭(m, v)
            t = (y들 - y0) / max(y1 - y0, 1)
            가운데 = (t > .25) & (t < .75) & np.isfinite(피) & np.isfinite(지) & (피 > 2)
            if 가운데.sum() < 3:
                continue
            비, 차 = float(np.median(지[가운데] / 피[가운데])), float(np.median((지 - 피)[가운데]))
            판정 = '두꺼움' if 비 > 두꺼움 and 차 > 여유 else '얇음' if 비 < 얇음 and 차 < -여유 else '맞음'
            나.append({'이름': m['이름'], '보기': v, '비': round(비, 2), '차': round(차, 1), '판정': 판정, '갈림줄': 갈,
                      '높이': y들.astype(int).tolist(), '피규어': [None if np.isnan(x) else round(float(x), 1) for x in 피], '지은것': [None if np.isnan(x) else round(float(x), 1) for x in 지]})
    return 나


def 어긴것(줄들):
    return [f"{r['이름']}: {r['보기']}에서 가운데가 피규어의 {r['비']}배 ({r['차']:+.0f}px)" for r in 줄들 if r['판정'] == '두꺼움']


def 벌점(줄들, 넘으면=1.10):
    """맞추기에서 빼는 점수. 두께가 문턱에 닿기 전부터 조금씩 커진다"""
    return sum(.010 * max(r['비'] - 넘으면, 0) + .0008 * max(r['차'] - 여유 + .5, 0) * (r['비'] > 넘으면) for r in 줄들)
