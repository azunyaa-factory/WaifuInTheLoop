"""어느 다발이 위에 있고 어디서 밑으로 파고드는지를 지키게 한다. Blender 없이 돈다

받는 것: 위아래.json {"관계": [{"위": "짧은옆", "아래": "긴옆", "구간": [그림 y, 그림 y] 또는 null, "보기": "정면" 또는 null, "누가": "유저" | "AI", "말": "..."}]}
전체의 층 번호는 쓰지 않는다. 짝마다, 높이의 구간마다 따로 적는다. 그래서 위쪽에서는 덮고 아래쪽에서는 파고드는 다발도 적을 수 있다
이름에는 덩어리 이름도 쓴다(그 안의 다발 전부). 유저가 말한 것이 AI가 읽은 것보다 앞선다

풀기    겹친 칸에서 차례가 틀린 줄만 두피에서 띄우거나 내려, 줄마다의 높이를 낸다
점검    지은 면에서 말과 다르게 뒤집힌 데를 찾는다. 하나라도 있으면 통과하지 못한다
지금    겹친 짝마다 누가 위인지, 서로 꿰뚫은 데가 어디인지 적는다. 꿰뚫은 짝은 유저에게 물을 것이다
"""
import numpy as np
from scipy import ndimage as nd

from 공통 import 기하

틈, 반대편, 위끝, 밑끝 = 2., 26., .075, -.05                                  # 위아래 사이(px), 이만큼 떨어지면 머리의 반대쪽, 높이의 두 끝


def 펼치기(관계들, 면들):
    """덩어리 이름을 다발로 풀고, 같은 짝과 구간에서는 유저의 말만 남긴다"""
    이름 = [m['이름'] for m in 면들]
    속 = lambda n: [n] if n in 이름 else [m['이름'] for m in 면들 if m['덩어리'] == n] or [k for k in 이름 if k[:-1] == n and k[-1].isdigit()]
    나, 모름 = [], []
    for r in 관계들:
        위, 아래 = 속(r['위']), 속(r['아래'])
        if not 위 or not 아래:
            모름.append(r['위'] if not 위 else r['아래'])
        나 += [{**r, '위': a, '아래': b} for a in 위 for b in 아래 if a != b]
        if not r['위'].endswith('-거울') and not r['아래'].endswith('-거울'):      # 거울에도 같은 말을. 정면과 옆의 높이는 같다
            가 = [(a + '-거울' if a + '-거울' in 이름 else a, b + '-거울' if b + '-거울' in 이름 else b, (a, b)) for a in 위 for b in 아래 if a != b]
            나 += [{**r, '위': a, '아래': b, '보기': None if r.get('보기') == '옆' else r.get('보기')} for a, b, 옛 in 가 if a.endswith('-거울') and b.endswith('-거울')]

    유 = [r for r in 나 if r.get('누가') == '유저']
    남 = []
    for r in 나:
        if r.get('누가') == '유저':
            continue
        칸들 = [tuple(r.get('구간') or (0, 1024))]                              # 유저가 말한 높이만큼 잘라 낸다
        for u in 유:
            if {u['위'], u['아래']} == {r['위'], r['아래']}:
                p, q = u.get('구간') or (0, 1024)
                칸들 = [c for a, b in 칸들 for c in ((a, min(b, p)), (max(a, q), b)) if c[1] - c[0] > 4]
        남 += [r] if 칸들 == [tuple(r.get('구간') or (0, 1024))] else [{**r, '구간': list(c)} for c in 칸들]
    나 = 유 + 남
    return 나, sorted(set(모름))


def 고리(관계들):
    """갑이 을 위, 을이 병 위, 병이 갑 위처럼 함께 지킬 수 없는 말을 찾는다"""
    나 = []
    for y in range(150, 860, 10):
        곁 = {}
        for r in 관계들:
            a, b = r.get('구간') or [0, 9999]
            if a <= y < b:
                곁.setdefault(r['위'], set()).add(r['아래'])
        색 = {}

        def 가(n, 길):
            색[n] = 1
            for m in 곁.get(n, ()):
                if 색.get(m) == 1:
                    나.append(tuple(길[길.index(m):]) if m in 길 else (n, m))
                elif not 색.get(m):
                    가(m, 길 + [m])
            색[n] = 2
        for n in list(곁):
            if not 색.get(n):
                가(n, [n])
    return sorted(set(나))


def _겹친칸(a, b, 불림=1):
    """두 조각이 겹친 칸. 살짝 떨어진 이웃도 보려고 한 칸 불린다. (y, x, a 깊이, b 깊이, a 값, b 값). 값 = 줄, 겉이 보이는 정도, 칸 0~1"""
    (ax, ay, ad, av), (bx, by, bd, bv) = a, b
    if not ad.size or not bd.size:
        return None
    x0, y0, x1, y1 = max(ax, bx) - 불림, max(ay, by) - 불림, min(ax + ad.shape[1], bx + bd.shape[1]) + 불림, min(ay + ad.shape[0], by + bd.shape[0]) + 불림
    if x1 <= x0 or y1 <= y0:
        return None

    def 떼(x, y, d, v):
        D, V = np.full((y1 - y0, x1 - x0), np.inf, np.float32), np.zeros((y1 - y0, x1 - x0, 3), np.float32)
        자 = [max(x, x0), max(y, y0), min(x + d.shape[1], x1), min(y + d.shape[0], y1)]
        s = np.s_[자[1] - y0:자[3] - y0, 자[0] - x0:자[2] - x0]
        t = np.s_[자[1] - y:자[3] - y, 자[0] - x:자[2] - x]
        D[s], V[s] = d[t], v[t]
        if 불림:
            i = nd.distance_transform_edt(~np.isfinite(D), return_distances=True, return_indices=True) if np.isfinite(D).any() else None
            if i is not None:
                거, (iy, ix) = i
                m = (거 > 0) & (거 <= 불림 + .5)
                D[m], V[m] = D[iy[m], ix[m]], V[iy[m], ix[m]]
        return D, V
    (A, Av), (B, Bv) = 떼(ax, ay, ad, av), 떼(bx, by, bd, bv)
    m = np.isfinite(A) & np.isfinite(B) & (Av[..., 1] > .12) & (Bv[..., 1] > .12)      # 둘 다 겉을 보인 데만. 안쪽에서 보면 위아래가 거꾸로다
    if not m.any():
        return None
    y, x = np.nonzero(m)
    return y + y0, x + x0, A[m], B[m], Av[m], Bv[m]


def _떼기(판, 면, 보기):
    """조각과 함께 칸마다 몇째 줄인지, 겉이 얼마나 보이는지, 왼쪽 끝에서 얼마나 온 칸인지"""
    G = 면['격자']
    줄, 칸 = np.meshgrid(np.arange(len(G)), np.linspace(0, 1, G.shape[1]), indexing='ij')
    return 판.조각(면, 보기, np.stack([줄, 기하.겉쪽(G) @ 기하.보는쪽(보기), 칸], -1))


def _보기들(r):
    return [r['보기']] if r.get('보기') else ['정면', '옆', '뒤']


def _그칸(r, 겹, 배, 곁):
    """말한 높이이고, 머리의 반대쪽이 아니고, 둘이 한 장으로 붙은 줄이 아닌 데"""
    y, x, A, B, Av, Bv = 겹
    a, b = r.get('구간') or [0, 9999]
    m = (y / 배 >= a) & (y / 배 <= b) & ((np.abs(A - B) < 반대편) | bool(r.get('보기')))
    if not r.get('보기'):                                                    # 비스듬히 보이는 면은 그쪽에서 재지 않는다. 다른 보기가 마주 본다
        마주 = .7 if '앞머리' in (곁[r['위']]['무리'], 곁[r['아래']]['무리']) else .45      # 앞머리를 옆에서 재면 가운데 장이 앞으로 들린다
        m &= (Av[:, 1] > 마주) & (Bv[:, 1] > 마주)
    갑 = 곁[r['위']]
    if r['아래'] in 갑['이웃']:
        m &= Av[:, 0] > 갑['붙음'][갑['이웃'].index(r['아래'])] + 2
    return m


def 풀기(짓는, 판, 관계들, 줄수들, 두피, 번=14):
    """짓는(높이) → 면들. 판: 일치.판과 같은 조각()을 가진 것. 두피: 받침 면. (높이, 면들)
    아래 다발은 두피에 닿기 전까지만 내린다. 모자란 만큼은 위 다발이 오른다"""
    높이 = {n: np.zeros((k, 3)) for n, k in 줄수들.items()}
    면들 = 짓는(높이)
    쓰임 = {n for r in 관계들 for n in (r['위'], r['아래'])}
    for 회 in range(번):
        조각 = {}
        곁 = {m['이름']: m for m in 면들}
        올, 내 = {n: np.zeros_like(h) for n, h in 높이.items()}, {n: np.zeros_like(h) for n, h in 높이.items()}
        남은 = {n: np.maximum(두피.띄움(곁[n]['격자'][:, [0, 곁[n]['격자'].shape[1] // 2, -1]]) - .012, 0) for n in 쓰임}
        틀림 = 0
        for r in 관계들:
            for v in _보기들(r):
                for n in (r['위'], r['아래']):
                    if (n, v) not in 조각:
                        조각[n, v] = _떼기(판, 곁[n], v)
                겹 = _겹친칸(조각[r['위'], v], 조각[r['아래'], v])
                if 겹 is None:
                    continue
                m = _그칸(r, 겹, 판.배, 곁)
                모 = (겹[2] - 겹[3] + 틈)[m]
                if not (모 > .2).any():
                    continue
                틀림 += int((모 > .2).sum())
                힘 = np.clip(모, 0, 24) / 판.배율
                k = np.clip(np.round(겹[5][m][:, 0]).astype(int), 0, len(높이[r['아래']]) - 1)
                자 = 남은[r['아래']][k, np.clip(np.round(겹[5][m][:, 2] * 2).astype(int), 0, 2)]
                내릴 = np.minimum(힘 * .5, 자)
                for n, 값, 표, 힘 in ((r['위'], 겹[4][m], 올, 힘 - 내릴), (r['아래'], 겹[5][m], 내, 내릴)):
                    k = np.clip(np.round(값[:, 0]).astype(int), 0, len(높이[n]) - 1)
                    u = np.clip(값[:, 2], 0, 1) * 2
                    for c in range(3):                                      # 겹친 쪽의 끝만 올리고 내린다. 다발 전체가 들뜨지 않는다
                        np.maximum.at(표[n], (k, np.full(len(k), c)), 힘 * np.clip(1.2 - np.abs(u - c), 0, 1))
        if not 틀림:
            break
        for n in 쓰임:
            d = 올[n] - 내[n]
            if d.any():
                h = 높이[n] + d
                비탈 = np.abs(np.arange(len(h))[:, None] - np.arange(len(h))[None]) * (1.1 / 판.배율)
                오, 내려 = ((np.maximum(q, 0)[None] - 비탈[..., None]).max(1).clip(0) for q in (h, -h))      # 들린 데의 위아래 줄이 비스듬히 따라간다
                높이[n] = np.clip(nd.gaussian_filter1d(오 - 내려, 1.2, axis=0, mode='nearest'), 밑끝, 위끝)
        면들 = 짓는(높이)
    return 높이, 면들


def 점검(면들, 판, 관계들, 봐줌=1.):
    """말과 다르게 뒤집힌 데. [{위, 아래, 보기, 칸(px²), 몫, 자리, 누가}]. 몫 = 겹친 데 가운데 뒤집힌 비율"""
    곁 = {m['이름']: m for m in 면들}
    조각, 나 = {}, []
    for r in 관계들:
        for v in _보기들(r):
            for n in (r['위'], r['아래']):
                if (n, v) not in 조각:
                    조각[n, v] = _떼기(판, 곁[n], v)
            겹 = _겹친칸(조각[r['위'], v], 조각[r['아래'], v], 0)
            if 겹 is None:
                continue
            m = _그칸(r, 겹, 판.배, 곁)
            틀 = m & (겹[2] - 겹[3] > 봐줌)
            칸 = int(틀.sum() / 판.배 ** 2)
            if 칸 >= 24 and 틀.sum() > .04 * m.sum():
                나.append({'위': r['위'], '아래': r['아래'], '보기': v, '칸': 칸, '몫': round(float(틀.sum() / m.sum()), 2),
                          '자리': [int(np.median(겹[1][틀]) / 판.배), int(np.median(겹[0][틀]) / 판.배)], '누가': r.get('누가', 'AI')})
    return 나


def 지금(면들, 판, 관계들=(), 적어도=60):
    """겹친 짝마다 [{갑, 을, 보기, 칸, 갑위(0~1), 구간, 말함}]. 갑위가 0이나 1이 아니면 서로 꿰뚫었다"""
    말한 = {frozenset((r['위'], r['아래'])) for r in 관계들}
    볼 = [m for m in 면들 if m['무리'] not in ('속', '끈')]
    나 = []
    for v in ('정면', '옆', '뒤'):
        조 = [_떼기(판, m, v) for m in 볼]
        for i, a in enumerate(볼):
            for j in range(i + 1, len(볼)):
                b = 볼[j]
                if a['거울'] != b['거울'] or a['덩어리'] == b['덩어리'] and a['무리'] in ('넘긴', '꼬리'):      # 한 장인 이웃은 묻지 않는다
                    continue
                겹 = _겹친칸(조[i], 조[j], 0)
                if 겹 is None:
                    continue
                y, x, A, B, *_ = 겹
                m = (np.abs(A - B) < 반대편) & (겹[4][:, 1] > .45) & (겹[5][:, 1] > .45)
                칸 = int(m.sum() / 판.배 ** 2)
                if 칸 < 적어도:
                    continue
                나.append({'갑': a['이름'], '을': b['이름'], '보기': v, '칸': 칸, '갑위': round(float((A < B)[m].mean()), 2),
                          '구간': [int(np.percentile(y[m], 3) / 판.배), int(np.percentile(y[m], 97) / 판.배)], '말함': frozenset((a['이름'], b['이름'])) in 말한})
    return 나


def 꿰뚫음(줄들, 적어도=150):
    """아무도 말하지 않은 짝이 서로 넘나드는 데"""
    return [r for r in 줄들 if not r['말함'] and .15 < r['갑위'] < .85 and r['칸'] >= 적어도 and '-거울' not in r['갑'] + r['을']]
