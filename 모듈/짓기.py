"""리본을 두께 없는 휜 면으로 짓는다. 줄 × 칸의 격자다. Blender 없이 돈다

줄마다: 양 끝 사이를 잇고, 받침에서 바깥쪽으로 볼록하게 하고, 위아래 높이를 더하고, 두피를 뚫지 않게 민다
함께 쓰는 가장자리는 볼록이 0이라 이웃과 점이 똑같이 놓인다
"""
import numpy as np
from scipy import ndimage as nd

from 공통 import 기하

칸수, 결칸 = 11, 21                                                        # 결을 새기는 면은 칸이 더 촘촘해야 골이 패인다


def 높이섞기(리본들, 높이):
    """다발마다 (줄, 3) = 왼쪽 끝, 가운데, 오른쪽 끝의 높이. 이웃과 한 장인 줄에서는 붙은 끝의 높이가 둘의 평균이다"""
    표 = {r['이름']: np.asarray(높이.get(r['이름'], np.zeros((len(r['왼']), 3))), float) for r in 리본들}
    나 = {}
    for r in 리본들:
        h = 표[r['이름']].copy()
        for 쪽, 이웃 in enumerate(r['이웃']):
            if 이웃 in 표:
                w = 기하.부드(np.arange(len(h)), r['붙음'][쪽], r['붙음'][쪽] + 4)
                h[:, 쪽 * 2] = (h[:, 쪽 * 2] + 표[이웃][:, 2 - 쪽 * 2]) / 2 * (1 - w) + h[:, 쪽 * 2] * w
        나[r['이름']] = h
    return 나


def _결(ops, t, U, w):
    """줄과 칸마다 얼마나 솟고 패이나. 가장자리는 0이라 이웃과 이은 자리가 그대로다"""
    H = np.zeros_like(U * t[:, None])
    for o in ops:
        a, b, c, d = o['창']
        세 = 기하.부드(t, a, b) * (1 - 기하.부드(t, c, d))
        자리 = o['자리'][0] + (o['자리'][1] - o['자리'][0]) * 기하.부드(t, a, d)
        H += o['높이'] * 세[:, None] * (1 - 기하.부드(np.abs(U - 자리[:, None]), 0, o['퍼짐']))
    return H * (w / max(w.max(), 1e-9))[:, None] * 기하.부드(np.minimum(U, 1 - U), 0, .10)


def _접힘(전, 후):
    """새긴 뒤에 뒤집힌 칸이 있나. 끝의 좁은 줄은 보지 않는다"""
    겉 = lambda G: np.cross(G[1:, :-1] - G[:-1, :-1], G[:-1, 1:] - G[:-1, :-1])[:int(len(G) * .9)]
    a, b = 겉(전), 겉(후)
    return bool(((a * b).sum(-1) < .1 * np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)).any())


def 한장(r, 받침, 높):
    """결을 새긴 면. 접힌 데가 생기면 결을 얕게 해서 다시 짓는다"""
    if not r.get('결'):
        return _한장(r, 받침, 높, 칸수, 0.)
    밑, 밀 = _한장(r, 받침, 높, 결칸, 0.)
    for 세 in (1., .75, .5, .3):
        G, 밀 = _한장(r, 받침, 높, 결칸, 세)
        if not _접힘(밑, G):
            return G, 밀
    return 밑, 밀


def _한장(r, 받침, 높, C, 결세기):
    A, B = r['왼'], r['오른']
    R = len(A)
    u = np.linspace(0, 1, C)[None, :, None]
    면 = 받침[r['받침']]
    P = A[:, None] * (1 - u) + B[:, None] * u
    w = np.linalg.norm(B - A, axis=1)
    밖 = 면.밖(P)
    tan = 기하.단위(np.gradient((A + B) / 2, axis=0))[:, None]
    옆 = 기하.단위(B - A)[:, None]
    n = 밖 - (밖 * tan).sum(-1, keepdims=True) * tan
    n = n - (n * 옆).sum(-1, keepdims=True) * 옆 * .8
    n = np.where(np.linalg.norm(n, axis=-1, keepdims=True) > .15, 기하.단위(n), 밖)
    t = 기하.길이표((A + B) / 2)
    U = u[..., 0]
    반 = r.get('반쪽', [False, False])                                         # 가운데 선에 닿은 가닥은 거울 쪽과 이어 한 봉우리다. 그 선이 골이 아니라 꼭대기다
    봉 = U / 2 if 반[1] else .5 + U / 2 if 반[0] else U
    볼 = (4 * 봉 * (1 - 봉)) ** .75
    깊 = np.minimum(r['볼록'] * w, .035) * (.35 + .65 * 기하.부드(t, 0, .25))
    갈 = max(r['붙음'])
    if 갈:                                                                  # 붙은 위쪽은 한 장처럼 얕게, 갈라진 뒤에 도톰하게
        얕 = .75 if r.get('껍질') else .45                                    # 조개껍질의 골은 붙은 데서도 또렷하다
        깊 = 깊 * (얕 + (1 - 얕) * 기하.부드(np.arange(R), 갈 * .35, 갈 + 2))
    빠짐 = 1 - .8 * 기하.부드(np.arange(R), max(갈, R * .5), R - 2)              # 끝으로 갈수록 배도 빠진다. 그대로 두면 끝이 부풀어 뭉툭하다
    깊 = 깊 * 빠짐
    H = 깊[:, None] * 볼
    if r.get('덩어리볼록'):                                                   # 넓은 면 한 장 전체의 볼록
        a, b = r['자리']
        V = a + (b - a) * (1 - U if r['거울'] else U)
        V = 1 - V if r['거울'] else V
        H = H + r['덩어리볼록'] * 4 * V * (1 - V) * (1 - 기하.부드(np.arange(R), max(갈 - 4, 1), max(갈, 1) + 6))[:, None]
    for g, t0, t1 in r['홈']:
        H = H - .30 * 깊[:, None] * np.exp(-((U - g) / .09) ** 2) * (기하.부드(t, t0, t0 + .2) * (1 - 기하.부드(t, t1 - .2, t1)))[:, None]
    if 결세기:
        H = H + 결세기 * _결(r['결'], t, U, w)
    눌 = r.get('뿌리눌림', [0, 0])
    H = H - (눌[0] * (1 - U) + 눌[1] * U) * (1 - 기하.부드(t, 0, .18))[:, None]
    뜬 = P + n * H[..., None]
    밀 = r['밀착'] * np.ones(R)
    if r.get('풀림') is not None:                                            # 끝 쪽은 받침에서 떨어져 제 갈 길을 간다
        밀 = 밀 * (1 - 기하.부드(t, r['풀림'], min(r['풀림'] + .22, 1.)))
    if r.get('솟음'):                                                       # 솟아나는 가닥의 뿌리는 덩어리의 겉면 바로 밑에서 시작한다
        솟 = 기하.부드(t, .08, .40)
        밀 = np.maximum(밀, 1 - 솟)
        H = H - .012 * (1 - 기하.부드(t, .02, .16))[:, None]
    if 밀.any():
        뿌 = np.interp(U, [0, 1], [0, 1])
        끝높 = 면.띄움(A)[:, None] * (1 - 뿌) + 면.띄움(B)[:, None] * 뿌
        if r.get('솟음'):
            끝높 = 끝높 * 솟[:, None]
        붙은 = 면.얹기(P, 끝높 + H)
        뜬 = 붙은 * 밀[:, None, None] + 뜬 * (1 - 밀[:, None, None])
    왼, 가, 오 = np.asarray(높).T
    if not r['끝열림']:                                                      # 뾰족한 끝은 한 점으로 모인다
        모 = 기하.부드(np.arange(R), R - 6, R - 1)
        왼, 오 = 왼 * (1 - 모) + 가 * 모, 오 * (1 - 모) + 가 * 모
    h = np.where(U < .5, 왼[:, None] * (1 - 기하.부드(U * 2)) + 가[:, None] * 기하.부드(U * 2), 가[:, None] * (1 - 기하.부드(U * 2 - 1)) + 오[:, None] * 기하.부드(U * 2 - 1))
    앞 = np.array([0, -8. if r.get('껍질') else -1.6, 0.]) if r['무리'] in ('앞머리', '옆머리') else np.zeros(3)      # 정면의 자리를 지키려고 되도록 앞뒤로 올리고 내린다
    뜬 = 뜬 + 기하.단위(면.밖(뜬) + 앞 * (뜬[..., 1:2] < 0)) * (h + r['띄움'] * (.5 + .5 * 기하.부드(t, 0, .12))[:, None] * (r['밀착'] > 0))[..., None]
    if r.get('껍질'):                                                       # 자리와 높이만으로 정해지니 이웃과 함께 쓰는 골에서도 똑같이 부푼다
        볼, a, b, 위, 밑, 든, 굽 = r['껍질']
        V, 내 = a + (b - a) * U, np.clip((위 - P[..., 2]) / max(위 - 밑, 1e-6), 0, 1)
        뜬 = 뜬 + 기하.단위(면.밖(P) + 앞) * (볼 * np.sqrt(np.clip(4 * V * (1 - V), 0, 1)) * np.sin(np.pi * 내 ** 굽) * (빠짐 if 갈 else 1 + 0 * 빠짐)[:, None])[..., None]
        뜬 = 뜬 + 기하.단위(면.밖(P) + 앞) * (든 * 기하.부드(np.arange(R), 갈, 갈 + 6))[:, None, None]      # 갈라진 뒤로 끝까지 고르게 든다. 걸리는 점만 밀면 우글거린다
    머리 = 받침['머리']
    틈 = np.full(R, .006 if r['무리'] in ('넘긴', '꼬리') else min(r['띄움'], .012))[:, None] + np.maximum(h, 0) * .5
    d = 머리.띄움(뜬)
    볼곳 = (np.linalg.norm(뜬, axis=-1) < .75) & (뜬[..., 2] > -.62)              # 목 밑은 보지 않는다
    밀림 = np.where(볼곳, np.maximum(틈 - d, 0), 0)
    for 회 in range(4):
        n = 머리.밖(뜬)
        가는 = 기하.단위(n + np.clip(앞, -1.6, 0) * (뜬[..., 1:2] < 0))      # 관자놀이에서 앞으로만 밀면 크게 튀어나온다
        민 = np.where(볼곳, np.maximum(틈 - 머리.띄움(뜬), 0), 0) / np.maximum((n * 가는).sum(-1), .4)
        if 회 < 3:                                                          # 민 자리가 울퉁불퉁하지 않게 넉넉히 퍼뜨린다
            민 = nd.gaussian_filter(nd.maximum_filter(민, (7, 5), mode='nearest'), (3.5, 2), mode='nearest')
        뜬 = 뜬 + 가는 * 민[..., None]
    if not r['끝열림']:
        뜬[-1] = 뜬[-1].mean(0)
    elif any(반):                                                            # 부풀리면서 옆으로 샌 만큼 되돌려 거울 쪽과 꼭 맞닿게 한다
        뜬[:, -1 if 반[1] else 0, 0] = 0
    return 뜬, float(np.percentile(밀림, 95))


def 짓기(리본들, 받침, 높이=None):
    높 = 높이섞기(리본들, 높이 or {})
    나 = []
    for r in 리본들:
        G, 밀 = 한장(r, 받침, 높[r['이름']])
        나.append({'이름': r['이름'], '덩어리': r['덩어리'], '무리': r['무리'], '격자': G, '밀림': 밀, '떨어짐': r['풀림'] or 0, '붙음': r['붙음'], '이웃': r['이웃'], '골줄': r['골줄'],
                  '선이름': r['선이름'], '숨김': r['숨김'], '거울': r['거울'], '껍질': bool(r.get('껍질')), '반쪽': r.get('반쪽', [False, False]), '홈': r['홈'] + [[o['자리'][0], o['창'][0] + .10, o['창'][3] - .06, o['자리'][1]] for o in r.get('결', []) if o['높이'] < 0], '끝열림': r['끝열림']})
    return 나


def 속머리(점, 받침, 배율, 띄=.004):
    """다발 밑에 까는 머리카락색 한 겹. 다발이 벌어져도 살이 안 보인다. 점: 이마 가운데에서 귀 앞까지 머리카락이 나는 선 [[보기, x, y], ...]"""
    머 = 받침['머리']
    P = []
    for v, x, y in 점:
        z = 1 - y / 배율
        a = (x - 512) / 배율
        P.append(머.만나기([a, 0, z], 1, -1)[0] if v == '정면' else 머.만나기([0, a, z], 0, 1)[0])
    P = np.array(P)
    각, 높 = np.arctan2(P[:, 0], -P[:, 1]), np.arcsin(P[:, 2] / np.linalg.norm(P, axis=1))
    A = np.linspace(-각[-1], 각[-1], 칸수 * 4 + 1)
    밑 = np.interp(np.abs(A), 각, 높)
    E = 1.4 + (밑[None] - 1.4) * np.linspace(0, 1, 18)[:, None]
    D = np.stack([np.sin(A)[None] * np.cos(E), -np.cos(A)[None] * np.cos(E), np.sin(E)], -1)
    return {'이름': '속머리', '덩어리': '속머리', '무리': '속', '격자': 머.얹기(D, np.full(E.shape, 띄)), '밀림': 0., '붙음': [0, 0], '이웃': ['', ''], '골줄': [None, None], '선이름': ['', ''], '거울': False, '홈': [], '끝열림': True}


def 머리끈(이름, 매듭, 두께=.022):
    c, 축, 옆, 위, r = 매듭
    나 = []
    for k, d in enumerate((-.012, .016)):
        a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 41), np.linspace(0, 2 * np.pi, 13), indexing='ij')
        R = r + .006 + 두께 * np.cos(b)
        G = c + 축 * d + (옆 * np.sin(a)[..., None] + 위 * np.cos(a)[..., None]) * R[..., None] + 축 * (두께 * np.sin(b))[..., None]
        나.append({'이름': f'머리끈-{이름}{k + 1}', '덩어리': '머리끈', '무리': '끈', '격자': G, '밀림': 0., '붙음': [0, 0], '이웃': ['', ''], '골줄': [None, None], '선이름': ['', ''], '거울': False, '홈': [], '끝열림': True})
    return 나
