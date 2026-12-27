"""자리와 곡선. 머리 폭 = 1, 정면은 -Y, 캐릭터의 왼쪽이 +X, 위가 +Z

그림은 1024px이고 머리의 한가운데가 (512, 배율)이다. 정면의 x는 +X, 옆 그림의 x는 +Y(뒤쪽), 뒤 그림의 x는 -X다
"""
import math

import numpy as np

보기들 = {'정면': 0, '45도': 45, '옆': 90, '뒤': 180}
크기 = 1024


def 투영(P, 보기, 배율):
    """3D 자리 → (그림 x, 그림 y, 깊이). 깊이가 작을수록 보는 사람에 가깝다"""
    a = math.radians(보기들[보기] if isinstance(보기, str) else 보기)
    P = np.asarray(P, float)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    u = x * math.cos(a) + y * math.sin(a)
    깊 = -x * math.sin(a) + y * math.cos(a)
    return np.stack([512 + u * 배율, (1 - z) * 배율, 깊 * 배율], -1)


def 보는쪽(보기):
    """물체에서 보는 사람으로 가는 방향"""
    a = math.radians(보기들[보기] if isinstance(보기, str) else 보기)
    return np.array([math.sin(a), -math.cos(a), 0.])


def 단위(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def 부드(t, a=0., b=1.):
    t = np.clip((np.asarray(t, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def 길이표(P):
    """점마다 처음부터 잰 길이, 0~1"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.asarray(P, float), axis=0), axis=1))]
    return s / max(s[-1], 1e-12)


def 고르게(P, n):
    P = np.asarray(P, float)
    s, q = 길이표(P), np.linspace(0, 1, n)
    return np.stack([np.interp(q, s, P[:, k]) for k in range(P.shape[1])], 1)


def _베(t, 차):
    return np.stack([math.comb(차, i) * t ** i * (1 - t) ** (차 - i) for i in range(차 + 1)], 1)


def 휨수(P, 떨림=5):
    """휘는 쪽이 바뀐 수. 0이면 곧거나 C, 1이면 S. 떨림(도)보다 작은 흔들림은 세지 않는다. 3D면 가장 넓게 보이는 면에서 잰다"""
    P = 고르게(P, 60)
    if P.shape[1] == 3:
        Q = P - P.mean(0)
        P = Q @ np.linalg.svd(Q, full_matrices=False)[2][:2].T
    d = np.diff(P, axis=0)
    각 = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    극 = [각[0]]                                                          # 각도가 오르내린 꼭짓점
    for a in 각[1:]:
        if len(극) > 1 and (a - 극[-1]) * (극[-1] - 극[-2]) >= 0:
            극[-1] = a
        elif abs(a - 극[-1]) > math.radians(떨림):
            극.append(a)
    return max(len(극) - 2, 0)


def 한곡선(P, n=60):
    """점들을 C나 S 하나인 곡선(3차, 안 되면 2차)으로 편다. 두 끝은 지킨다. (곡선, 가장 멀어진 거리)"""
    Q = 고르게(P, 60)
    for 차 in (3, 2):
        t = 길이표(Q)
        for _ in range(20):
            B = _베(t, 차)
            속 = np.linalg.lstsq(B[:, 1:-1], Q - B[:, :1] * Q[0] - B[:, -1:] * Q[-1], rcond=None)[0]
            C = np.vstack([Q[:1], 속, Q[-1:]])
            촘 = np.linspace(0, 1, 300)
            R = _베(촘, 차) @ C
            t = np.maximum.accumulate(촘[((Q[:, None] - R[None]) ** 2).sum(2).argmin(1)])
            t[0], t[-1] = 0, 1
        if 휨수(R) <= 1:
            break
    벗 = float(np.sqrt(((Q[:, None] - R[None]) ** 2).sum(2)).min(1).max())
    return 고르게(R, n), 벗


def 겉쪽(격자):
    """면의 바깥 방향. 왼쪽 끝과 오른쪽 끝은 밖에서 본 대로 놓인다"""
    밑, 오 = np.gradient(격자, axis=0), np.gradient(격자, axis=1)
    n = np.cross(밑, 오)
    n[-1] = n[-2] if len(n) > 1 else n[-1]                                 # 뾰족한 끝에서는 넓이가 없다
    return 단위(n)


def 한봉우리(w):
    """폭을 한 번 늘었다가 한 번 주는 모양으로 고친다. 가장 덜 바꾸는 꼭대기를 고른다"""
    w = np.asarray(w, float)

    def 오름(v):                                                          # 이웃한 어긴 칸끼리 평균을 낸다
        칸 = []
        for x in v:
            칸.append([x, 1])
            while len(칸) > 1 and 칸[-2][0] > 칸[-1][0]:
                b, a = 칸.pop(), 칸.pop()
                칸.append([(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1]])
        return np.concatenate([np.full(k, x) for x, k in 칸]) if 칸 else np.zeros(0)

    후 = []
    for k in range(len(w)):
        v = np.r_[오름(w[:k + 1]), 오름(w[k + 1:][::-1])[::-1]]
        후.append((((v - w) ** 2).sum() + (1e3 if k + 1 < len(v) and v[k + 1] > v[k] + 1e-9 else 0), k, v))
    return min(후, key=lambda r: r[:2])[2]
