"""다발이 놓이는 면. 둥근면은 두피와 머리 덩어리, 통면은 묶은 꼬리의 부피다. 둘 다 밖(P), 띄움(P), 얹기(P, h)를 가진다"""
import numpy as np

from . import 기하

각수, 높수 = 120, 61
각들 = np.arange(각수) * 2 * np.pi / 각수 - np.pi                          # 0이 앞, +90도가 캐릭터의 왼쪽
높들 = np.linspace(-np.pi / 2, np.pi / 2, 높수)


def 방향들():
    A, E = np.meshgrid(각들, 높들, indexing='ij')
    return np.stack([np.sin(A) * np.cos(E), -np.cos(A) * np.cos(E), np.sin(E)], -1)


class 둥근면:
    """가운데에서 잰 반지름의 지도"""

    def __init__(자, r):
        자.r = np.asarray(r, float)

    def 반지름(자, P):
        P = np.asarray(P, float)
        n = np.linalg.norm(P, axis=-1) + 1e-12
        a = (np.arctan2(P[..., 0], -P[..., 1]) + np.pi) / (2 * np.pi) * 각수
        e = (np.arcsin(np.clip(P[..., 2] / n, -1, 1)) + np.pi / 2) / np.pi * (높수 - 1)
        i = np.floor(a).astype(int)
        j = np.clip(np.floor(e).astype(int), 0, 높수 - 2)
        u, v = a - i, e - j
        g = lambda x, y: 자.r[x % 각수, y]
        return (g(i, j) * (1 - u) + g(i + 1, j) * u) * (1 - v) + (g(i, j + 1) * (1 - u) + g(i + 1, j + 1) * u) * v

    def 밖(자, P):
        return 기하.단위(np.asarray(P, float))

    def 띄움(자, P):
        return np.linalg.norm(P, axis=-1) - 자.반지름(P)

    def 얹기(자, P, h):
        d = 자.밖(P)
        return d * (자.반지름(P) + h)[..., None]

    def 만나기(자, P, 축, 부호, h=0.):
        """좌표 하나를 모르는 점들을 면 위로. 축: 0은 x, 1은 y, 2는 z. 부호: 어느 쪽에서 들어오나"""
        P = np.atleast_2d(np.asarray(P, float))
        t = np.linspace(1.3, 0, 260)
        Q = np.repeat(P[:, None], len(t), 1)
        Q[..., 축] = 부호 * t
        f = 자.띄움(Q) - h
        안 = f < 0
        k = np.where(안.any(1), 안.argmax(1), len(t) - 1)
        i = np.arange(len(P))
        j = np.maximum(k - 1, 0)
        a, b = f[i, j], f[i, k]                                             # 칸 사이를 곧게 이어 찾는다
        w = np.where(np.abs(a - b) > 1e-12, a / np.where(np.abs(a - b) > 1e-12, a - b, 1), 1).clip(0, 1)
        P = P.copy()
        P[:, 축] = 부호 * (t[j] * (1 - w) + t[k] * w)
        return P


class 통면:
    """늘어진 꼬리의 부피. 높이마다 가운데와 앞뒤, 좌우의 반지름. 표의 줄은 z, x, y, 좌우 반지름, 앞뒤 반지름"""

    def __init__(자, 표):
        표 = np.asarray(표, float)
        자.표 = 표[np.argsort(표[:, 0])]

    def _값(자, z):
        return [np.interp(z, 자.표[:, 0], 자.표[:, k]) for k in range(1, 5)]

    def _각(자, P):
        cx, cy, a, b = 자._값(P[..., 2])
        return cx, cy, a, b, P[..., 0] - cx, P[..., 1] - cy

    def 밖(자, P):
        P = np.asarray(P, float)
        cx, cy, a, b, x, y = 자._각(P)
        return 기하.단위(np.stack([x / a ** 2, y / b ** 2, 0 * x], -1))

    def 띄움(자, P):
        cx, cy, a, b, x, y = 자._각(np.asarray(P, float))
        r = np.hypot(x, y) + 1e-12
        return r - 1 / np.sqrt((x / r / a) ** 2 + (y / r / b) ** 2 + 1e-12)

    def 얹기(자, P, h):
        P = np.asarray(P, float).copy()
        cx, cy, a, b, x, y = 자._각(P)
        r = np.hypot(x, y) + 1e-12
        R = 1 / np.sqrt((x / r / a) ** 2 + (y / r / b) ** 2 + 1e-12) + h
        P[..., 0], P[..., 1] = cx + x / r * R, cy + y / r * R
        return P

    def 만나기(자, P, 축, 부호, h=0.):
        P = np.atleast_2d(np.asarray(P, float)).copy()
        cx, cy, a, b = 자._값(P[:, 2])
        if 축 == 0:
            s = np.clip((P[:, 1] - cy) / b, -1, 1)
            P[:, 0], P[:, 1] = cx + 부호 * (a + h) * np.sqrt(1 - s ** 2), cy + (b + h) * s
        else:
            s = np.clip((P[:, 0] - cx) / a, -1, 1)
            P[:, 1], P[:, 0] = cy + 부호 * (b + h) * np.sqrt(1 - s ** 2), cx + (a + h) * s
        return P


def 담기(면들):
    나 = {}
    for n, m in 면들.items():
        나[n] = m.r if isinstance(m, 둥근면) else m.표
    return 나


def 꺼내기(자료):
    return {n: 둥근면(v) if v.shape == (각수, 높수) else 통면(v) for n, v in 자료.items() if n != '형식'}
