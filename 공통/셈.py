"""무거운 셈만 모은 곳. 배열을 받아 배열을 낸다. 느리면 이 파일만 러스트로 바꿔 끼운다

한칠, 모으기   면 하나를 한 방향에서 본 깊이 조각, 조각들을 겹친 그림
삼각칠하기   삼각형들(얼굴)의 깊이 그림
광선     가운데에서 바깥으로 쏜 줄이 겉에서 처음 닿는 거리
"""
import numpy as np


def 한칠(G, 폭, 높, 배=1., 덧=None):
    """격자(줄, 칸, 3: 그림 x, 그림 y, 깊이) 하나를 칠한다. 덧(줄, 칸, 몇 개)은 함께 칠할 값이다. (왼쪽 x, 위 y, 깊이 조각, 값 조각)"""
    G = np.asarray(G, float).copy()
    G[..., :2] *= 배
    R, C = G.shape[:2]
    x0, y0 = np.maximum(np.floor(G[..., :2].reshape(-1, 2).min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.floor(G[..., :2].reshape(-1, 2).max(0)).astype(int) + 1, (폭, 높))
    if x1 <= x0 or y1 <= y0:
        return 0, 0, np.full((0, 0), np.inf, np.float32), None
    세 = max(2, int(np.ceil(np.linalg.norm(np.diff(G[..., :2], axis=0), axis=2).max() * 1.5)) + 1)
    가 = max(2, int(np.ceil(np.linalg.norm(np.diff(G[..., :2], axis=1), axis=2).max() * 1.5)) + 1)
    r, c = np.linspace(0, R - 1, (R - 1) * 세 + 1), np.linspace(0, C - 1, (C - 1) * 가 + 1)
    r0, c0 = np.minimum(r.astype(int), R - 2), np.minimum(c.astype(int), C - 2)
    f, g = (r - r0)[:, None, None], (c - c0)[None, :, None]

    def 촘(A):
        줄 = A[r0] * (1 - f) + A[r0 + 1] * f
        return (줄[:, c0] * (1 - g) + 줄[:, c0 + 1] * g).reshape(-1, A.shape[2])
    P = 촘(G)
    X, Y = np.floor(P[:, 0]).astype(int) - x0, np.floor(P[:, 1]).astype(int) - y0
    안 = (X >= 0) & (X < x1 - x0) & (Y >= 0) & (Y < y1 - y0)
    k, Z = (Y * (x1 - x0) + X)[안], P[안, 2].astype(np.float32)
    o = np.argsort(-Z, kind='stable')                                       # 먼 것부터 놓아 가까운 것이 남게 한다
    깊 = np.full((y1 - y0) * (x1 - x0), np.inf, np.float32)
    깊[k[o]] = Z[o]
    값 = None
    if 덧 is not None:
        덧 = np.asarray(덧, float).reshape(R, C, -1)
        값 = np.full((len(깊), 덧.shape[2]), np.nan, np.float32)
        값[k[o]] = 촘(덧)[안][o]
        값 = 값.reshape(y1 - y0, x1 - x0, -1)
    return int(x0), int(y0), 깊.reshape(y1 - y0, x1 - x0), 값


def 모으기(조각들, 폭, 높, 바탕=None):
    """조각들을 겹쳐 (가장 앞의 깊이, 누구). 아무도 없거나 바탕이 앞이면 누구는 -1"""
    깊 = np.full((높, 폭), np.inf, np.float32) if 바탕 is None else 바탕.astype(np.float32).copy()
    누 = np.full((높, 폭), -1, np.int32)
    for i, (x, y, d, _) in enumerate(조각들):
        if d.size:
            자 = np.s_[y:y + d.shape[0], x:x + d.shape[1]]
            앞 = d < 깊[자]
            깊[자][앞], 누[자][앞] = d[앞], i
    return 깊, 누


def 삼각칠하기(T, 폭, 높, 배=1.):
    """삼각형 (n, 3, 3) 그림 x, 그림 y, 깊이 → 가장 앞의 깊이"""
    깊 = np.full((높, 폭), np.inf, np.float32)
    T = np.asarray(T, float).copy()
    T[..., :2] *= 배
    긴 = np.max([np.linalg.norm(T[:, a, :2] - T[:, b, :2], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], 0)
    수 = np.ceil(긴 * 1.5).astype(int) + 1
    for lo, hi in ((0, 3), (3, 6), (6, 12), (12, 25), (25, 60), (60, 10 ** 6)):
        m = (수 > lo) & (수 <= hi)
        if not m.any():
            continue
        n = min(hi, int(수[m].max()))
        a, b = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1))
        W = np.stack([1 - a - b, a, b], -1).reshape(-1, 3)
        W = W[W[:, 0] > -1e-9]
        P = np.einsum('sk,tkc->tsc', W, T[m]).reshape(-1, 3)
        X, Y = np.floor(P[:, 0]).astype(int), np.floor(P[:, 1]).astype(int)
        안 = (X >= 0) & (X < 폭) & (Y >= 0) & (Y < 높)
        np.minimum.at(깊, (Y[안], X[안]), P[안, 2])
    return 깊


def 광선(T, D):
    """원점에서 D(n, 3)로 쏜 줄이 닿는 가장 먼 거리. 안 닿으면 0. 같은 방위의 줄끼리 묶어, 그 세로 면에 걸치는 삼각형만 본다"""
    T, D = np.asarray(T, float), np.asarray(D, float)
    나 = np.zeros(len(D))
    방위 = np.round(np.arctan2(D[:, 0], -D[:, 1]), 6)
    for a in np.unique(방위):
        줄 = np.nonzero(방위 == a)[0]
        옆 = T @ np.array([np.cos(a), np.sin(a), 0.])
        앞 = T @ np.array([np.sin(a), -np.cos(a), 0.])
        t3 = T[(옆.min(1) <= 1e-6) & (옆.max(1) >= -1e-6) & (앞.max(1) >= -1e-6)]
        if not len(t3):
            continue
        o, e1, e2 = t3[:, 0], t3[:, 1] - t3[:, 0], t3[:, 2] - t3[:, 0]
        q = np.cross(-o, e1)
        d = D[줄, None]
        p = np.cross(d, e2[None])
        det = (e1[None] * p).sum(2)
        있 = np.abs(det) > 1e-14
        역 = np.where(있, 1 / np.where(있, det, 1), 0)
        u, v = (-o[None] * p).sum(2) * 역, (d * q[None]).sum(2) * 역
        t = (e2 * q).sum(1)[None] * 역
        맞 = 있 & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (t > 0)
        나[줄] = np.where(맞, t, 0).max(1)
    return 나
