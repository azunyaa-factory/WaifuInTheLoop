"""All the heavy math in one place. Arrays in, arrays out. If it is too slow, only this file needs a rewrite in Rust

paint_one, gather   the depth piece of one surface seen from one direction, and the picture of all pieces stacked
paint_triangles     the depth picture of triangles (the face)
rays                how far a line from the center goes until it meets the outside
"""
import numpy as np


def paint_one(G, width, height, zoom=1., extra=None):
    """Paints one grid (rows, cols, 3: picture x, picture y, depth). extra (rows, cols, n) is painted along with it. (left x, top y, depth piece, value piece)"""
    G = np.asarray(G, float).copy()
    G[..., :2] *= zoom
    R, C = G.shape[:2]
    x0, y0 = np.maximum(np.floor(G[..., :2].reshape(-1, 2).min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.floor(G[..., :2].reshape(-1, 2).max(0)).astype(int) + 1, (width, height))
    if x1 <= x0 or y1 <= y0:
        return 0, 0, np.full((0, 0), np.inf, np.float32), None
    n_down = max(2, int(np.ceil(np.linalg.norm(np.diff(G[..., :2], axis=0), axis=2).max() * 1.5)) + 1)
    n_across = max(2, int(np.ceil(np.linalg.norm(np.diff(G[..., :2], axis=1), axis=2).max() * 1.5)) + 1)
    r, c = np.linspace(0, R - 1, (R - 1) * n_down + 1), np.linspace(0, C - 1, (C - 1) * n_across + 1)
    r0, c0 = np.minimum(r.astype(int), R - 2), np.minimum(c.astype(int), C - 2)
    f, g = (r - r0)[:, None, None], (c - c0)[None, :, None]

    def densify(A):
        row = A[r0] * (1 - f) + A[r0 + 1] * f
        return (row[:, c0] * (1 - g) + row[:, c0 + 1] * g).reshape(-1, A.shape[2])
    P = densify(G)
    X, Y = np.floor(P[:, 0]).astype(int) - x0, np.floor(P[:, 1]).astype(int) - y0
    inside = (X >= 0) & (X < x1 - x0) & (Y >= 0) & (Y < y1 - y0)
    k, Z = (Y * (x1 - x0) + X)[inside], P[inside, 2].astype(np.float32)
    o = np.argsort(-Z, kind='stable')  # far ones first, so that near ones remain
    depth = np.full((y1 - y0) * (x1 - x0), np.inf, np.float32)
    depth[k[o]] = Z[o]
    values = None
    if extra is not None:
        extra = np.asarray(extra, float).reshape(R, C, -1)
        values = np.full((len(depth), extra.shape[2]), np.nan, np.float32)
        values[k[o]] = densify(extra)[inside][o]
        values = values.reshape(y1 - y0, x1 - x0, -1)
    return int(x0), int(y0), depth.reshape(y1 - y0, x1 - x0), values


def gather(pieces, width, height, base=None):
    """Stacks pieces into (nearest depth, owner). The owner is -1 where there is nothing or the base is in front"""
    depth = np.full((height, width), np.inf, np.float32) if base is None else base.astype(np.float32).copy()
    owner = np.full((height, width), -1, np.int32)
    for i, (x, y, d, _) in enumerate(pieces):
        if d.size:
            spot = np.s_[y:y + d.shape[0], x:x + d.shape[1]]
            in_front = d < depth[spot]
            depth[spot][in_front], owner[spot][in_front] = d[in_front], i
    return depth, owner


def paint_triangles(T, width, height, zoom=1.):
    """Triangles (n, 3, 3) of picture x, picture y, depth → nearest depth"""
    depth = np.full((height, width), np.inf, np.float32)
    T = np.asarray(T, float).copy()
    T[..., :2] *= zoom
    longest = np.max([np.linalg.norm(T[:, a, :2] - T[:, b, :2], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], 0)
    count = np.ceil(longest * 1.5).astype(int) + 1
    for lo, hi in ((0, 3), (3, 6), (6, 12), (12, 25), (25, 60), (60, 10 ** 6)):
        m = (count > lo) & (count <= hi)
        if not m.any():
            continue
        n = min(hi, int(count[m].max()))
        a, b = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1))
        W = np.stack([1 - a - b, a, b], -1).reshape(-1, 3)
        W = W[W[:, 0] > -1e-9]
        P = np.einsum('sk,tkc->tsc', W, T[m]).reshape(-1, 3)
        X, Y = np.floor(P[:, 0]).astype(int), np.floor(P[:, 1]).astype(int)
        inside = (X >= 0) & (X < width) & (Y >= 0) & (Y < height)
        np.minimum.at(depth, (Y[inside], X[inside]), P[inside, 2])
    return depth


def rays(T, D):
    """Farthest distance at which lines from the origin along D (n, 3) hit, 0 if they miss. Lines with the same azimuth are grouped, and only triangles crossing that vertical plane are checked"""
    T, D = np.asarray(T, float), np.asarray(D, float)
    out = np.zeros(len(D))
    azimuth = np.round(np.arctan2(D[:, 0], -D[:, 1]), 6)
    for a in np.unique(azimuth):
        row = np.nonzero(azimuth == a)[0]
        side = T @ np.array([np.cos(a), np.sin(a), 0.])
        in_front = T @ np.array([np.sin(a), -np.cos(a), 0.])
        t3 = T[(side.min(1) <= 1e-6) & (side.max(1) >= -1e-6) & (in_front.max(1) >= -1e-6)]
        if not len(t3):
            continue
        o, e1, e2 = t3[:, 0], t3[:, 1] - t3[:, 0], t3[:, 2] - t3[:, 0]
        q = np.cross(-o, e1)
        d = D[row, None]
        p = np.cross(d, e2[None])
        det = (e1[None] * p).sum(2)
        present = np.abs(det) > 1e-14
        inverse = np.where(present, 1 / np.where(present, det, 1), 0)
        u, v = (-o[None] * p).sum(2) * inverse, (d * q[None]).sum(2) * inverse
        t = (e2 * q).sum(1)[None] * inverse
        hit = present & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (t > 0)
        out[row] = np.where(hit, t, 0).max(1)
    return out
