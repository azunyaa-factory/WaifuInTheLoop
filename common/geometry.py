"""Positions and curves. Head width = 1, the front is -Y, the character's left is +X, up is +Z

Pictures are 1024px with the center of the head at (512, scale). Picture x is +X from the front, +Y (backward) from the side, -X from the back and -Y (forward) from the right side
"""
import math

import numpy as np

views = {'front': 0, '45': 45, 'side': 90, 'back': 180, 'side-right': -90, '45-right': -45}  # a 2×2 sheet has the first four. A 3×2 sheet adds the character's right side
four = ('front', '45', 'side', 'back')
scored = ('front', 'side', 'side-right', 'back')  # 45° is left out because the figure's angle is not exact
size = 1024
# layouts of the angle sheets made by request.py: cell width (head width = 1), top of the cell to the center of the head, scale (px)
layouts = {'six': (2.0, .72, 280), 'tall': (2.1, .72, 280), 'wide': (2.8, .72, 280), 'short': (1.68, .68, 400)}


def sheet(name):
    """(columns, the views in reading order)"""
    return (3, tuple(views)) if name == 'six' else (2, four)


def scored_on(board):
    """The views this character's figure has, out of the ones that are compared"""
    present = getattr(board, 'cells', None) or four
    return tuple(v for v in scored if v in present)


def project(P, view, scale):
    """3D position → (picture x, picture y, depth). Smaller depth is closer to the viewer"""
    a = math.radians(views[view] if isinstance(view, str) else view)
    P = np.asarray(P, float)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    u = x * math.cos(a) + y * math.sin(a)
    depth = -x * math.sin(a) + y * math.cos(a)
    return np.stack([512 + u * scale, (1 - z) * scale, depth * scale], -1)


def toward_viewer(view):
    """Direction from the object to the viewer"""
    a = math.radians(views[view] if isinstance(view, str) else view)
    return np.array([math.sin(a), -math.cos(a), 0.])


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def smoothstep(t, a=0., b=1.):
    t = np.clip((np.asarray(t, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def arc_length(P):
    """Length from the start at every point, 0 to 1"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.asarray(P, float), axis=0), axis=1))]
    return s / max(s[-1], 1e-12)


def resample(P, n):
    P = np.asarray(P, float)
    s, q = arc_length(P), np.linspace(0, 1, n)
    return np.stack([np.interp(q, s, P[:, k]) for k in range(P.shape[1])], 1)


def _bernstein(t, degree):
    return np.stack([math.comb(degree, i) * t ** i * (1 - t) ** (degree - i) for i in range(degree + 1)], 1)


def bend_count(P, wobble=5):
    """How many times the bend changes side. 0 is straight or a C, 1 is an S. Wobbles smaller than wobble (degrees) are ignored. 3D points are measured in the plane that shows them widest"""
    P = resample(P, 60)
    if P.shape[1] == 3:
        Q = P - P.mean(0)
        P = Q @ np.linalg.svd(Q, full_matrices=False)[2][:2].T
    d = np.diff(P, axis=0)
    angle = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    turns = [angle[0]]  # corners where the angle turns from rising to falling
    for a in angle[1:]:
        if len(turns) > 1 and (a - turns[-1]) * (turns[-1] - turns[-2]) >= 0:
            turns[-1] = a
        elif abs(a - turns[-1]) > math.radians(wobble):
            turns.append(a)
    return max(len(turns) - 2, 0)


def one_curve(P, n=60):
    """Smooths points into a single C or S (cubic, or quadratic if that fails). Both ends stay. (curve, largest distance)"""
    Q = resample(P, 60)
    for degree in (3, 2):
        t = arc_length(Q)
        for _ in range(20):
            B = _bernstein(t, degree)
            inner = np.linalg.lstsq(B[:, 1:-1], Q - B[:, :1] * Q[0] - B[:, -1:] * Q[-1], rcond=None)[0]
            C = np.vstack([Q[:1], inner, Q[-1:]])
            dense = np.linspace(0, 1, 300)
            R = _bernstein(dense, degree) @ C
            t = np.maximum.accumulate(dense[((Q[:, None] - R[None]) ** 2).sum(2).argmin(1)])
            t[0], t[-1] = 0, 1
        if bend_count(R) <= 1:
            break
    drift = float(np.sqrt(((Q[:, None] - R[None]) ** 2).sum(2)).min(1).max())
    return resample(R, n), drift


def normals(grid):
    """Outward direction of a surface whose left and right edges are placed as seen from outside"""
    down, across = np.gradient(grid, axis=0), np.gradient(grid, axis=1)
    n = np.cross(down, across)
    n[-1] = n[-2] if len(n) > 1 else n[-1]  # a pointed tip has no area
    return unit(n)


def one_peak(w):
    """Changes widths so that they rise once and fall once, choosing the peak that changes them least"""
    w = np.asarray(w, float)

    def climb(v):  # average neighboring bins that break the order
        bins = []
        for x in v:
            bins.append([x, 1])
            while len(bins) > 1 and bins[-2][0] > bins[-1][0]:
                b, a = bins.pop(), bins.pop()
                bins.append([(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1]])
        return np.concatenate([np.full(k, x) for x, k in bins]) if bins else np.zeros(0)

    candidates = []
    for k in range(len(w)):
        v = np.r_[climb(w[:k + 1]), climb(w[k + 1:][::-1])[::-1]]
        candidates.append((((v - w) ** 2).sum() + (1e3 if k + 1 < len(v) and v[k + 1] > v[k] + 1e-9 else 0), k, v))
    return min(candidates, key=lambda r: r[:2])[2]
