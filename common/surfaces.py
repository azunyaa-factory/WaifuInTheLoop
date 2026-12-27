"""The surfaces locks lie on. RoundSurface is the scalp or the whole hair, TubeSurface is the volume of a tied tail. Both have outward(P), gap(P) and lay(P, h)"""
import numpy as np

from . import geometry

n_angles, n_elevations = 120, 61
angles = np.arange(n_angles) * 2 * np.pi / n_angles - np.pi  # 0 is the front, +90 degrees is the character's left
elevations = np.linspace(-np.pi / 2, np.pi / 2, n_elevations)


def directions():
    A, E = np.meshgrid(angles, elevations, indexing='ij')
    return np.stack([np.sin(A) * np.cos(E), -np.cos(A) * np.cos(E), np.sin(E)], -1)


class RoundSurface:
    """A map of radii measured from the center"""

    def __init__(self, r):
        self.r = np.asarray(r, float)

    def radius(self, P):
        P = np.asarray(P, float)
        n = np.linalg.norm(P, axis=-1) + 1e-12
        a = (np.arctan2(P[..., 0], -P[..., 1]) + np.pi) / (2 * np.pi) * n_angles
        e = (np.arcsin(np.clip(P[..., 2] / n, -1, 1)) + np.pi / 2) / np.pi * (n_elevations - 1)
        i = np.floor(a).astype(int)
        j = np.clip(np.floor(e).astype(int), 0, n_elevations - 2)
        u, v = a - i, e - j
        g = lambda x, y: self.r[x % n_angles, y]
        return (g(i, j) * (1 - u) + g(i + 1, j) * u) * (1 - v) + (g(i, j + 1) * (1 - u) + g(i + 1, j + 1) * u) * v

    def outward(self, P):
        return geometry.unit(np.asarray(P, float))

    def gap(self, P):
        return np.linalg.norm(P, axis=-1) - self.radius(P)

    def lay(self, P, h):
        d = self.outward(P)
        return d * (self.radius(P) + h)[..., None]

    def meet(self, P, axis, sign, h=0.):
        """Moves points with one unknown coordinate onto the surface. axis: 0 is x, 1 is y, 2 is z. sign: the side to come in from"""
        P = np.atleast_2d(np.asarray(P, float))
        t = np.linspace(1.3, 0, 260)
        Q = np.repeat(P[:, None], len(t), 1)
        Q[..., axis] = sign * t
        f = self.gap(Q) - h
        inside = f < 0
        k = np.where(inside.any(1), inside.argmax(1), len(t) - 1)
        i = np.arange(len(P))
        j = np.maximum(k - 1, 0)
        a, b = f[i, j], f[i, k]  # interpolate linearly between cells
        w = np.where(np.abs(a - b) > 1e-12, a / np.where(np.abs(a - b) > 1e-12, a - b, 1), 1).clip(0, 1)
        P = P.copy()
        P[:, axis] = sign * (t[j] * (1 - w) + t[k] * w)
        return P


class TubeSurface:
    """The volume of a hanging tail: center and radii at each height. Table rows are z, x, y, left-right radius, front-back radius"""

    def __init__(self, table):
        table = np.asarray(table, float)
        self.table = table[np.argsort(table[:, 0])]

    def _values(self, z):
        return [np.interp(z, self.table[:, 0], self.table[:, k]) for k in range(1, 5)]

    def _offsets(self, P):
        cx, cy, a, b = self._values(P[..., 2])
        return cx, cy, a, b, P[..., 0] - cx, P[..., 1] - cy

    def outward(self, P):
        P = np.asarray(P, float)
        cx, cy, a, b, x, y = self._offsets(P)
        return geometry.unit(np.stack([x / a ** 2, y / b ** 2, 0 * x], -1))

    def gap(self, P):
        cx, cy, a, b, x, y = self._offsets(np.asarray(P, float))
        r = np.hypot(x, y) + 1e-12
        return r - 1 / np.sqrt((x / r / a) ** 2 + (y / r / b) ** 2 + 1e-12)

    def lay(self, P, h):
        P = np.asarray(P, float).copy()
        cx, cy, a, b, x, y = self._offsets(P)
        r = np.hypot(x, y) + 1e-12
        R = 1 / np.sqrt((x / r / a) ** 2 + (y / r / b) ** 2 + 1e-12) + h
        P[..., 0], P[..., 1] = cx + x / r * R, cy + y / r * R
        return P

    def meet(self, P, axis, sign, h=0.):
        P = np.atleast_2d(np.asarray(P, float)).copy()
        cx, cy, a, b = self._values(P[:, 2])
        if axis == 0:
            s = np.clip((P[:, 1] - cy) / b, -1, 1)
            P[:, 0], P[:, 1] = cx + sign * (a + h) * np.sqrt(1 - s ** 2), cy + (b + h) * s
        else:
            s = np.clip((P[:, 0] - cx) / a, -1, 1)
            P[:, 1], P[:, 0] = cy + sign * (b + h) * np.sqrt(1 - s ** 2), cx + (a + h) * s
        return P


def pack(surfaces):
    out = {}
    for n, m in surfaces.items():
        out[n] = m.r if isinstance(m, RoundSurface) else m.table
    return out


def unpack(data):
    return {n: RoundSurface(v) if v.shape == (n_angles, n_elevations) else TubeSurface(v) for n, v in data.items() if n != 'format'}
