"""Checks the rules for a lock: at most one C or S, the width rises once and falls once, the tip is a single point. Runs without Blender

For a long tail the bend over the tie and the part attached to the group are left out, and only the loose part counts (after "detached_at" of the surface)
"""
import numpy as np

from common import geometry


def look(surface, scale, released=()):
    G = surface['grid']
    out = []
    if surface['open_tip']:
        return out
    R = len(G)
    k = int(R * surface.get('detached_at', 0))
    center = G[k:, G.shape[1] // 2]
    for v in geometry.views if surface['kind'] not in released else ():  # count in the directions people see
        p = geometry.project(center, v, scale)[:, :2]
        if np.linalg.norm(p[-1] - p[0]) > 40 and geometry.bend_count(p, 10) > 1:
            out.append(f'bends more than twice in {v}')
    w = np.linalg.norm(G[:, -1] - G[:, 0], axis=1)
    k = max(k, *surface['joined'])  # the upper part is one sheet with its neighbor, so its own width does not count
    v = geometry.one_peak(w[k:]) if R - k > 3 else w[k:]
    if np.abs(v - w[k:]).max() > .12 * w.max():
        out.append('width rises twice')
    if w[-1] > .02 * w.max() + 1e-6:
        out.append('tip is not pointed')
    rest = 1 - geometry.arc_length((G[:, 0] + G[:, -1]) / 2)
    if np.interp(-.08, -rest, w) > .55 * np.interp(-.35, -rest, w):
        out.append('tip is blunt like a chisel')
    return out


def check_all(surfaces, scale, released=()):
    """released: kinds not checked for a C or S. Used for tails from the split on"""
    return {m['name']: r for m in surfaces if not m['mirror'] for r in [look(m, scale, released)] if r}
