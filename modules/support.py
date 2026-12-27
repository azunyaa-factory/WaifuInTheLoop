"""Makes the surfaces that locks lie on from the bald head and the hair outline. Runs without Blender

In: head.npz (triangles of the bald head), "outline" (side_right is optional, for hair that differs on the right) and "tail_volume" in locks.json (picture px)
Out: support.npz. scalp = the scalp, hair = the smooth outer surface of all the hair without the tail, tail_volume-NAME = the volume of a tied tail
"""
import numpy as np
from scipy import ndimage as nd

from common import raster
from common.surfaces import angles, elevations, RoundSurface, directions, TubeSurface


def _outline(points, scale):
    """[[px sideways from the center, picture y], ...] → radius at each elevation"""
    p = np.array(points, float)
    a, z = p[:, 0] / scale, 1 - p[:, 1] / scale
    e, r = np.arctan2(z, a), np.hypot(a, z)
    o = np.argsort(e)
    return np.interp(elevations, e[o], r[o])


def make(triangles, plan, scale):
    D = directions()
    r = raster.rays(triangles, D.reshape(-1, 3)).reshape(D.shape[:2])
    A = np.abs(np.degrees(angles))[:, None]
    E = np.degrees(elevations)[None]
    P = D * r[..., None]
    ears = (np.abs(P[..., 0]) > .44) & (np.abs(E) < 45) & (A > 60) & (A < 125) & (P[..., 2] < -.10)
    blur = lambda m, s: nd.gaussian_filter(m, s, mode=('wrap', 'nearest'))
    valid = np.where(ears | (r < .05) | (r > .8), 0, 1.)  # ears and shoulders do not count as scalp
    head = blur(np.where(valid > 0, r, 0), 2.5) / np.maximum(blur(valid, 2.5), 1e-3)
    head = blur(np.where(valid > 0, r, head), .7)
    out = {'scalp': RoundSurface(head)}
    outline = plan.get('outline')
    if outline:  # join the front, side and back outlines with ellipses
        front, side, back = (_outline(outline[k], scale)[None] for k in ('front', 'side', 'back'))
        c, s = np.cos(angles)[:, None], np.sin(angles)[:, None]
        side = np.where(s < 0, _outline(outline.get('side_right', outline['side']), scale)[None], side)
        hull = 1 / np.sqrt(c ** 2 / np.where(c > 0, front, back) ** 2 + s ** 2 / side ** 2)
    else:
        hull = head + .06
    out['hair'] = RoundSurface(np.maximum(blur(np.maximum(hull, head + .012), 1.2), head + .010))
    for name, row in plan.get('tail_volume', {}).items():
        out['tail_volume-' + name] = TubeSurface(tube_table(row, scale))
        out['tail_volume-' + name + '-mirror'] = TubeSurface(tube_table(row, scale) * [1, -1, 1, 1, 1])
    return out


def tube_table(row, scale):
    """[[y, front and back in the side picture, inner and outer in the front picture], ...]"""
    p = np.array(row, float)
    x = lambda v: (v - 512) / scale
    return np.stack([1 - p[:, 0] / scale, (x(p[:, 3]) + x(p[:, 4])) / 2, (x(p[:, 1]) + x(p[:, 2])) / 2, (p[:, 4] - p[:, 3]) / 2 / scale, (p[:, 2] - p[:, 1]) / 2 / scale], 1)
