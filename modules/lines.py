"""Extracts lock edges along the grooves of the figure and the borders of the color map. Runs without Blender

In: points.json {"lines": {view: {line name: [[x, y], ...]}}}, marked roughly from root to tip
Out: lines.json {"lines": {view: {line name: [[x, y] × 60]}}, "waves": tail lines before smoothing, "off_groove": ...}. Lines are moved to the strong grooves and smoothed into a single C or S
A front line and a side line with the same name are one edge. The front gives the position, the side the depth
"smooth_at": {"first letters of a name": [y, ...]} a long tail that hangs over a tie is divided at these heights, and each part is smoothed into its own C or S
A name ending in * has no visible groove (it is hidden), so the marked points are smoothed as they are. Other files use the name without the *
"""
import colorsys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

from common import geometry


def groove(image, hair):
    """Strength of dark lines and edges, 0 to 1"""
    A = np.asarray(image, float)
    bright = A @ [.25, .5, .25]
    density = nd.gaussian_filter(hair.astype(float), 6) + 1e-6
    inner = np.where(hair, bright, nd.gaussian_filter(bright * hair, 6) / density)
    row = np.zeros(hair.shape)
    for s in (1.2, 1.8, 2.6):
        yy, xx, xy = (nd.gaussian_filter(inner, s, order=o) * s * s for o in ((2, 0), (0, 2), (1, 1)))
        row = np.maximum(row, (xx + yy) / 2 + np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2))
    edge_map = np.max([nd.gaussian_gradient_magnitude(A[..., k], 1.2) for k in range(3)], 0)
    nearby = nd.binary_dilation(hair, iterations=3)
    norm = lambda v: np.clip(v / (np.percentile(v[hair], 97) + 1e-6), 0, 1)
    return np.maximum(norm(row), .8 * norm(edge_map)) * nearby


def _smooth(V, width):
    """Removes wobbles finer than width (cells) and keeps both ends"""
    end = V[:1] + (V[-1:] - V[:1]) * np.linspace(0, 1, len(V)).reshape(-1, *[1] * (V.ndim - 1))
    return end + nd.gaussian_filter1d(np.concatenate([-(V - end)[::-1], V - end, -(V - end)[::-1]]), width, axis=0)[len(V):2 * len(V)]


def snap_to_groove(P, strength, reach=7, wavy=False):
    """Finds the strongest groove within reach px to the side of the marked line, without sudden jumps. wavy: keep the marked bends"""
    n = max(int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / 3), 8)
    Q = _smooth(geometry.resample(P, n), 5) if wavy else geometry.one_curve(P, n)[0] if len(P) > 2 else geometry.resample(P, n)
    d = geometry.unit(np.gradient(Q, axis=0))
    side = np.stack([-d[:, 1], d[:, 0]], 1)
    offsets = np.arange(-reach, reach + 1)
    spots = Q[:, None] + side[:, None] * offsets[None, :, None]
    values = nd.map_coordinates(strength, [spots[..., 1], spots[..., 0]], order=1)
    cost = (1 - values) ** 2 + .25 * (offsets / reach)[None] ** 2
    jump = .06 * (offsets[:, None] - offsets[None]) ** 2
    total, back_from = cost[0].copy(), []
    for k in range(1, n):
        a = total[None] + jump
        back_from.append(a.argmin(1))
        total = a.min(1) + cost[k]
    j = [int(total.argmin())]
    for b in back_from[::-1]:
        j.append(int(b[j[-1]]))
    j = np.array(j[::-1])
    shift = offsets[j] * np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / 4, 0, 1)  # keep both marked ends
    return Q + side * (_smooth(shift, 8) if wavy else shift)[:, None]


def _smooth_parts(Q, smooth_at):
    """Long tails: smooths the bend over the tie, the attached part and the loose part separately, then evens out the joints"""
    Q = geometry.resample(Q, 240)
    cuts = [0]
    for y in sorted(smooth_at):
        k = int(np.nonzero(Q[:, 1] <= y)[0].max(initial=0))
        if cuts[-1] + 12 < k < 228:
            cuts.append(k)
    items = [geometry.one_curve(Q[a:b + 1], max(b - a, 12)) for a, b in zip(cuts, [*cuts[1:], 239])]
    R = geometry.resample(np.vstack([items[0][0], *(r[1:] for r, _ in items[1:])]), 200)
    for _ in range(12):  # more than this melts the shoulder that goes over the tie
        R[1:-1] = (R[:-2] + 2 * R[1:-1] + R[2:]) / 4
    return geometry.resample(R, 100), max(b for _, b in items)


def with_waves(line_sets):
    """A copy with the tail lines replaced by their wavy version. Everything else stays"""
    waves = line_sets.get('waves', {})
    return {**line_sets, 'lines': {v: {n: waves.get(v, {}).get(n, p) for n, p in items.items()} for v, items in line_sets['lines'].items()}}


def extract(points, images, cell_sets, borders_by_view=None):
    """borders_by_view: {view: borders of the color map pieces, 0 to 1}, followed together with the grooves"""
    out, drifts, waves = {}, {}, {}
    for v, items in points['lines'].items():
        strength = groove(images[v], cell_sets[v][0])
        if v in (borders_by_view or {}):
            strength = np.maximum(strength * .85, borders_by_view[v])
        out[v] = {}
        for name, p in items.items():
            p, hidden = np.array(p, float), name.endswith('*')
            name = name.rstrip('*')
            Q = p if hidden else snap_to_groove(p, strength)
            smooth_at = next((y for k, y in points.get('smooth_at', {}).items() if name.startswith(k)), None)
            R, drift = geometry.one_curve(Q) if smooth_at is None else _smooth_parts(Q, smooth_at)
            out[v][name] = np.round(R, 2).tolist()
            if smooth_at is not None:  # tails also keep their waves from before smoothing. These are used from the split on
                waves.setdefault(v, {})[name] = np.round(geometry.resample(_smooth(geometry.resample(p, 200), 6) if hidden else snap_to_groove(p, strength, wavy=True), 100), 2).tolist()
            if drift > 5 and not hidden:
                drifts[f'{v} {name}'] = round(drift, 1)
    return {'lines': out, 'waves': waves, 'off_groove': drifts}


def color(k):
    return tuple(int(255 * c) for c in colorsys.hsv_to_rgb(k * .381966 % 1, .95, .75))


def draw(lines, images, v, box, zoom=4):
    x0, y0, x1, y1 = box
    g = Image.blend(images[v], Image.new('RGB', images[v].size, 'white'), .3).crop(box).resize(((x1 - x0) * zoom, (y1 - y0) * zoom), 3)
    d = ImageDraw.Draw(g)
    for k, (n, P) in enumerate(lines['lines'].get(v, {}).items()):
        d.line([((x - x0) * zoom, (y - y0) * zoom) for x, y in P], fill=color(k), width=4, joint='curve')
    return g
