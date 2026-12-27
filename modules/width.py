"""Compares the width of locks with the figure at every height. Too thick in the middle does not pass. Runs without Blender

Width in the figure = distance between the left and right lines extracted in that view. Built width = horizontal width of the built surface in the same view
Every view that has both lines is measured separately. This catches locks that are right from the front but thick from the side
"""
import numpy as np

from common import geometry

THICK, THIN, margin = 1.18, .70, 3.  # median ratio and px


def _line_width(left, right, y_list):
    """(middle x, distance) of two lines at each height"""
    def x(P):
        P = np.asarray(P, float)
        k = int(P[:, 1].argmin())  # a line that comes over a tie counts from its highest point
        P = P[k:]
        y = np.maximum.accumulate(P[:, 1])
        return np.where((y_list >= y[0]) & (y_list <= y[-1]), np.interp(y_list, y, P[:, 0]), np.nan)
    a, b = x(left), x(right)
    return (a + b) / 2, np.abs(a - b)


def _surface_width(grid, view, scale, y_list):
    """Joins the rows densely and finds both ends at each height"""
    p = geometry.project(grid, view, scale)[..., :2]
    q = np.concatenate([p[:-1] * (1 - t) + p[1:] * t for t in np.linspace(0, 1, 9)[:-1]] + [p[-1:]]).reshape(-1, 2)
    step = y_list[1] - y_list[0]
    k = np.round((q[:, 1] - y_list[0]) / step).astype(int)
    m = (k >= 0) & (k < len(y_list))
    lo, hi = np.full(len(y_list), np.inf), np.full(len(y_list), -np.inf)
    np.minimum.at(lo, k[m], q[m, 0])
    np.maximum.at(hi, k[m], q[m, 0])
    return np.where(hi >= lo, hi - lo, np.nan)


def _tucked_width(m, view):
    """How many px the width deliberately tucked under the neighbors takes up in this view"""
    G = m['grid'][len(m['grid']) // 2]
    d = geometry.project(geometry.unit(G[-1] - G[0]), view, 1.) - geometry.project(np.zeros(3), view, 1.)
    return abs(d[0]) * sum(m.get('tuck', [0, 0]))


def measure(surfaces, line_sets, scale):
    """One row per lock and view: name, view, ratio (median of the middle half), diff (px), both widths at each height, verdict"""
    out = []
    for m in surfaces:
        a, b = m['line_names']
        if m['mirror'] or m['open_tip'] or not a:
            continue
        for v in geometry.scored:
            items = line_sets['lines'].get(v, {})
            if a not in items or b not in items:
                continue
            tops = [min(p[1] for p in items[n]) for n in (a, b)]
            if all(items[n][0][1] - top > .5 * (max(p[1] for p in items[n]) - top) for n, top in zip((a, b), tops)):  # a strand that stands up and falls over is at one height twice, so its width cannot be read by height
                continue
            y0 = max(tops)
            y1 = min(items[a][-1][1], items[b][-1][1])
            fork = m['joined'][0] or m['joined'][1]
            y_list = np.arange(np.ceil(y0), y1, 4.)
            if len(y_list) < 6:
                continue
            _, fig = _line_width(items[a], items[b], y_list)
            measured = m['grid'][:, [0, -1]] if m.get('shell') else m['grid']  # the belly of a shell is swollen on purpose, so measure only between its edges
            built_width = _surface_width(measured, v, scale, y_list) - _tucked_width(m, v)
            t = (y_list - y0) / max(y1 - y0, 1)
            middle = (t > .25) & (t < .75) & np.isfinite(fig) & np.isfinite(built_width) & (fig > 2)
            if middle.sum() < 3:
                continue
            ratio, diff = float(np.median(built_width[middle] / fig[middle])), float(np.median((built_width - fig)[middle]))
            verdict = 'thick' if ratio > THICK and diff > margin else 'thin' if ratio < THIN and diff < -margin else 'fine'
            out.append({'name': m['name'], 'view': v, 'ratio': round(ratio, 2), 'diff': round(diff, 1), 'verdict': verdict, 'fork_row': fork,
                      'heights': y_list.astype(int).tolist(), 'figure': [None if np.isnan(x) else round(float(x), 1) for x in fig], 'built_width': [None if np.isnan(x) else round(float(x), 1) for x in built_width]})
    return out


def violations(rows):
    return [f"{r['name']}: the middle is {r['ratio']} times the figure's in {r['view']} ({r['diff']:+.0f}px)" for r in rows if r['verdict'] == 'thick']


def penalty(rows, over=1.10):
    """Points taken off during the fit. They grow a little even before the thickness reaches the limit"""
    return sum(.010 * max(r['ratio'] - over, 0) + .0008 * max(r['diff'] - margin + .5, 0) * (r['ratio'] > over) for r in rows)
