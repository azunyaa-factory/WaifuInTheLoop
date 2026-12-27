"""Decides where ridges and grooves go inside a surface. build does the carving. Runs without Blender

Makes a single sheet look like separate strands without adding sheets. Ridges and grooves are not straight: they drift sideways and fade out
Adds "grain" to a ribbon: [{"window": [start, full, fading, end], "place": [first u, last u], "spread": u, "height": in head widths (negative is a groove)}]
Set the strength with "grain": 0 to 2 on a group in locks.json. It is 1 if left out, and 0 adds none
"""
import zlib

import numpy as np

per_width = {'swept': (32, 2), 'tail': (32, 3), 'bangs': (44, 2), 'side_lock': (40, 2)}  # width of one ridge (px) and the most ridges. Many fine ones look like a comb


def to_carve(r, scale, amount=1.):
    if r['kind'] not in per_width or amount <= 0:
        return []
    px_each, most = per_width[r['kind']]
    w = float(np.max(r['width']))
    n = int(np.clip(round(w * scale / px_each), 1, most))
    if w * scale < 9:  # thin strands get no grain
        return []
    name = r['name'].removesuffix('-mirror')
    rng = np.random.default_rng(zlib.crc32(name.encode()))  # the same name always gives the same grain
    cell, out = 1 / n, []
    amp = min(.24 * w * cell, .020) * amount
    for k in range(n):  # broad ridges with the peak leaning to one side
        which = 1 if k % 2 else -1
        c = (k + .5 + which * .10) * cell
        out.append({'window': [.02, .32, .80, 1.], 'place': [c, c + which * .10 * cell], 'spread': .55 * cell, 'height': amp * (.55 if n == 1 else .8)})
    for k in range(1, n):  # grooves between ridges, each starting at its own height
        a = float(rng.uniform(.04, .24))
        d = float(rng.uniform(.10, .30)) * (1 if k % 2 else -1) * cell
        out.append({'window': [a, a + .26, .80, .98], 'place': [k * cell - d / 2, k * cell + d / 2], 'spread': .30 * cell, 'height': -amp * 1.1})
    if w * scale > 16:  # one short groove that fades at both ends
        a, k = float(rng.uniform(.15, .40)), int(rng.integers(n))
        u = (k + (.30 if k % 2 else .70)) * cell
        out.append({'window': [a, a + .18, a + .34, a + .55], 'place': [u, u + (.14 if k % 2 else -.14) * cell], 'spread': .20 * cell, 'height': -amp * .7})
    if r['mirror']:
        out = [{**o, 'place': [1 - u for u in o['place']]} for o in out]
    return out


def add(ribbon_list, plan, scale):
    strength = {d['name']: float(d.get('grain', 1.)) for d in plan['groups']}
    return [{**r, 'grain': to_carve(r, scale, strength.get(r['group'].removesuffix('-mirror'), 1.))} for r in ribbon_list]
