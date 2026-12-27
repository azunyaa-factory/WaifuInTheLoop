"""Builds ribbons as curved surfaces without thickness, as grids of rows × columns. Runs without Blender

For each row: join the two edges, bulge outward from the support, add the height that keeps the order, and push so that it does not go through the scalp
Shared edges have no bulge, so their points are exactly the same as the neighbor's
"""
import numpy as np
from scipy import ndimage as nd

from common import geometry

cols, grain_cols = 11, 21  # a surface with grain needs more columns for the grooves to show


def blend_heights(ribbon_list, heights):
    """For each lock (rows, 3) = height of the left edge, the middle and the right edge. On rows joined to a neighbor, the joined edge takes the average of the two"""
    table = {r['name']: np.asarray(heights.get(r['name'], np.zeros((len(r['left']), 3))), float) for r in ribbon_list}
    out = {}
    for r in ribbon_list:
        h = table[r['name']].copy()
        for which, neighbor in enumerate(r['neighbors']):
            if neighbor in table:
                w = geometry.smoothstep(np.arange(len(h)), r['joined'][which], r['joined'][which] + 4)
                h[:, which * 2] = (h[:, which * 2] + table[neighbor][:, 2 - which * 2]) / 2 * (1 - w) + h[:, which * 2] * w
        out[r['name']] = h
    return out


def _grain(ops, t, U, w):
    """How far each row and column rises or sinks. 0 at the edges, so the joint with the neighbor stays the same"""
    H = np.zeros_like(U * t[:, None])
    for o in ops:
        a, b, c, d = o['window']
        strength = geometry.smoothstep(t, a, b) * (1 - geometry.smoothstep(t, c, d))
        place = o['place'][0] + (o['place'][1] - o['place'][0]) * geometry.smoothstep(t, a, d)
        H += o['height'] * strength[:, None] * (1 - geometry.smoothstep(np.abs(U - place[:, None]), 0, o['spread']))
    return H * (w / max(w.max(), 1e-9))[:, None] * geometry.smoothstep(np.minimum(U, 1 - U), 0, .10)


def _folded(pre, post):
    """Did any cell flip after carving? The narrow rows at the tip are ignored"""
    outer = lambda G: np.cross(G[1:, :-1] - G[:-1, :-1], G[:-1, 1:] - G[:-1, :-1])[:int(len(G) * .9)]
    a, b = outer(pre), outer(post)
    return bool(((a * b).sum(-1) < .1 * np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)).any())


def sheet(r, support, lifts):
    """A surface with grain. If it folds, it is built again with shallower grain"""
    if not r.get('grain'):
        return _sheet(r, support, lifts, cols, 0.)
    low, cling = _sheet(r, support, lifts, grain_cols, 0.)
    for strength in (1., .75, .5, .3):
        G, cling = _sheet(r, support, lifts, grain_cols, strength)
        if not _folded(low, G):
            return G, cling
    return low, cling


def _sheet(r, support, lifts, C, grain_strength):
    A, B = r['left'], r['right']
    R = len(A)
    u = np.linspace(0, 1, C)[None, :, None]
    surface = support[r['support']]
    P = A[:, None] * (1 - u) + B[:, None] * u
    w = np.linalg.norm(B - A, axis=1)
    outward = surface.outward(P)
    tan = geometry.unit(np.gradient((A + B) / 2, axis=0))[:, None]
    side = geometry.unit(B - A)[:, None]
    n = outward - (outward * tan).sum(-1, keepdims=True) * tan
    n = n - (n * side).sum(-1, keepdims=True) * side * .8
    n = np.where(np.linalg.norm(n, axis=-1, keepdims=True) > .15, geometry.unit(n), outward)
    t = geometry.arc_length((A + B) / 2)
    U = u[..., 0]
    half = r.get('on_center', [False, False])  # a strand on the center line forms one ridge with its mirrored half. That line is the peak, not a groove
    ridge = U / 2 if half[1] else .5 + U / 2 if half[0] else U
    bulge = (4 * ridge * (1 - ridge)) ** .75
    depth = np.minimum(r['bulge'] * w, .035) * (.35 + .65 * geometry.smoothstep(t, 0, .25))
    fork = max(r['joined'])
    if fork:  # shallow like one sheet while joined, fuller after the fork
        shallow = .75 if r.get('shell') else .45  # the grooves of a shell stay clear even where it is joined
        depth = depth * (shallow + (1 - shallow) * geometry.smoothstep(np.arange(R), fork * .35, fork + 2))
    fade = 1 - .8 * geometry.smoothstep(np.arange(R), max(fork, R * .5), R - 2)  # the belly fades toward the tip. Otherwise the tip swells and looks blunt
    depth = depth * fade
    H = depth[:, None] * bulge
    if r.get('group_bulge'):  # bulge of the whole wide sheet
        a, b = r['place']
        V = a + (b - a) * (1 - U if r['mirror'] else U)
        V = 1 - V if r['mirror'] else V
        H = H + r['group_bulge'] * 4 * V * (1 - V) * (1 - geometry.smoothstep(np.arange(R), max(fork - 4, 1), max(fork, 1) + 6))[:, None]
    for g, t0, t1 in r['carved']:
        H = H - .30 * depth[:, None] * np.exp(-((U - g) / .09) ** 2) * (geometry.smoothstep(t, t0, t0 + .2) * (1 - geometry.smoothstep(t, t1 - .2, t1)))[:, None]
    if grain_strength:
        H = H + grain_strength * _grain(r['grain'], t, U, w)
    root_in = r.get('root_press', [0, 0])
    H = H - (root_in[0] * (1 - U) + root_in[1] * U) * (1 - geometry.smoothstep(t, 0, .18))[:, None]
    pos = P + n * H[..., None]
    cling = r['cling'] * np.ones(R)
    if r.get('release') is not None:  # near the tip it leaves the support and goes its own way
        cling = cling * (1 - geometry.smoothstep(t, r['release'], min(r['release'] + .22, 1.)))
    if r.get('sprout'):  # the root of a sprouting strand starts just below the surface of the group
        emerge = geometry.smoothstep(t, .08, .40)
        cling = np.maximum(cling, 1 - emerge)
        H = H - .012 * (1 - geometry.smoothstep(t, .02, .16))[:, None]
    if cling.any():
        across = np.interp(U, [0, 1], [0, 1])
        end_height = surface.gap(A)[:, None] * (1 - across) + surface.gap(B)[:, None] * across
        if r.get('sprout'):
            end_height = end_height * emerge[:, None]
        joined = surface.lay(P, end_height + H)
        pos = joined * cling[:, None, None] + pos * (1 - cling[:, None, None])
    left, mid_h, right = np.asarray(lifts).T
    if not r['open_tip']:  # a pointed tip closes to one point
        gather = geometry.smoothstep(np.arange(R), R - 6, R - 1)
        left, right = left * (1 - gather) + mid_h * gather, right * (1 - gather) + mid_h * gather
    h = np.where(U < .5, left[:, None] * (1 - geometry.smoothstep(U * 2)) + mid_h[:, None] * geometry.smoothstep(U * 2), mid_h[:, None] * (1 - geometry.smoothstep(U * 2 - 1)) + right[:, None] * geometry.smoothstep(U * 2 - 1))
    forward = np.array([0, -8. if r.get('shell') else -1.6, 0.]) if r['kind'] in ('bangs', 'side_lock') else np.zeros(3)  # raise and lower mostly front to back, to keep the place in the front view
    pos = pos + geometry.unit(surface.outward(pos) + forward * (pos[..., 1:2] < 0)) * (h + r['lift'] * (.5 + .5 * geometry.smoothstep(t, 0, .12))[:, None] * (r['cling'] > 0))[..., None]
    if r.get('shell'):  # depends only on place and height, so shared grooves swell the same as the neighbor's
        bulge, a, b, high, low, raised, curve = r['shell']
        V, down = a + (b - a) * U, np.clip((high - P[..., 2]) / max(high - low, 1e-6), 0, 1)
        pos = pos + geometry.unit(surface.outward(P) + forward) * (bulge * np.sqrt(np.clip(4 * V * (1 - V), 0, 1)) * np.sin(np.pi * down ** curve) * (fade if fork else 1 + 0 * fade)[:, None])[..., None]
        pos = pos + geometry.unit(surface.outward(P) + forward) * (raised * geometry.smoothstep(np.arange(R), fork, fork + 6))[:, None, None]  # lift evenly from the fork to the tip. Pushing only the points that collide makes it lumpy
    head = support['scalp']
    clearance = np.full(R, .006 if r['kind'] in ('swept', 'tail') else min(r['lift'], .012))[:, None] + np.maximum(h, 0) * .5
    d = head.gap(pos)
    watched = (np.linalg.norm(pos, axis=-1) < .75) & (pos[..., 2] > -.62)  # ignore everything below the neck
    pushed = np.where(watched, np.maximum(clearance - d, 0), 0)
    for turn in range(4):
        n = head.outward(pos)
        push_dir = geometry.unit(n + np.clip(forward, -1.6, 0) * (pos[..., 1:2] < 0))  # pushing only forward at the temples would make it stick out
        push = np.where(watched, np.maximum(clearance - head.gap(pos), 0), 0) / np.maximum((n * push_dir).sum(-1), .4)
        if turn < 3:  # spread the push generously so that it does not get bumpy
            push = nd.gaussian_filter(nd.maximum_filter(push, (7, 5), mode='nearest'), (3.5, 2), mode='nearest')
        pos = pos + push_dir * push[..., None]
    if not r['open_tip']:
        pos[-1] = pos[-1].mean(0)
    elif any(half):  # undo the sideways drift from swelling, so that it meets the mirrored half exactly
        pos[:, -1 if half[1] else 0, 0] = 0
    return pos, float(np.percentile(pushed, 95))


def build(ribbon_list, support, heights=None):
    lifts = blend_heights(ribbon_list, heights or {})
    out = []
    for r in ribbon_list:
        G, cling = sheet(r, support, lifts[r['name']])
        out.append({'name': r['name'], 'group': r['group'], 'kind': r['kind'], 'color': r.get('color'), 'grid': G, 'pushed': cling, 'detached_at': r['release'] or 0, 'joined': r['joined'], 'neighbors': r['neighbors'], 'groove_rows': r['groove_rows'],
                  'line_names': r['line_names'], 'tuck': r['tuck'], 'mirror': r['mirror'], 'shell': bool(r.get('shell')), 'on_center': r.get('on_center', [False, False]), 'carved': r['carved'] + [[o['place'][0], o['window'][0] + .10, o['window'][3] - .06, o['place'][1]] for o in r.get('grain', []) if o['height'] < 0], 'open_tip': r['open_tip']})
    return out


def undercap(points, support, scale, lift=.004):
    """One layer in hair color under the locks, so that no skin shows when they part. points: the hairline from the middle of the forehead to the front of the ear [[view, x, y], ...]"""
    cap = support['scalp']
    P = []
    for v, x, y in points:
        z = 1 - y / scale
        a = (x - 512) / scale
        P.append(cap.meet([a, 0, z], 1, -1)[0] if v == 'front' else cap.meet([0, a, z], 0, 1)[0])
    P = np.array(P)
    angle, lifts = np.arctan2(P[:, 0], -P[:, 1]), np.arcsin(P[:, 2] / np.linalg.norm(P, axis=1))
    A = np.linspace(-angle[-1], angle[-1], cols * 4 + 1)
    low = np.interp(np.abs(A), angle, lifts)
    E = 1.4 + (low[None] - 1.4) * np.linspace(0, 1, 18)[:, None]
    D = np.stack([np.sin(A)[None] * np.cos(E), -np.cos(A)[None] * np.cos(E), np.sin(E)], -1)
    return {'name': 'undercap', 'group': 'undercap', 'kind': 'under', 'grid': cap.lay(D, np.full(E.shape, lift)), 'pushed': 0., 'joined': [0, 0], 'neighbors': ['', ''], 'groove_rows': [None, None], 'line_names': ['', ''], 'mirror': False, 'carved': [], 'open_tip': True}


def hair_tie(name, knot, thickness=.022):
    c, axis, side, high, r = knot
    out = []
    for k, d in enumerate((-.012, .016)):
        a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 41), np.linspace(0, 2 * np.pi, 13), indexing='ij')
        R = r + .006 + thickness * np.cos(b)
        G = c + axis * d + (side * np.sin(a)[..., None] + high * np.cos(a)[..., None]) * R[..., None] + axis * (thickness * np.sin(b))[..., None]
        out.append({'name': f'hair_tie-{name}{k + 1}', 'group': 'hair_tie', 'kind': 'tie', 'grid': G, 'pushed': 0., 'joined': [0, 0], 'neighbors': ['', ''], 'groove_rows': [None, None], 'line_names': ['', ''], 'mirror': False, 'carved': [], 'open_tip': True})
    return out
