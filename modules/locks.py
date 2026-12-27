"""Turns the extracted lines and the lock table into 3D ribbons. A ribbon is a left edge and a right edge on every row. Runs without Blender

Position comes from the front (or back) line, depth from the side line with the same name. Only lines without a partner take their depth from the support surface
Above the fork, the locks of a group share their edge points (one wide sheet). Below it each goes to its own tip
level: 'groups' = wide surfaces, not split up; 'split' = divided from where the groove starts; 'bundle' = divided from where a gap really shows, with the groove above it left as a shallow dent

One group in locks.json
  name, kind (bangs|side_lock|swept|tail), support (scalp|hair|tail_volume-..), side_strand (if true, left out at the groups level), lift, bulge (ratio to the width), mirror (one more on the other side)
  locks: from the left [{"name", "left": line name, "right": line name, "groove": y, "fork": y or null, "inner_grooves": [[place 0 to 1, from y], ...],
        "tuck": [left px, right px] (extra width under the neighbors), "root_taper": 0 to 1 (strands that sprout from a tail), "tips": divides the lower part of a wide sheet (branches),
        "tip": [front x, side x or null, y] for bangs built like seashells. left and right are grooves fanning out from the parting that end at the notch (fork). From there they meet at this tip}]
  shell: [{"locks": [name, ...], "bulge": px, "lift": {name: px}, "peak": .42}] ties a few neighboring locks into one seashell and swells only its inside. The outer edges and tips of the shell stay
        lift raises a lock that belongs on top evenly from the fork to the tip. 2 to 3px is enough. For a strand hanging in front in the side view, raise it by more than 10px and write the side x of its tip that much further back
        peak is the height that swells most. 0 is the root, 1 the tip. If the bangs come to a point low down when seen from the side, raise it to about .3
  center_line: line name. In a mirrored group, the line down the middle of the face. The two halves meet there as one ridge. Without it, a groove appears there
  grain: 0 to 2, 1 if left out. Strength of the ridges carved into the surface. If the outline is bumpy, lower it to about .3
  root_press: {line name: px, "default": px} presses roots toward the scalp. For roots that start under another lock, and for the parting
     groove and fork are borders with the neighbor on the right. If fork is null, they stay joined to the end
"""
import copy

import numpy as np
from scipy import ndimage as nd

from common import geometry

row_count, dense = 30, 160
min_gap = {'bangs': .014, 'side_lock': .012}  # at least this far from the scalp


class DepthMap:
    """The front surface learned from lines that have a partner. Smoothly gives how far it stands out from or sinks into the hair surface"""

    def __init__(self, pair_points, hull, both_sides=False):
        self.hull, self.both_sides = hull, both_sides  # both_sides: left and right were read separately. Otherwise the left is used for both
        self.P = np.array(pair_points, float).reshape(-1, 3)
        self._w = None

    @property
    def w(self):
        """Solved on first use. The fit makes a builder for every try but lends it the map of the round, so solving at once would be wasted"""
        if self._w is None:
            base_y = self._base(self.P[:, 0], self.P[:, 2])
            K = self._kernel(self.P[:, [0, 2]], self.P[:, [0, 2]])
            self._w = np.linalg.solve(K + .02 * np.eye(len(K)), self.P[:, 1] - base_y)
        return self._w

    @staticmethod
    def _kernel(A, B):
        d = (A[:, None] - B[None]) / [.10, .16]
        return np.exp(-.5 * (d ** 2).sum(2))

    def _base(self, x, z):
        return self.hull.meet(np.stack([x, 0 * x, z], -1), 1, -1)[:, 1]

    def __call__(self, x, z):
        x, z = np.asarray(x, float), np.asarray(z, float)
        y = self._base(x, z)
        if len(self.P):
            y = y + self._kernel(np.stack([x if self.both_sides else np.abs(x), z], 1), self.P[:, [0, 2]]) @ self.w
        return y


def _x_at_height(lines, z, scale):
    """Horizontal place of a line at given heights, nan where the line does not reach"""
    q = np.array(lines, float)
    zz = 1 - q[:, 1] / scale
    o = np.argsort(zz)
    v = np.interp(z, zz[o], q[o, 0])
    return np.where((z < zz.min() - .004) | (z > zz.max() + .004), np.nan, v)


def _side_depth(lines, z, scale):
    """An edge that rises from the parting and falls over is paired separately for the rising and falling part"""
    q = np.array(lines, float)
    crest, top_i = int(q[:, 1].argmin()), int(np.argmax(z))
    if crest < 3 or top_i < 3:
        return _x_at_height(lines, z, scale)
    rising, falling = _x_at_height(q[:crest + 1], z, scale), _x_at_height(q[crest:], z, scale)
    return np.where(np.arange(len(z)) <= top_i, rising, falling)


def _rise(lines):
    """How many px it rises above the root before it falls"""
    y = np.array(lines, float)[:, 1]
    return float(y[0] - y.min())


def above_scalp(P, scalp, margin, front_only=True):
    """The head in the picture differs from ours, so depth at the temples ends up inside the scalp. The whole strand is moved gently, not only the points that collide
    Bangs move only forward (they keep their place in the front view), side locks move outward from the scalp (moving them only forward would cover the eyes from the side)"""
    near_scalp = (np.linalg.norm(P, axis=1) < .75) & (P[:, 2] > -.45) & (P[:, 1] < .05)
    need, along = np.zeros(len(P)), geometry.unit(np.array([0, -1., 0]) + (0 if front_only else 1) * scalp.outward(P))
    for _ in range(4):  # first find how far each point has to go, then spread it out only once
        Q = P + need[:, None] * along
        need = need + np.where(near_scalp, np.maximum(margin - scalp.gap(Q), 0), 0) / np.maximum((scalp.outward(Q) * along).sum(1), .45)
    if len(P) > 1 and need.max() > 1e-4:
        width = len(P) // 8
        need = nd.gaussian_filter1d(nd.maximum_filter1d(need, width, mode='nearest'), width / 2, mode='nearest')
    return P + need[:, None] * along


def shifted_line(lines, shifts):
    """Shifts found by the fit: horizontal px at .3, .6 and .85 of the line. The root stays, and the end follows with the last value"""
    if not shifts:
        return lines
    q = np.array(lines, float)
    s = geometry.arc_length(q)
    q[:, 0] += np.interp(s, [0, .3, .6, .85, 1], [0, *shifts[:3], shifts[3] if len(shifts) > 3 else shifts[2]])
    return q


class Builder:
    def __init__(self, plan, lines, support, scale, fitted=None, raw_lines=False):
        self.raw_lines = raw_lines  # pressing the face uses lines not moved above the scalp. If they were moved, there would be nothing to press
        self.plan, self.support, self.scale = plan, support, scale
        self.lines = {v: {n: shifted_line(p, ((fitted or {}).get('shifts', {}).get(v, {})).get(n)) for n, p in items.items()} for v, items in lines['lines'].items()}
        right = self.lines.pop('side-right', {})
        self.lines['side'] = {**{n: np.array(p, float) * [-1, 1] + [1024, 0] for n, p in right.items()}, **self.lines.get('side', {})}  # from here on both sides are read alike
        self.on_right = set(right) - set(lines['lines'].get('side', {}))
        elsewhere = {d[k] for group in plan['groups'] if group.get('support', 'scalp') != 'scalp' for d in group['locks'] for k in ('left', 'right')}
        pairs = []
        for n, p in self.lines.get('front', {}).items():
            if n not in elsewhere and n in self.lines.get('side', {}):  # lines not used by any lock still teach depth
                q = geometry.resample(p, 14)
                z = 1 - q[:, 1] / scale
                y = (_x_at_height(self.lines['side'][n], z, scale) - 512) / scale
                m = np.isfinite(y)
                pairs += [[a if right else abs(a), b, c] for a, b, c in zip((q[m, 0] - 512) / scale, y[m], z[m])]
        for y, x in plan.get('front_outline', []):  # frontmost outline in the side picture = depth at the middle of the front
            pairs += [[0., (x - 512) / scale, 1 - y / scale], *([a, (x - 512) / scale + .012, 1 - y / scale] for a in ((.05, -.05) if right else (.05,)))]
        self.depth_map = DepthMap(pairs, support['hair'], bool(right))
        self.saved = {}

    def knot(self, name):
        """Place and axes of a hair tie"""
        m = self.plan['ties'][name]
        x, y, z = (m['place'][0] - 512) / self.scale, (m['place'][1] - 512) / self.scale, 1 - m['place'][2] / self.scale
        a, b = np.radians(m['pitch']), np.radians(m['yaw'])
        axis = np.array([np.sin(b) * np.cos(a), np.cos(b) * np.cos(a), np.sin(a)])
        side = np.array([np.cos(b), -np.sin(b), 0.])
        return np.array([x, y, z]), axis, side * m.get('flat', 1.), np.cross(side, axis), m['thickness'] / self.scale

    def tie_point(self, name, degrees):
        """A point on the tie. 0 top, 90 front, 180 bottom, 270 back"""
        c, axis, side, high, r = self.knot(name)
        a = np.radians(degrees)
        return c + r * (side * np.sin(a) + high * np.cos(a))

    def edge(self, name, support_name, cells):
        """One line in 3D, "dense" points from root to tip"""
        key = (name, support_name, cells.get('kind'))
        if key in self.saved:
            return self.saved[key]
        surface, scale = self.support[support_name], self.scale
        present = {v: self.lines[v][name] for v in ('front', 'back', 'side') if name in self.lines.get(v, {})}
        if not present:
            raise KeyError(f'"{name}" is not in lines.json. Add it to points.json and extract the lines again')
        horizontal = next((v for v in ('front', 'back') if v in present), None)
        if horizontal and cells.get('kind') == 'tail' and 'side' in present and _rise(present['side']) > 20:
            q = geometry.resample(present['side'], dense)  # a tail that rises well above the tie and falls over doubles back on itself in the back view. The side line gives the path, the back line the horizontal place
            z, k = 1 - q[:, 1] / scale, np.arange(dense)
            x = (_x_at_height(present[horizontal], z, scale) - 512) / scale * (1 if horizontal == 'front' else -1)
            m = np.isfinite(x)
            P = np.stack([np.interp(k, k[m], x[m]), (q[:, 0] - 512) / scale, z], 1)
        elif horizontal:
            q = geometry.resample(present[horizontal], dense)
            x, z = (q[:, 0] - 512) / scale * (1 if horizontal == 'front' else -1), 1 - q[:, 1] / scale
            if horizontal == 'front' and cells.get('support', 'scalp') == 'scalp':
                y0 = self.depth_map(x, z)
            else:
                sign = -1 if horizontal == 'front' else 1
                y0 = surface.meet(np.stack([x, 0 * x, z], 1), 1, sign)[:, 1]
            if 'side' in present and cells.get('kind') != 'bangs':  # bangs must lie on one front surface to be smooth. The side line was used to learn that surface
                y = (_side_depth(present['side'], z, scale) - 512) / scale
                m = np.isfinite(y)
                if m.any():  # heights hidden from the side continue with the depth of the support
                    k = np.arange(dense)
                    y = np.interp(k, k[m], (y - y0)[m]) + y0
                    y0 = y
            P = np.stack([x, y0, z], 1)
        else:
            q = geometry.resample(present['side'], dense)
            P = surface.meet(np.stack([0 * q[:, 0], (q[:, 0] - 512) / scale, 1 - q[:, 1] / scale], 1), 0, -1 if name in self.on_right else 1)
        if name == cells.get('center_line'):  # the line that meets the mirrored half must be exactly in the middle or a gap opens
            P[:, 0] = 0
        if not self.raw_lines and cells.get('support', 'scalp') == 'scalp' and cells.get('kind') in min_gap and horizontal == 'front':
            P = above_scalp(P, self.support['scalp'], min_gap[cells['kind']], cells['kind'] == 'bangs')
        d = self.plan.get('tied_lines', {}).get(name)
        if d:  # lines that end (tip) or start (root) at a tie
            tie, degrees, which_end = d
            g = self.tie_point(tie, degrees)
            rest = geometry.resample(P, 40)
            P = np.vstack([rest, g]) if which_end == 'tip' else np.vstack([g, rest])
            P = geometry.resample(P, 60)
            for _ in range(6):  # smooth the kink at the joint. Both ends stay
                P[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4
            P = geometry.resample(P, dense)
        self.saved[key] = P
        return P

    def build(self, level):
        out = []
        for group in self.plan['groups']:
            items = self.build_group(group, level)
            out += items
            if group.get('mirror'):
                out += [mirror(r) for r in items]
        for i, r in enumerate(out):
            r['index'] = i
        return out

    def build_group(self, group, level):
        if level == 'groups' and group.get('side_strand'):  # first see whether the shape stands up with large surfaces only
            return []
        sup = group.get('support', 'scalp')
        items = []
        for d in group['locks']:
            A, B = self.edge(d['left'], sup, group), self.edge(d['right'], sup, group)
            A, B = A.copy(), B.copy()
            if d.get('tip'):
                A, B = self.to_tip(A, B, d['tip'])
            side = geometry.unit(B - A + 1e-9)
            widen = geometry.smoothstep(np.linspace(0, 1, dense), .1, .35)[:, None] * (1 - geometry.smoothstep(np.linspace(0, 1, dense), .7, 1))[:, None] / self.scale
            tuck = d.get('tuck', [0, 0])  # extra width under the neighbors (px), so that no skin shows through gaps
            A, B = A - side * widen * tuck[0], B + side * widen * tuck[1]
            if d.get('root_taper'):  # a strand sprouting from the group has a pointed root too
                center, opening = (A + B) / 2, geometry.smoothstep(np.linspace(0, 1, dense), 0, d['root_taper'])[:, None]
                A, B = center + (A - center) * opening, center + (B - center) * opening
            items.append({**d, 'A': A, 'B': B})
        items = [s for d in items for s in branches(d, self.scale)]
        if level == 'split':
            items = [s for d in items for s in split_inner(d, self.scale)]
        n, R = len(items), group.get('row_count', row_count)
        K, groove_rows = [0] * (n + 1), [None] * (n + 1)
        along = [{k: geometry.arc_length(d[k]) for k in 'AB'} for d in items]
        for j in range(n - 1):  # upper part shared with the neighbor
            a, b = items[j], items[j + 1]
            groove, fork = a.get('groove'), a.get('fork')
            fork_y = fork if level != 'split' or groove is None else groove
            fa, fb = (_reach(P, fork_y, self.scale) if fork_y is not None else 1. for P in (a['B'], b['A']))
            if fa <= .03:
                continue
            K[j + 1] = int(np.clip(round(R * (fa + fb) / 2), 1, R - 1)) if fork_y is not None else R - 1
            u = np.linspace(0, 1, dense)
            P, Q = (_sample(e, u * f) for e, f in ((a['B'], fa), (b['A'], fb)))
            center = (P + Q) / 2
            for d, k, f in ((a, 'B', fa), (b, 'A', fb)):
                s = geometry.arc_length(d[k])
                high = np.stack([np.interp(np.minimum(s / f, 1), geometry.arc_length(center), center[:, c]) for c in range(3)], 1)
                miss = _sample(d[k], np.array([f]))[0] - center[-1]
                d[k] = np.where((s <= f)[:, None], high, d[k] - miss * (1 - geometry.smoothstep(s, f, min(f + .3, 1.001)))[:, None])
            items[j]['fB'], items[j + 1]['fA'] = fa, fb
            items[j]['shared_B'] = items[j + 1]['shared_A'] = center
            if groove is not None:
                groove_rows[j + 1] = int(np.clip(round(R * _reach(a['B'], groove, self.scale)), 0, R - 1))
        r = np.arange(R) / (R - 1)
        shells = {}
        for sheet in group.get('shell', []):
            inner = [d for d in items if d['name'] in sheet['locks'] or d['name'].rstrip('0123456789') in sheet['locks']]
            high, low = max(d['A'][0][2] for d in inner), min(d['A'][-1][2] for d in inner)
            for i, d in enumerate(inner):
                shells[d['name']] = [sheet['bulge'] / self.scale, i / len(inner), (i + 1) / len(inner), high, low, sheet.get('lift', {}).get(d['name'], 0) / self.scale, np.log(.5) / np.log(sheet.get('peak', .42))]
        out = []
        for i, d in enumerate(items):
            row = {}
            for k, j in (('A', i), ('B', i + 1)):
                f, kk = d.get('f' + k), K[j]
                if f is None or not kk:
                    q = r
                else:  # the same rows as the neighbor down to the fork, then on to its own tip
                    m = np.arange(R)
                    q = np.where(m <= kk, f * m / kk, f + (1 - f) * (m - kk) / max(R - 1 - kk, 1))
                row[k] = _sample(d[k], q)
                if f is not None and kk:  # on shared rows both locks have exactly the same points
                    row[k][:kk + 1] = _sample(d['shared_' + k], np.arange(kk + 1) / kk)
            A, B = row['A'], row['B']
            if not (group.get('kind') == 'swept' or d.get('open_tip')):
                end = (A[-1] + B[-1]) / 2
                A[-1] = B[-1] = end
                self.even_width(A, B, K[i], K[i + 1])
            w = np.linalg.norm(B - A, axis=1)
            carved = [] if level == 'split' else [[u, float(np.clip(_reach((A + B) / 2, y0, self.scale), 0, 1)), .92 if d.get('fork') is not None else .8] for u, y0 in d.get('inner_grooves', [])]
            out.append({'name': d['name'], 'group': group['name'], 'kind': group['kind'], 'color': d.get('color', group.get('color')), 'support': sup, 'left': A, 'right': B, 'width': w,
                      'joined': [K[i], K[i + 1]], 'neighbors': [items[i - 1]['name'] if K[i] else '', items[i + 1]['name'] if K[i + 1] else ''], 'groove_rows': [groove_rows[i], groove_rows[i + 1]], 'lift': float(d.get('lift', group.get('lift', .02))),
                      'bulge': float(d.get('bulge', group.get('bulge', .16))), 'cling': float(group.get('cling', 0 if sup == 'scalp' else 1)), 'release': group.get('release'), 'sprout': bool(d.get('root_taper')),
                      'root_press': [group.get('root_press', {}).get(d[k], group.get('root_press', {}).get('default', 0)) / self.scale for k in ('left', 'right')],
                      'shell': shells.get(d['name']), 'on_center': [d[k] == group.get('center_line') for k in ('left', 'right')],
                      'group_bulge': float(group.get('group_bulge', 0)), 'place': [i / n, (i + 1) / n], 'carved': carved, 'line_names': [d['left'], d['right']], 'tuck': d.get('tuck', [0, 0]), 'mirror': False, 'open_tip': bool(d.get('open_tip') or group.get('kind') == 'swept')})
        return out

    def to_tip(self, A, B, end):
        """Continues two grooves that ended at the notch smoothly to the tip of the lock. The grooves are shared with the neighbors, so the upper part is one sheet"""
        x, y_side, y = end
        x, z = (x - 512) / self.scale, 1 - y / self.scale
        points = np.array([x, (y_side - 512) / self.scale if y_side is not None else float(self.depth_map(np.array([x]), np.array([z]))[0]), z])
        points = above_scalp(points[None], self.support['scalp'], min_gap['bangs'])[0]
        flow = geometry.unit(points - (A[-1] + B[-1]) / 2)
        out = []
        for P in (A, B):
            rest = np.linalg.norm(points - P[-1])
            s = np.linspace(0, 1, 60)[1:, None]
            start_dir = geometry.unit(P[-1] - P[-12]) * rest * .35  # following the groove for long would swell the tip. Head for the tip right after the notch
            q = (2 * s ** 3 - 3 * s ** 2 + 1) * P[-1] + (s ** 3 - 2 * s ** 2 + s) * start_dir + (3 * s ** 2 - 2 * s ** 3) * points + (s ** 3 - s ** 2) * flow * rest
            out.append(geometry.resample(np.vstack([P, q]), dense))
        return out

    def even_width(self, A, B, ka, kb):
        """After the fork the width rises once, falls once and narrows toward the tip. Shared rows are left alone"""
        w = np.linalg.norm(B - A, axis=1)
        v = geometry.one_peak(w)
        k0 = max(ka, kb)
        rest = 1 - geometry.arc_length((A + B) / 2)  # narrow evenly over the last stretch so that the tip is not cut off like a chisel
        taper_len = max(min(.40, rest[k0] * .95), 1e-6)  # narrowing late looks blunt like a leaf, so narrow slowly from the fork
        v = np.minimum(v, np.interp(-taper_len, -rest, v) * (np.minimum(rest / taper_len, 1)) ** .95 + np.where(rest > taper_len, 9., 0))
        share = geometry.smoothstep(np.arange(len(w)), k0, k0 + 5) if k0 else np.ones(len(w))
        new = w + (v - w) * share
        c, h = (A + B) / 2, (B - A) / 2 * (new / np.maximum(w, 1e-9))[:, None]
        m = np.arange(len(w)) > k0 if k0 else np.ones(len(w), bool)
        A[m], B[m] = (c - h)[m], (c + h)[m]


def _sample(P, q):
    s = geometry.arc_length(P)
    return np.stack([np.interp(q, s, P[:, k]) for k in range(P.shape[1])], 1)


def _reach(P, y, scale):
    """Length until the picture height y is first reached, 0 to 1"""
    z = 1 - y / scale
    low = np.nonzero(P[:, 2] <= z)[0]
    return float(geometry.arc_length(P)[low[0]]) if len(low) else 1.


def branches(d, scale):
    """Divides only the lower part of a wide sheet into several tips. tips: [{"share": [u0, u1], "start": 0 to 1, "tip": [front x, side x, y], "taper": 1 to 3}]
    Each branch continues the flow above the division and then goes to its own tip. Give every branch its own start and tip, or it looks like a comb"""
    items = d.get('tips')
    if not items:
        return [d]
    u, out = np.linspace(0, 1, len(d['A'])), []
    for i, tip_spec in enumerate(items):
        a, b = tip_spec['share']
        A, B = d['A'] * (1 - a) + d['B'] * a, d['A'] * (1 - b) + d['B'] * b
        k = int(np.clip(round(tip_spec['start'] * (len(u) - 1)), 4, len(u) - 5))
        c = (A + B) / 2
        x, y_side, y = tip_spec['tip']
        end = np.array([(x - 512) / scale, (y_side - 512) / scale, 1 - y / scale])
        rest = np.linalg.norm(end - c[k])
        start_dir = geometry.unit(c[k] - c[k - 4]) * rest
        final_dir = geometry.unit(np.array(tip_spec.get('direction', (end - c[k]) / rest), float)) * rest
        m = int(np.clip(round(len(u) * rest / (rest + np.linalg.norm(np.diff(c[:k + 1], axis=0), axis=1).sum())), 20, len(u) - 20))
        s = np.linspace(0, 1, m + 1)[1:, None]
        q = (2 * s ** 3 - 3 * s ** 2 + 1) * c[k] + (s ** 3 - 2 * s ** 2 + s) * start_dir + (3 * s ** 2 - 2 * s ** 3) * end + (s ** 3 - s ** 2) * final_dir
        grain = geometry.unit(np.gradient(q, axis=0))
        h = np.repeat((B[k] - A[k])[None] / 2, len(q), 0)
        h = h - (h * grain).sum(1, keepdims=True) * grain * s  # the direction of the width turns with the flow
        h = h * (1 - s ** tip_spec.get('taper', 1.8))
        A, B = (np.vstack([geometry.resample(P[:k + 1], len(u) - m), q + which * h]) for P, which in ((A, -1), (B, 1)))
        join_y = float((1 - d['A'][k][2] * (1 - b) - d['B'][k][2] * b) * scale) if i < len(items) - 1 else None
        out.append({**copy.copy(d), 'name': f"{d['name']}{i + 1}", 'A': A, 'B': B, 'tips': None, 'groove': join_y - 30 if join_y else d.get('groove'), 'fork': join_y if join_y else d.get('fork')})
    return out


def split_inner(d, scale):
    """Divides a lock more finely along its inner grooves. The widest one goes to the end, the others stop a little earlier"""
    groove = sorted(d.get('inner_grooves', []))
    if not groove:
        return [d]
    place = [0, *(g[0] for g in groove), 1]
    big = int(np.argmax(np.diff(place)))
    out, u = [], np.linspace(0, 1, len(d['A']))
    for i, (a, b) in enumerate(zip(place, place[1:])):
        A, B = d['A'] * (1 - a) + d['B'] * a, d['A'] * (1 - b) + d['B'] * b
        if i != big:
            L = .90 - .05 * (abs(i - big) - 1)
            A, B = _sample(A, u * L), _sample(B, u * L)
        c = (A + B) / 2
        h = (B - A) / 2 * (1 - geometry.smoothstep(u, .55, 1) ** 1.2)[:, None]
        out.append({**copy.copy(d), 'name': f"{d['name']}{i + 1}", 'A': c - h, 'B': c + h, 'inner_grooves': [],
                  'groove': groove[i][1] if i < len(groove) else d.get('groove'), 'fork': groove[i][1] if i < len(groove) else d.get('fork')})
    return out


def mirror(r):
    """Moves it to the character's right and adds -mirror to the name"""
    flip = lambda P: P * [-1, 1, 1]
    sup = r['support'] + '-mirror' if r['support'].startswith('tail_volume') else r['support']
    return {**r, 'name': r['name'] + '-mirror', 'group': r['group'] + '-mirror', 'support': sup, 'left': flip(r['right']), 'right': flip(r['left']), 'joined': r['joined'][::-1], 'neighbors': [n and n + '-mirror' for n in r['neighbors'][::-1]], 'groove_rows': r['groove_rows'][::-1],
            'place': [1 - r['place'][1], 1 - r['place'][0]], 'on_center': r['on_center'][::-1], 'shell': r['shell'] and [r['shell'][0], 1 - r['shell'][2], 1 - r['shell'][1], *r['shell'][3:]], 'carved': [[1 - u, a, b] for u, a, b in r['carved']], 'line_names': r['line_names'][::-1], 'tuck': r['tuck'][::-1], 'root_press': r['root_press'][::-1], 'mirror': True}
