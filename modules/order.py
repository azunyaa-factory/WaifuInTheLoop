"""Enforces which lock is on top and where it tucks under. Runs without Blender

In: order.json {"relations": [{"top": "short_side", "bottom": "long_side", "range": [picture y, picture y] or null, "view": "front" or null, "who": "person" | "AI", "words": "..."}]}
There are no global layer numbers. The order is written per pair and per height range, so a lock can cover another higher up and tuck under it lower down
A group name works too (all locks in it). What the person said comes before what the AI read

solve          raises from or lowers toward the scalp only the overlapping rows in the wrong order, and gives a height for every row
find_flipped   finds places in the built surfaces that contradict what was said. Any found means it does not pass
current        for each overlapping pair, which is on top and where they pierce each other. Pierced pairs are questions for the person
"""
import numpy as np
from scipy import ndimage as nd

from common import geometry

clearance, far_side, high_limit, low_limit = 2., 26., .075, -.05  # distance between top and bottom (px), distance that means the other side of the head, limits of the heights


def expand(all_relations, surfaces):
    """Expands group names into locks. For the same pair and range, only what the person said is kept"""
    name = [m['name'] for m in surfaces]
    members = lambda n: [n] if n in name else [m['name'] for m in surfaces if m['group'] == n] or [k for k in name if k[:-1] == n and k[-1].isdigit()]
    out, unknown = [], []
    for r in all_relations:
        above, below = members(r['top']), members(r['bottom'])
        if not above or not below:
            unknown.append(r['top'] if not above else r['bottom'])
        out += [{**r, 'top': a, 'bottom': b} for a in above for b in below if a != b]
        if not r['top'].endswith('-mirror') and not r['bottom'].endswith('-mirror'):  # the same goes for the mirrored side. Heights are the same in the front and side views
            mirrored = [(a + '-mirror' if a + '-mirror' in name else a, b + '-mirror' if b + '-mirror' in name else b, (a, b)) for a in above for b in below if a != b]
            out += [{**r, 'top': a, 'bottom': b, 'view': None if r.get('view') == 'side' else r.get('view')} for a, b, old in mirrored if a.endswith('-mirror') and b.endswith('-mirror')]

    spoken = [r for r in out if r.get('who') == 'person']
    rest = []
    for r in out:
        if r.get('who') == 'person':
            continue
        spans = [tuple(r.get('range') or (0, 1024))]  # cut out the heights the person spoke about
        for u in spoken:
            if {u['top'], u['bottom']} == {r['top'], r['bottom']}:
                p, q = u.get('range') or (0, 1024)
                spans = [c for a, b in spans for c in ((a, min(b, p)), (max(a, q), b)) if c[1] - c[0] > 4]
        rest += [r] if spans == [tuple(r.get('range') or (0, 1024))] else [{**r, 'range': list(c)} for c in spans]
    out = spoken + rest
    return out, sorted(set(unknown))


def loops(all_relations):
    """Finds statements that cannot all hold, such as a over b, b over c and c over a"""
    out = []
    for y in range(150, 860, 10):
        by_name = {}
        for r in all_relations:
            a, b = r.get('range') or [0, 9999]
            if a <= y < b:
                by_name.setdefault(r['top'], set()).add(r['bottom'])
        mark = {}

        def visit(n, path):
            mark[n] = 1
            for m in by_name.get(n, ()):
                if mark.get(m) == 1:
                    out.append(tuple(path[path.index(m):]) if m in path else (n, m))
                elif not mark.get(m):
                    visit(m, path + [m])
            mark[n] = 2
        for n in list(by_name):
            if not mark.get(n):
                visit(n, [n])
    return sorted(set(out))


def _overlap(a, b, grow=1):
    """Cells where two pieces overlap. Grows them by one cell to see neighbors that barely miss each other. (y, x, depth a, depth b, values a, values b). values = row, how much the outside shows, column 0 to 1"""
    (ax, ay, ad, av), (bx, by, bd, bv) = a, b
    if not ad.size or not bd.size:
        return None
    x0, y0, x1, y1 = max(ax, bx) - grow, max(ay, by) - grow, min(ax + ad.shape[1], bx + bd.shape[1]) + grow, min(ay + ad.shape[0], by + bd.shape[0]) + grow
    if x1 <= x0 or y1 <= y0:
        return None

    def crop(x, y, d, v):
        D, V = np.full((y1 - y0, x1 - x0), np.inf, np.float32), np.zeros((y1 - y0, x1 - x0, 3), np.float32)
        spot = [max(x, x0), max(y, y0), min(x + d.shape[1], x1), min(y + d.shape[0], y1)]
        s = np.s_[spot[1] - y0:spot[3] - y0, spot[0] - x0:spot[2] - x0]
        t = np.s_[spot[1] - y:spot[3] - y, spot[0] - x:spot[2] - x]
        D[s], V[s] = d[t], v[t]
        if grow:
            i = nd.distance_transform_edt(~np.isfinite(D), return_distances=True, return_indices=True) if np.isfinite(D).any() else None
            if i is not None:
                dist, (iy, ix) = i
                m = (dist > 0) & (dist <= grow + .5)
                D[m], V[m] = D[iy[m], ix[m]], V[iy[m], ix[m]]
        return D, V
    (A, Av), (B, Bv) = crop(ax, ay, ad, av), crop(bx, by, bd, bv)
    m = np.isfinite(A) & np.isfinite(B) & (Av[..., 1] > .12) & (Bv[..., 1] > .12)  # only where both show their outside. Seen from the inside, the order is reversed
    if not m.any():
        return None
    y, x = np.nonzero(m)
    return y + y0, x + x0, A[m], B[m], Av[m], Bv[m]


def _layer(board, surface, view):
    """A piece with, for every cell, its row, how much of the outside shows and how far it is from the left edge"""
    G = surface['grid']
    row, cells = np.meshgrid(np.arange(len(G)), np.linspace(0, 1, G.shape[1]), indexing='ij')
    return board.piece(surface, view, np.stack([row, geometry.normals(G) @ geometry.toward_viewer(view), cells], -1))


def _views(r, board):
    return [r['view']] if r.get('view') else geometry.scored_on(board)


def _judged(r, overlap, zoom, by_name):
    """Cells at the stated height, not on the other side of the head, and not on rows where the two are joined as one sheet"""
    y, x, A, B, Av, Bv = overlap
    a, b = r.get('range') or [0, 9999]
    m = (y / zoom >= a) & (y / zoom <= b) & ((np.abs(A - B) < far_side) | bool(r.get('view')))
    if not r.get('view'):  # surfaces seen at a slant are not judged in that view. Another view faces them
        facing = .7 if 'bangs' in (by_name[r['top']]['kind'], by_name[r['bottom']]['kind']) else .45  # judging bangs from the side would lift the middle sheet forward
        m &= (Av[:, 1] > facing) & (Bv[:, 1] > facing)
    lock_a = by_name[r['top']]
    if r['bottom'] in lock_a['neighbors']:
        m &= Av[:, 0] > lock_a['joined'][lock_a['neighbors'].index(r['bottom'])] + 2
    return m


def solve(make_surfaces, board, all_relations, row_counts, scalp, rounds=14):
    """make_surfaces(heights) → surfaces. board: anything with the same piece() as match.Board. scalp: a support surface. (heights, surfaces)
    The lower lock goes down only until it touches the scalp. The upper lock rises for the rest"""
    heights = {n: np.zeros((k, 3)) for n, k in row_counts.items()}
    surfaces = make_surfaces(heights)
    used = {n for r in all_relations for n in (r['top'], r['bottom'])}
    for turn in range(rounds):
        piece = {}
        by_name = {m['name']: m for m in surfaces}
        rise, sink = {n: np.zeros_like(h) for n, h in heights.items()}, {n: np.zeros_like(h) for n, h in heights.items()}
        left_over = {n: np.maximum(scalp.gap(by_name[n]['grid'][:, [0, by_name[n]['grid'].shape[1] // 2, -1]]) - .012, 0) for n in used}
        wrong_count = 0
        for r in all_relations:
            for v in _views(r, board):
                for n in (r['top'], r['bottom']):
                    if (n, v) not in piece:
                        piece[n, v] = _layer(board, by_name[n], v)
                overlap = _overlap(piece[r['top'], v], piece[r['bottom'], v])
                if overlap is None:
                    continue
                m = _judged(r, overlap, board.zoom, by_name)
                need = (overlap[2] - overlap[3] + clearance)[m]
                if not (need > .2).any():
                    continue
                wrong_count += int((need > .2).sum())
                force = np.clip(need, 0, 24) / board.scale
                k = np.clip(np.round(overlap[5][m][:, 0]).astype(int), 0, len(heights[r['bottom']]) - 1)
                spot = left_over[r['bottom']][k, np.clip(np.round(overlap[5][m][:, 2] * 2).astype(int), 0, 2)]
                to_sink = np.minimum(force * .5, spot)
                for n, values, table, force in ((r['top'], overlap[4][m], rise, force - to_sink), (r['bottom'], overlap[5][m], sink, to_sink)):
                    k = np.clip(np.round(values[:, 0]).astype(int), 0, len(heights[n]) - 1)
                    u = np.clip(values[:, 2], 0, 1) * 2
                    for c in range(3):  # raise and lower only the overlapping edge, so that the whole lock does not float
                        np.maximum.at(table[n], (k, np.full(len(k), c)), force * np.clip(1.2 - np.abs(u - c), 0, 1))
        if not wrong_count:
            break
        for n in used:
            d = rise[n] - sink[n]
            if d.any():
                h = heights[n] + d
                slope = np.abs(np.arange(len(h))[:, None] - np.arange(len(h))[None]) * (1.1 / board.scale)
                raised, lowered = ((np.maximum(q, 0)[None] - slope[..., None]).max(1).clip(0) for q in (h, -h))  # rows above and below a raised place follow at a slope
                heights[n] = np.clip(nd.gaussian_filter1d(raised - lowered, 1.2, axis=0, mode='nearest'), low_limit, high_limit)
        surfaces = make_surfaces(heights)
    return heights, surfaces


def find_flipped(surfaces, board, all_relations, tolerance=1.):
    """Places that contradict what was said. [{top, bottom, view, cells (px²), share, place, who}]. share = reversed part of the overlap"""
    by_name = {m['name']: m for m in surfaces}
    piece, out = {}, []
    for r in all_relations:
        for v in _views(r, board):
            for n in (r['top'], r['bottom']):
                if (n, v) not in piece:
                    piece[n, v] = _layer(board, by_name[n], v)
            overlap = _overlap(piece[r['top'], v], piece[r['bottom'], v], 0)
            if overlap is None:
                continue
            m = _judged(r, overlap, board.zoom, by_name)
            wrong = m & (overlap[2] - overlap[3] > tolerance)
            cells = int(wrong.sum() / board.zoom ** 2)
            if cells >= 24 and wrong.sum() > .04 * m.sum():
                out.append({'top': r['top'], 'bottom': r['bottom'], 'view': v, 'cells': cells, 'share': round(float(wrong.sum() / m.sum()), 2),
                          'place': [int(np.median(overlap[1][wrong]) / board.zoom), int(np.median(overlap[0][wrong]) / board.zoom)], 'who': r.get('who', 'AI')})
    return out


def current(surfaces, board, all_relations=(), at_least=60):
    """For each overlapping pair [{a, b, view, cells, a_over (0 to 1), range, said}]. If a_over is neither 0 nor 1, they pierce each other"""
    said = {frozenset((r['top'], r['bottom'])) for r in all_relations}
    shown = [m for m in surfaces if m['kind'] not in ('under', 'tie')]
    out = []
    for v in geometry.scored_on(board):
        layers = [_layer(board, m, v) for m in shown]
        for i, a in enumerate(shown):
            for j in range(i + 1, len(shown)):
                b = shown[j]
                if a['mirror'] != b['mirror'] or a['group'] == b['group'] and a['kind'] in ('swept', 'tail'):  # neighbors in one sheet are not asked about
                    continue
                overlap = _overlap(layers[i], layers[j], 0)
                if overlap is None:
                    continue
                y, x, A, B, *_ = overlap
                m = (np.abs(A - B) < far_side) & (overlap[4][:, 1] > .45) & (overlap[5][:, 1] > .45)
                cells = int(m.sum() / board.zoom ** 2)
                if cells < at_least:
                    continue
                out.append({'a': a['name'], 'b': b['name'], 'view': v, 'cells': cells, 'a_over': round(float((A < B)[m].mean()), 2),
                          'range': [int(np.percentile(y[m], 3) / board.zoom), int(np.percentile(y[m], 97) / board.zoom)], 'said': frozenset((a['name'], b['name'])) in said})
    return out


def pierced_pairs(rows, at_least=150):
    """Places where a pair nobody has spoken about crosses through each other"""
    return [r for r in rows if not r['said'] and .15 < r['a_over'] < .85 and r['cells'] >= at_least and '-mirror' not in r['a'] + r['b']]
