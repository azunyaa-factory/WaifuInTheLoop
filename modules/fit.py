"""Shifts the extracted lines sideways a few px at a time until the match score stops rising. Runs without Blender

Only three knots of each line move, at .3, .6 and .85. First all three together, then one by one. Root and tip stay, so a C or S stays one. Moving away from what was read in the figure costs points
Chasing only the match makes locks thicker as they fill gaps, so it also takes a function (thick_penalty) that takes points off for getting thicker
It does not know how locks are built. It takes a function that builds them
"""
import numpy as np

from common import geometry

cost_per_px, limit = .00012, 9.


def _penalty(shifts):
    return cost_per_px * sum(abs(x) for items in shifts.values() for k in items.values() for x in k)


def one_round(make_surfaces, lines_by_group, board, score, thick_penalty, allowed, shifts, stride=2., resting=None):
    """make_surfaces(group name, shifts) → the surfaces of that group. lines_by_group: {group: [(view, line name)]}. (new shifts, score before, score after)
    allowed(view, line name, knots): is the shifted line still a single C or S
    resting: knots that did not improve in either direction in the last round. They are not tried again while the stride stays the same"""
    views = geometry.scored_on(board)
    resting = set() if resting is None else resting
    shifts = {v: {n: list(k) for n, k in items.items()} for v, items in shifts.items()}
    surface = {d: make_surfaces(d, shifts) for d in lines_by_group}
    piece = {d: [{v: board.piece(m, v) for v in views} for m in items] for d, items in surface.items()}

    def score_with(others, own):
        table = {}
        for v in views:
            depth, owner = others[v]
            table[v] = restack(board, [c[v] for c in own], depth, owner)
        return score(board.measure(table))
    initial = None
    for d, line_sets in lines_by_group.items():
        others = {v: board.stack([c[v] for e, items in piece.items() if e != d for c in items], v) for v in views}
        raw = score_with(others, piece[d])
        initial = raw if initial is None else initial
        current = raw - _penalty(shifts) - thick_penalty(surface[d])
        for v, n in line_sets:
            for k in ((0, 1, 2), (0,), (1,), (2,)):  # moving only one at a time, small strides vanish inside a pixel and no improvement shows
                if (stride, v, n, k) in resting:
                    continue
                for which in (stride, -stride):
                    old = shifts.setdefault(v, {}).setdefault(n, [0., 0., 0.])
                    new_values = [x + which * (i in k) for i, x in enumerate(old)]
                    if max(map(abs, new_values)) > limit:
                        continue
                    shifts[v][n] = new_values
                    if not allowed(v, n, shifts[v][n]):
                        shifts[v][n] = old
                        continue
                    new_surfaces = make_surfaces(d, shifts)
                    new_pieces = [{w: board.piece(m, w) for w in views} for m in new_surfaces]
                    new_raw = score_with(others, new_pieces)
                    new = new_raw - _penalty(shifts) - thick_penalty(new_surfaces)
                    if new > current + 1e-5:
                        current, raw, piece[d] = new, new_raw, new_pieces
                        break
                    shifts[v][n] = old
                else:
                    resting.add((stride, v, n, k))
    shifts = {v: {n: k for n, k in items.items() if any(k)} for v, items in shifts.items()}
    return shifts, initial, raw


def restack(board, pieces, depth, owner):
    """Stacks one group again on top of the rest, which is already stacked. It only needs to know whether a cell is hair"""
    present = owner >= 0
    present, depth = present.copy(), depth.copy()
    for x, y, d, _ in pieces:
        if d.size:
            spot = np.s_[y:y + d.shape[0], x:x + d.shape[1]]
            in_front = d < depth[spot]
            present[spot][in_front], depth[spot][in_front] = True, d[in_front]
    return np.where(present, 0, -1)
