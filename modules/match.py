"""Measures how much the built hair overlaps the figure's hair. Runs without Blender. Use it only to find what is off, and judge improvement by eye"""
import numpy as np

from common import geometry, raster


class Board:
    """Paints the depth of the face once and compares many times"""

    def __init__(self, triangles, cell_sets, scale, zoom=.5, around_box=(375, 150, 650, 545)):
        self.scale, self.zoom, self.side_px = scale, zoom, int(geometry.size * zoom)
        self.face = {v: raster.paint_triangles(geometry.project(triangles, v, scale), self.side_px, self.side_px, zoom) for v in cell_sets}
        step = int(round(1 / zoom))
        self.cells = {v: (hair[step // 2::step, step // 2::step], seen[step // 2::step, step // 2::step]) for v, (hair, seen) in cell_sets.items()}
        self.around = tuple(int(c * zoom) for c in around_box)

    def piece(self, surface, view, extra=None):
        return raster.paint_one(geometry.project(surface['grid'], view, self.scale), self.side_px, self.side_px, self.zoom, extra)

    def stack(self, pieces, view):
        """(depth, which one is in front)"""
        return raster.gather(pieces, self.side_px, self.side_px, self.face[view])

    def measure(self, owners):
        out = {}
        for v, owner in owners.items():
            hair, seen = self.cells[v]
            mine = owner >= 0
            ratio = lambda s: float((mine[s] & hair[s] & seen[s]).sum() / max(((mine[s] | hair[s]) & seen[s]).sum(), 1))
            out[v] = ratio(np.s_[:, :])
            if v == 'front':
                x0, y0, x1, y1 = self.around
                out['face_area'] = ratio(np.s_[y0:y1, x0:x1])
        return out


def score(table):
    """The one number the fit raises. The front comes first. 45° is left out because the figure's angle is not exact"""
    side = (table['side'] + table.get('side-right', table['side'])) / 2
    return .35 * table['face_area'] + .30 * table['front'] + .20 * side + .15 * table['back']


def measure(surfaces, board):
    return board.measure({v: board.stack([board.piece(m, v) for m in surfaces], v)[1] for v in board.cells})
