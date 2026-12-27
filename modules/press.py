"""Measures how far to press back the face and scalp under the hair. Runs without Blender

The edges of the figure's locks should lie on the scalp. Where a line runs inside the face, the face is fuller there than the figure's
It pushes only backward, so nothing changes in the face seen from the front. The eyes and the area around them are left alone
Out: press.json {"x": [...], "z": [...], "values": [[...]]}  head width = 1, distance to push back at each |x| and z
"""
import numpy as np
from scipy import ndimage as nd

grid_x, grid_z = np.linspace(0, .56, 57), np.linspace(-.8, .56, 137)


def measure(edges, head, eye=(.23, -.315, .18, .088), margin=.014, at_most=.17):
    """edges: 3D lines of the bangs and side locks. head: the scalp surface"""
    P = np.concatenate(edges)
    P = P[(P[:, 1] < -.02) & (P[:, 2] < .33) & (P[:, 2] > -.6) & (head.gap(P) < margin)]
    table = np.zeros((len(grid_z), len(grid_x)))
    if len(P):
        outer = head.meet(np.stack([P[:, 0], 0 * P[:, 0], P[:, 2]], 1), 1, -1)[:, 1]
        share = np.clip(P[:, 1] + margin - outer, 0, at_most)
        i, j = np.searchsorted(grid_z, P[:, 2]).clip(0, len(grid_z) - 1), np.searchsorted(grid_x, np.abs(P[:, 0])).clip(0, len(grid_x) - 1)
        density, total = np.zeros(table.shape), np.zeros(table.shape)
        np.add.at(density, (i, j), 1)
        np.add.at(total, (i, j), share)
        density, total = (nd.gaussian_filter(np.concatenate([m[:, ::-1], m], 1), 4)[:, len(grid_x):] for m in (density, total))
        table = nd.gaussian_filter(total / (density + .02 * density.max()), 2)
    Z, X = np.meshgrid(grid_z, grid_x, indexing='ij')
    d = np.hypot((X - eye[0]) / eye[2], (Z - eye[1]) / eye[3])
    table = table * np.clip((d - 1) / .35, 0, 1)
    return {'x': grid_x.round(4).tolist(), 'z': grid_z.round(4).tolist(), 'values': table.round(4).tolist()}


def move(V, table):
    """Pushes points back. The same math as in_blender/carve.py"""
    V = np.asarray(V, float).copy()
    x, z, values = (np.asarray(table[k], float) for k in ('x', 'z', 'values'))
    d = nd.map_coordinates(values, [np.interp(V[..., 2], z, np.arange(len(z))), np.interp(np.abs(V[..., 0]), x, np.arange(len(x)))], order=1)
    V[..., 1] += d * np.clip((.06 - V[..., 1]) / .16, 0, 1)
    return V
