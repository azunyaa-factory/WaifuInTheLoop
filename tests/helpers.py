"""Small fake data for the tests. Needs no pictures and no Blender"""
import numpy as np

from common.surfaces import n_angles, n_elevations, RoundSurface


def ball(r=.5):
    return RoundSurface(np.full((n_angles, n_elevations), r))


def support():
    return {'scalp': ball(.5), 'hair': ball(.56)}


def lines():
    """Two locks hanging over the forehead. The groove between them is shared down to y 200"""
    curve = lambda *p: np.stack([np.interp(np.linspace(0, 1, 60), np.linspace(0, 1, len(p)), [q[k] for q in p]) for k in (0, 1)], 1).tolist()
    return {'lines': {'front': {'p': curve((480, 150), (440, 220), (450, 330)), 'q1': curve((500, 150), (495, 220), (450, 330)), 'q2': curve((500, 150), (495, 220), (560, 330)), 'r': curve((520, 150), (560, 220), (560, 330))}}}


def plan(**more):
    return {'format': 'locks/1', 'outline': {}, 'groups': [{'name': 'front', 'kind': 'bangs', 'lift': .03, 'bulge': .1,
            'locks': [{'name': 'left', 'left': 'p', 'right': 'q1', 'groove': 180, 'fork': 220}, {'name': 'right', 'left': 'q2', 'right': 'r'}], **more}]}


def strip(x0, x1, y=-.6, z0=.3, z1=-.3, name='strip', R=20, C=11, end=None):
    """One straight strip facing the front"""
    u, t = np.linspace(0, 1, C), np.linspace(0, 1, R)
    a, b = np.full(R, x0, float), np.full(R, x1, float)
    if end is not None:
        a, b = a + (end - a) * t ** 3, b + (end - b) * t ** 3
    G = np.stack([a[:, None] * (1 - u) + b[:, None] * u, np.full((R, C), y, float), np.repeat((z0 + (z1 - z0) * t)[:, None], C, 1)], -1)
    return {'name': name, 'group': name, 'kind': 'bangs', 'grid': G, 'pushed': 0., 'detached_at': 0, 'joined': [0, 0], 'neighbors': ['', ''], 'groove_rows': [None, None],
            'line_names': ['', ''], 'tuck': [0, 0], 'mirror': False, 'carved': [], 'open_tip': end is None}
