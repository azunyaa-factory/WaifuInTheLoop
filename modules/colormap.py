"""Reads the picture in which every lock has its own color. It is the basis for where to divide locks. Runs without Blender

In: a picture painted in the same 2×2 layout as the figure, unfolded into views
Out: colormap.npz {"cells-VIEW": which piece each cell belongs to (0 is none), "name": the view of each piece, "color": the color of each piece}
borders(...)       lines where pieces meet. Line extraction follows them together with the grooves
color_shares(...)  for each built lock, how much of what shows lies inside one piece. A low share means the lock's border disagrees with the color map
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd


def split_colors(image, at_least=90, similar=26):
    """Takes off one color at a time, starting with the most common. Cells under black lines go to the nearest piece"""
    A = np.asarray(image.convert('RGB'), float)
    big, small = A.max(2), A.min(2)
    rest = (big - small > 42) & (big > 80)
    table, n = np.zeros(rest.shape, int), 0
    cells = (A // 16).astype(int) @ [256, 16, 1]
    for _ in range(80):
        counts = np.bincount(cells[rest], minlength=4096)
        if counts.max() < 40:
            break
        near = rest & (np.abs(A - np.median(A[rest & (cells == counts.argmax())], 0)).max(2) < similar)
        rest &= ~near
        L, m = nd.label(near)
        areas = np.bincount(L.ravel(), minlength=m + 1)
        areas[0] = 0
        new = np.zeros(m + 1, int)
        big_ones = np.nonzero(areas >= at_least)[0]
        new[big_ones] = np.arange(n + 1, n + 1 + len(big_ones))
        table, n = np.where(near, new[L], table), n + len(big_ones)
    parent = list(range(n + 1))  # where touching colors blend into each other (a gradient), they are one piece

    def find_root(k):
        while parent[k] != k:
            k = parent[k]
        return k
    for axis in (0, 1):
        a, b = (np.moveaxis(table, axis, 0)[s] for s in (np.s_[:-3], np.s_[3:]))
        x, y = (np.moveaxis(A, axis, 0)[s] for s in (np.s_[:-3], np.s_[3:]))
        m = (a != b) & (a > 0) & (b > 0)
        pairs, index, count = np.unique(np.stack([a[m], b[m]], 1), axis=0, return_inverse=True, return_counts=True)
        diff = np.abs(x[m] - y[m]).max(1)
        for i, (p, q) in enumerate(pairs):
            if count[i] >= 8 and np.median(diff[index.ravel() == i]) < 34:
                parent[find_root(p)] = find_root(q)
    table = np.array([find_root(k) for k in range(n + 1)])[table]
    dist, (y, x) = nd.distance_transform_edt(table == 0, return_indices=True)
    inner = nd.binary_fill_holes(nd.binary_closing(table > 0, iterations=3)) & (dist < 9)
    table = np.where(inner, table[y, x], table)
    left_over, new = np.unique(table, return_inverse=True)
    new = new.reshape(table.shape) + (0 if left_over[0] == 0 else 1)
    return new, [np.median(A[new == k], 0) for k in range(1, new.max() + 1)]


def read(images):
    out, name, colors = {}, [], []
    for v, g in images.items():
        L, color = split_colors(g)
        out['cells-' + v] = np.where(L > 0, L + len(name), 0).astype(np.int32)
        name += [v] * len(color)
        colors += color
    return {**out, 'name': np.array(name), 'color': np.array(colors, float).reshape(-1, 3)}


def borders(data, v):
    """Borders between pieces, 0 to 1. 1 in the middle and half of that 2px to the side"""
    L = data['cells-' + v]
    row = np.zeros(L.shape, bool)
    row[:, 1:] |= L[:, 1:] != L[:, :-1]
    row[1:] |= L[1:] != L[:-1]
    dist = nd.distance_transform_edt(~row)
    return np.exp(-.5 * (dist / 1.7) ** 2)


def align(data, hair_by_view, width=12):
    """{view: (number of pieces, px to move for the best overlap with the figure's hair)}"""
    out = {}
    for v, hair in hair_by_view.items():
        L = data['cells-' + v] > 0
        a, b = hair[::2, ::2], L[::2, ::2]
        _, far = max(((a & np.roll(b, (y, x), (0, 1))).sum(), (abs(x) + abs(y)) * -2) for y in range(-width // 2, width // 2 + 1) for x in range(-width // 2, width // 2 + 1))
        out[v] = int((data['name'] == v).sum()), -int(far)
    return out


def color_shares(data, owners, names, at_least=.35):
    """owners: {view: which lock each cell belongs to}. The share of the piece that fills most of each lock. Crossing into neighboring pieces lowers it"""
    row = []
    for v, owner in owners.items():
        L = data['cells-' + v]
        step = L.shape[0] // owner.shape[0]
        L = L[step // 2::step, step // 2::step]
        for i, n in enumerate(names):
            c = L[owner == i]
            if c.size < 60:
                continue
            c = c[c > 0]
            if c.size < 60:
                continue
            counts = np.bincount(c)
            k = int(counts.argmax())
            row.append({'name': n, 'view': v, 'share': round(float(counts[k] / c.size), 2), 'piece': k, 'cells': int(c.size)})
    return row


def draw(data, images, v, cells, path, zoom=4):
    """Draws the color map borders over the figure. Look at it together with the ruler when marking points"""
    x0, y0, x1, y1 = cells
    A = np.asarray(images[v].convert('RGB'), float) * .75 + 64
    L = data['cells-' + v]
    A = np.where((L > 0)[..., None], A * .7 + np.vstack([[0, 0, 0], data['color']])[L] * .3, A)
    A = np.where((borders(data, v) > .8)[..., None], [30, 30, 200], A)
    g = Image.fromarray(A.clip(0, 255).astype('uint8')).crop(cells).resize(((x1 - x0) * zoom, (y1 - y0) * zoom), 3)
    d = ImageDraw.Draw(g)
    for x in range(-(-x0 // 20) * 20, x1, 20):
        d.line([((x - x0) * zoom, 0), ((x - x0) * zoom, 6 if x % 100 else 14)], fill=(200, 0, 0))
        d.text(((x - x0) * zoom + 2, 8), str(x), fill=(200, 0, 0))
    for y in range(-(-y0 // 20) * 20, y1, 20):
        d.line([(0, (y - y0) * zoom), (6 if y % 100 else 14, (y - y0) * zoom)], fill=(200, 0, 0))
        d.text((9, (y - y0) * zoom - 5), str(y), fill=(200, 0, 0))
    g.save(path, quality=90)
