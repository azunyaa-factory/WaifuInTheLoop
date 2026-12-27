"""Splits the figure picture (one sheet) into views and finds the hair cells. Runs without Blender

In: figure.jpg. 2×2 = front, 45°, side, back. 3×2 = front, 45°, side, back, right side, right 45° (for hair that differs on the left and right)
Out: pictures/pictures.json, front.png ... (1024, center of the head at (512, scale)), hair-front.png ... (white is hair), seen-front.png ... (cells that can be compared)
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as nd

from common import formats
from common.geometry import layouts, sheet, views, size


def layout(image, name=None):
    if name:
        return name
    ratio = image.size[1] / image.size[0]
    return 'tall' if ratio > 1.15 else 'six' if ratio < .9 else 'short'


def unfold(image, i, name):
    width, upper, scale = layouts[name]
    across = sheet(name)[0]
    w, h = image.size[0] / across, image.size[1] / 2
    k = w / width / scale
    cells = image.crop((round(i % across * w), round(i // across * h), round(i % across * w + w), round(i // across * h + h)))
    cells.paste(cells.getpixel((8, 8)), (0, 0, cells.size[0], 7))  # the seam with the next cell
    return cells.transform((size, size), Image.AFFINE, (k, 0, w / 2 - 512 * k, 0, k, (upper - 1) * scale * k), Image.BICUBIC, fillcolor=cells.getpixel((4, 4)))


def not_background(image):
    A = np.asarray(image.convert('RGB'), float)
    corners = [np.median(A[y:y + 60, x:x + 60].reshape(-1, 3), 0) for y in (4, 960) for x in (4, 960)]
    v = np.linspace(0, 1, size)[:, None]
    upper, lower = corners[0] * (1 - v) + corners[1] * v, corners[2] * (1 - v) + corners[3] * v
    backdrop = upper[None] * (1 - v[..., None]) + lower[None] * v[..., None]
    return np.abs(A - backdrop).max(2) > 16


def find_hair(images, scale, more_colors=()):
    """Learns the hair color above the forehead and the skin color on the cheeks to tell them apart. Unclear cells (clothes, eyes, shade) are not compared
    more_colors: other colors in the hair, such as dyed ends [[r, g, b], ...]"""
    denoised = {v: np.asarray(g.filter(ImageFilter.MedianFilter(5)), float) for v, g in images.items()}
    cells = lambda x0, x1, z1, z0: np.s_[int((1 - z1) * scale):int((1 - z0) * scale), int(512 + x0 * scale):int(512 + x1 * scale)]
    pick = lambda A, qs: A[np.argsort(A.sum(1), kind='stable')[[int(q * (len(A) - 1)) for q in qs]]]
    hair = pick(denoised['front'][cells(-.25, .25, .40, .12)].reshape(-1, 3), (.03, .15, .35, .6, .85, .97))
    hair = np.vstack([hair, *(np.array(c, float)[None] * k for c in more_colors for k in (.6, .8, 1))])
    skin = pick(denoised['front'][cells(-.12, .12, -.44, -.56)].reshape(-1, 3), (.05, .3, .6, .95))
    hue = lambda C: C / (C.sum(-1, keepdims=True) + 1e-6)
    color_dist = lambda A, items: np.min([np.abs(hue(A) - hue(c)).sum(2) * 260 + np.abs(A.sum(2) - c.sum()) * .05 for c in items], 0)
    morph = lambda M, *steps: _morph(M, steps)
    Y, X = np.mgrid[:size, :size]
    x, z = (X + .5 - 512) / scale, 1 - (Y + .5) / scale
    out = {}
    for v, A in denoised.items():
        a = np.radians(views[v])
        eye = np.zeros(X.shape, bool)
        if v != 'back':
            for s in (-.235, .235):
                eye |= ((x - s * np.cos(a) + .42 * np.sin(a)) / (.06 + .13 * np.cos(a))) ** 2 + ((z + .30) / .13) ** 2 < 1
        present = not_background(images[v])
        hair_d, skin_d = color_dist(A, hair), color_dist(A, skin)
        sure = morph(present & (hair_d + 7 < skin_d) & (hair_d < 34) & ~eye, ('min', 5), ('max', 5))
        around = morph(sure, ('max', 13), ('min', 13))
        skin_cells = present & (skin_d + 7 < hair_d) & (skin_d < 34)
        M = sure | (around & present & ~eye & ~skin_cells)
        out[v] = M, M | ~present | (skin_cells & ~eye)
    return out


def find_painted(figure, painted, scale):
    """Only the hair changes between the figure and its color map, so the difference is the hair. For hair with several colors, which find_hair cannot tell from clothes and shade"""
    out = {}
    for v, image in figure.items():
        a, b = (np.asarray(g.filter(ImageFilter.MedianFilter(5)), float) for g in (image, painted[v]))
        M = _morph(np.abs(a - b).max(2) > 38, (('max', 3), ('min', 7), ('max', 5)))
        labels, n = nd.label(M)
        areas = np.bincount(labels.ravel())
        areas[0] = 0
        M = nd.binary_fill_holes(M & (areas[labels] > .004 * scale ** 2)) & not_background(image) if n else M
        labels, n = nd.label(~M)  # thin gaps inside the hair stay hair. Real gaps, where skin shows, are larger
        M |= np.bincount(labels.ravel())[labels] < .0006 * scale ** 2
        out[v] = M, ~(_morph(M, (('max', 5),)) & ~_morph(M, (('min', 3),)))
    return out


def save_cells(cells, out_dir):
    for v, (hair, seen) in cells.items():
        Image.fromarray(hair.astype('uint8') * 255).save(os.path.join(out_dir, f'hair-{v}.png'))
        Image.fromarray(seen.astype('uint8') * 255).save(os.path.join(out_dir, f'seen-{v}.png'))


def _morph(M, steps):
    g = Image.fromarray(M.astype('uint8') * 255)
    for which, k in steps:
        g = g.filter((ImageFilter.MinFilter if which == 'min' else ImageFilter.MaxFilter)(k))
    return np.asarray(g) > 0


def cut_sheet(figure_path, out_dir, name=None, more_colors=()):
    fig = Image.open(figure_path).convert('RGB')
    name = layout(fig, name)
    scale = layouts[name][2]
    images = {v: unfold(fig, i, name) for i, v in enumerate(sheet(name)[1])}
    os.makedirs(out_dir, exist_ok=True)
    for v, g in images.items():
        g.save(os.path.join(out_dir, v + '.png'))
    save_cells(find_hair(images, scale, more_colors), out_dir)
    return formats.write('pictures', os.path.join(out_dir, 'pictures.json'), {'scale': scale, 'layout': name, 'views': {v: v + '.png' for v in images}})


def load(out_dir):
    """(scale, {view: picture}, {view: (hair, seen)})"""
    d = formats.read('pictures', os.path.join(out_dir, 'pictures.json'))
    pics = {v: Image.open(os.path.join(out_dir, p)).convert('RGB') for v, p in d['views'].items()}
    cells = {v: tuple(np.asarray(Image.open(os.path.join(out_dir, f'{k}-{v}.png'))) > 128 for k in ('hair', 'seen')) for v in d['views']}
    return d['scale'], pics, cells


def ruler(image, cells, path, zoom=4):
    """The picture to look at when marking points. A line every 20px, numbered in 1024 picture positions"""
    x0, y0, x1, y1 = cells
    g = image.crop(cells).resize(((x1 - x0) * zoom, (y1 - y0) * zoom), 3)
    d = ImageDraw.Draw(g)
    for x in range(-(-x0 // 20) * 20, x1, 20):
        d.line([((x - x0) * zoom, 0), ((x - x0) * zoom, g.size[1])], fill=(0, 90, 255) if x % 100 == 0 else (150, 190, 255))
        d.text(((x - x0) * zoom + 2, 2), str(x), fill=(200, 0, 0))
    for y in range(-(-y0 // 20) * 20, y1, 20):
        d.line([(0, (y - y0) * zoom), (g.size[0], (y - y0) * zoom)], fill=(0, 90, 255) if y % 100 == 0 else (150, 190, 255))
        d.text((2, (y - y0) * zoom + 1), str(y), fill=(200, 0, 0))
    g.save(path, quality=92)
