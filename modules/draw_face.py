"""Draws the eyes, brows and mouth exactly where they are in the figure picture. Runs without Blender. Used only when face.json has "drawn_face".

Points are [x, y] read from the ruler in pictures/ruler-face.jpg. Give only the eye on the right of the picture and the other one is mirrored
"drawn_face": {
  "white": [[x, y], ...]          once around the outline. Points are joined smoothly, and [x, y, 1] with a 1 at the end makes a sharp corner
  "white_shade": [[x, y], ...]    outline of the shade under the lashes
  "lash": [[x, y], ...]           outline of the upper lash shape
  "lines": [{"points": [[x, y, width], ...], "color": "r,g,b"}, ...]      center line and width. Brows, eyelid creases, lower lashes, corners of the mouth
  "iris": {"contour": [x, y, half width, half height], "rim": thickness, "fills": [[x, y, half width, half height, "r,g,b"], ...], "highlights": [[x, y, half width, half height], ...]}
        fills = circles painted one over another. The first row is the base. A number after the color blurs it by that many px. highlights = white dots. For a long one, write a center line and width [[x, y, width], ...] instead of a circle. They go on the same side of both eyes
  "depth": [[x, px], ...]         how far to push back the skin around the eyes. Use it when the eyes stand further forward than the figure's from the side and 45°. Set both ends to 0
  "mouth_depth": [[x, px], ...]   how far to push back the corners of the mouth. Use it when the mouth line looks short from the side
  "color": {"white": .., "shade": .., "lash": .., "rim": ..}
  "lash_color": [[x, "r,g,b"], ...]   when the lash color differs from place to place. It blends in between
Draw the upper lines of white and white_shade up into the middle of the lash. If they only reach its lower edge, a gap of skin color shows
}
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

half_width, top, bottom = .42, -.04, -.76  # area covered by the picture (head width = 1). The same values as in in_blender/fit_face.py
px_per_unit = 2400 / (2 * half_width)  # px per head width
color = lambda t: tuple(int(float(v)) for v in t.split(','))


def curve_through(P, closed):
    """A smooth line through points, with a corner where the third value is 1"""
    P = [(np.array(p[:2], float), len(p) > 2 and p[2] == 1) for p in P]
    n, out = len(P), []
    for i in range(n if closed else n - 1):
        (b, corner_b), (c, corner_c) = P[i], P[(i + 1) % n]
        a = b if corner_b or (not closed and i == 0) else P[i - 1][0]
        d = c if corner_c or (not closed and i == n - 2) else P[(i + 2) % n][0]
        t = np.linspace(0, 1, 12, endpoint=False)[:, None]
        L = np.linalg.norm(c - b)
        tangent = lambda v, has_next: v * L / max(np.linalg.norm(v), 1e-6) if has_next else c - b  # match the lengths so that unevenly spaced points do not make loops
        m0, m1 = tangent(c - a, a is not b), tangent(d - b, d is not c)
        out.append((2 * t ** 3 - 3 * t ** 2 + 1) * b + (t ** 3 - 2 * t ** 2 + t) * m0 + (3 * t ** 2 - 2 * t ** 3) * c + (t ** 3 - t ** 2) * m1)
    return np.concatenate(out + ([] if closed else [P[-1][0][None]]))


def draw(spec, scale, tangent):
    W, H = round(2 * half_width * px_per_unit), round((top - bottom) * px_per_unit)
    canvas = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    ratio = px_per_unit / scale

    def to_px(P, s):
        P = np.asarray(P, float)
        return np.c_[(s * (P[:, 0] - 512) / scale + half_width) * px_per_unit, (top - (1 - P[:, 1] / scale)) * px_per_unit]

    def lay(mask, c):
        canvas.paste(Image.new('RGBA', canvas.size, (*c, 255)), (0, 0), mask)

    def mask(paint_on):
        m = Image.new('L', (W, H), 0)
        paint_on(ImageDraw.Draw(m))
        return m
    polygon = lambda P, s: mask(lambda D: D.polygon([tuple(p) for p in to_px(curve_through(P, True), s)], fill=255))

    def stroke(P, s, shift=0.):
        Q = curve_through([p[:2] for p in P], False)
        width = np.interp(np.linspace(0, len(P) - 1, len(Q)), range(len(P)), [p[2] for p in P]) * ratio / 2
        Z = to_px(Q, s) + [shift, 0]
        n = np.gradient(Z, axis=0)
        n = np.c_[-n[:, 1], n[:, 0]] / np.maximum(np.linalg.norm(n, axis=1), 1e-6)[:, None] * width[:, None]
        def paint_on(D):
            D.polygon([tuple(p) for p in np.r_[Z + n, (Z - n)[::-1]]], fill=255)
            for p, r in ((Z[0], width[0]), (Z[-1], width[-1])):
                D.ellipse([*(p - r), *(p + r)], fill=255)
        return mask(paint_on)

    def dot(v, s, shrink=0., shift=0.):
        (x, y), (a, b) = to_px([v[:2]], s)[0] + [shift, 0], ((v[2] - shrink) * ratio, (v[3] - shrink) * ratio)
        return mask(lambda D: D.ellipse([x - a, y - b, x + a, y + b], fill=255))
    overlap = lambda a, b: Image.fromarray(np.minimum(np.asarray(a), np.asarray(b)))
    c, iris = {k: color(v) for k, v in spec['color'].items()}, spec['iris']
    for s in (1, -1):
        white = polygon(spec['white'], s)
        lay(white, c['white'])
        lay(overlap(white, polygon(spec['white_shade'], s)), c['shade'])
        lay(overlap(white, dot(iris['contour'], s)), c['rim'])
        inner = overlap(white, dot(iris['contour'], s, iris['rim']))
        for v in iris['fills']:
            lay(overlap(inner, dot(v, s).filter(ImageFilter.GaussianBlur((v[5] if len(v) > 5 else .35) * ratio))), color(v[4]))
        shift = 0 if s > 0 else 2 * (512 - iris['contour'][0]) * ratio  # highlights are not mirrored
        for P in iris['highlights']:
            lay(stroke(P, 1, shift) if isinstance(P[0], list) else dot(P, 1, shift=shift), (255, 255, 255))
        if spec.get('lash_color'):
            x_list, colors = zip(*[(x, color(v)) for x, v in spec['lash_color']])
            px = 512 + s * (np.arange(W) / px_per_unit - half_width) * scale
            row_colors = np.stack([np.interp(px, x_list, [v[k] for v in colors]) for k in range(3)] + [np.full(W, 255.)], -1)
            canvas.paste(Image.fromarray(np.broadcast_to(row_colors, (H, W, 4)).round().astype(np.uint8), 'RGBA'), (0, 0), polygon(spec['lash'], s))
        else:
            lay(polygon(spec['lash'], s), c['lash'])
        for v in spec['lines']:
            lay(stroke(v['points'], s), color(v['color']))
    canvas.convert('RGBa').resize((W // 2, H // 2), Image.BOX).convert('RGBA').save(tangent)
