"""Measures how well the head and eyes match the figure. Runs without Blender

It ignores the positions written in face.json and finds them the same way in both pictures to compare them
Within 1.5% of the head width counts as a match. Use it only to find what is off, and judge improvement by eye
"""
import numpy as np
from PIL import Image, ImageFilter

from common.geometry import size


def _foreground(im):
    """Cells that are not background. The background comes from the brightness of the four corners"""
    A = np.asarray(im.convert('RGB'), float)
    corners = [np.median(A[y:y + 60, x:x + 60].reshape(-1, 3), 0) for y in (4, 960) for x in (4, 960)]
    v = np.linspace(0, 1, size)[:, None]
    upper, lower = corners[0] * (1 - v) + corners[1] * v, corners[2] * (1 - v) + corners[3] * v
    backdrop = upper[None] * (1 - v[..., None]) + lower[None] * v[..., None]
    return np.abs(A - backdrop).max(2) > 16


def measure(figure_views, bald, scale, path=None):
    """figure_views: {view: figure 1024}, bald: {view: RGBA 1024 of only the bald head}. Gives (match, [notes]). With a path it saves the overlay (red = only in the figure, blue = only in the bald head)"""
    Y, X = (lambda z: int(round((1 - z) * scale))), (lambda x: int(round(512 + x * scale)))
    limit = .015 * scale
    results, notes = [], []

    def record(name, diffs, meaning):
        diff = np.array([v for v in diffs if np.isfinite(v)])
        if not len(diff):
            return notes.append(f'{name}: hidden by hair, cannot be measured')
        k = diff[np.abs(diff).argmax()]
        results.append(np.abs(diff).mean() <= limit and abs(k) <= limit * 2)
        if not results[-1]:
            notes.append(f'△ {name}: average {np.abs(diff).mean():.1f}px, largest {k:+.1f}px ({meaning})')

    outer = lambda im: np.asarray(im)[..., 3] > 128
    both_ends = lambda m: (int(m.argmax()), len(m) - 1 - int(m[::-1].argmax())) if m.any() else (np.nan, np.nan)
    # cheeks and jaw: trust only rows that reach the background when going outward from the middle
    A, outside = np.asarray(figure_views['front'], float), ~_foreground(figure_views['front'])
    skin = np.median(A[Y(-.45):Y(-.52), 480:545].reshape(-1, 3), 0)
    b, diff = outer(bald['front']), []
    for y in range(Y(-.55), Y(-.70)):
        for s in (-1, 1):
            x = 512
            while not outside[y, x] and np.abs(A[y, x] / A[y, x].sum() - skin / skin.sum()).sum() < .2 and A[y, x].sum() > skin.sum() * .5 and abs(x - 512) < .5 * scale:
                x += s
            m = 512
            while b[y, m]:
                m += s
            if outside[y, min(max(x + s * 6, 0), 1023)]:
                diff.append(abs(m - 512) - abs(x - 512))
    record('cheeks and jaw (front)', diff, 'width of one side. + the model is wider')
    a, b = _foreground(figure_views['side']), outer(bald['side'])
    record('profile (nose, mouth, jaw)', [both_ends(a[y])[0] - both_ends(b[y])[0] for y in range(Y(-.36), Y(-.72))], '+ the model sticks out')

    # eyes and brows: find dark places the same way in both pictures
    def dark(im, name):
        c = np.asarray(im.convert('RGB'), float)
        if name == 'eye':  # places where even the brightest channel is dark. Shade on hair drops out because its red is bright
            return np.asarray(Image.fromarray((c.max(2) < 135).astype('uint8') * 255).filter(ImageFilter.MedianFilter(3))) > 0
        n = round(.03 * scale)  # brows: a thin line, darker than the skin right above and below it
        upper, lower = np.roll(c, n, 0), np.roll(c, -n, 0)
        is_skin = lambda k: (k[..., 0] - k[..., 2] < 78) & (k[..., 0] > 165)
        return (c[..., 1] < np.minimum(upper[..., 1], lower[..., 1]) - 32) & is_skin(upper) & is_skin(lower)
    gray = Image.new('RGBA', bald['front'].size, (200, 206, 220, 255))
    gray.alpha_composite(bald['front'])
    boxes = {'eye': (.09, .368, Y(-.19), Y(-.41)), 'brow': (.08, .34, Y(-.11), Y(-.225))}
    def remove_hair(m, u, v, y0, y1, n):
        """Removes bangs that touch the eye. Hair is a thick chunk away from the iris. Thin lashes stay"""
        r = int(.02 * scale) * 2 + 1
        thick = np.asarray(Image.fromarray(m.astype('uint8') * 255).filter(ImageFilter.MinFilter(r))) > 0
        yy, xx = np.mgrid[0:m.shape[0], 0:m.shape[1]]
        eye_mid = (abs((u + v) / 2 - 512) - .008 * scale, (y0 + y1) / 2)
        thick &= np.hypot((abs(xx + u - n - 512) - eye_mid[0]) / (.115 * scale), (yy + y0 - n - eye_mid[1]) / (.085 * scale)) > 1
        for _ in range(2 * r):  # regrow only what connects to the thick part, and erase it
            thick = (np.asarray(Image.fromarray(thick.astype('uint8') * 255).filter(ImageFilter.MaxFilter(3))) > 0) & m & (np.hypot((abs(xx + u - n - 512) - eye_mid[0]) / (.135 * scale), (yy + y0 - n - eye_mid[1]) / (.085 * scale)) > 1)
        return m & ~thick
    paint = np.asarray(figure_views['front'].convert('L').convert('RGB')).copy()
    for name, (x0, x1, y0, y1) in boxes.items():
        overlap = []
        diffs_by_part = {}
        for s, which in ((1, 'right'), (-1, 'left')):
            u, v = sorted((X(x0 * s), X(x1 * s)))
            a, b = [dark(im, name) for im in (figure_views['front'], gray)]
            if name == 'eye':  # look at an area wider than the box, so that the thickness of hair at its edge can be seen too
                n = int(.12 * scale)
                wide = np.s_[y0 - n:y1 + n, u - n:v + n]
                a, b = [remove_hair(m[wide], u, v, y0, y1, n)[n:-n, n:-n] for m in (a, b)]
            else:
                a, b = a[y0:y1, u:v], b[y0:y1, u:v]
            if name == 'brow':
                longest = lambda m: (y1 - y0) - m.argmax(0) - m[::-1].argmax(0)  # columns with the tip of a bang are tall, so leave them out
                usable = (a.sum(0) > 1) & (b.sum(0) > 1) & (longest(a) < .035 * scale) & (longest(b) < .035 * scale)
                row = np.arange(y1 - y0)[:, None]
                diff = ((row * a).sum(0) / np.maximum(a.sum(0), 1) - (row * b).sum(0) / np.maximum(b.sum(0), 1))[usable]
                diffs_by_part.setdefault('height', []).extend(diff[np.abs(diff) <= np.percentile(np.abs(diff), 90)] if len(diff) else diff)  # drop the few rows caught on hair tips
            elif min((m.sum(1) > 6).sum() for m in (a, b)) and min((m.sum(0) > 2).sum() for m in (a, b)):  # not measured if either picture shows no eye
                overlap.append((a & b).sum() / (a | b).sum())
                for k, f in {'top line': lambda m: np.nonzero(m.sum(1) > 6)[0].min(), 'bottom line': lambda m: np.nonzero(m.sum(1) > 6)[0].max(),
                             'inner end': lambda m: -s * np.nonzero(m.sum(0) > 2)[0][0 if s > 0 else -1], 'outer end': lambda m: s * np.nonzero(m.sum(0) > 2)[0][-1 if s > 0 else 0]}.items():
                    diffs_by_part.setdefault(k, []).append(float(f(b) - f(a)) * (-1 if k == 'top line' else 1))
            paint[y0:y1, u:v][a & ~b], paint[y0:y1, u:v][b & ~a] = (230, 40, 40), (40, 80, 255)
            paint[y0:y1, u:v][a & b] = (30, 30, 30)
        for k, diff in diffs_by_part.items():
            record(f'{name} {k}', diff, '+ the model is higher' if name == 'brow' else '+ the model is larger')
        if overlap:
            notes.append(f'eye overlap {np.mean(overlap) * 100:.0f}%')
    if path:
        Image.fromarray(paint).crop((X(-.5), Y(-.02), X(.5), Y(-.75))).resize((scale * 4, int(scale * .73) * 4), 3).save(path, quality=92)
    return (float(np.mean(results)) if results else 0.), notes
