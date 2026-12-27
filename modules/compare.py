"""Makes a picture with several versions side by side in every view"""
import os

from PIL import Image, ImageDraw, ImageFont

from common import geometry


def font(size):
    for p in (r'C:\Windows\Fonts\malgunbd.ttf', r'C:\Windows\Fonts\malgun.ttf'):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def load(p, base=(200, 200, 204)):
    a = Image.open(p).convert('RGBA')
    b = Image.new('RGBA', a.size, (*base, 255))
    b.alpha_composite(a)
    return b.convert('RGB')


def side_by_side(rows, path, box=None, zoom=.8):
    """rows: [(title, {view: picture or path})]"""
    views = [v for v in geometry.views if v in rows[0][1]]
    box = box or ((262, 88, 762, 630) if len(views) == 6 else (220, 125, 805, 845))
    w, h = int((box[2] - box[0]) * zoom), int((box[3] - box[1]) * zoom)
    canvas = Image.new('RGB', (w * len(views), (h + 40) * len(rows)), 'white')
    d = ImageDraw.Draw(canvas)
    for j, (title, items) in enumerate(rows):
        d.text((12, (h + 40) * j + 5), title, fill=(30, 30, 30), font=font(22))
        for i, v in enumerate(views):
            g = items.get(v)
            if g is not None:
                g = load(g) if isinstance(g, str) else g
                canvas.paste(g.crop(box).resize((w, h), 3), (w * i, (h + 40) * j + 40))
    canvas.save(path, quality=92)
