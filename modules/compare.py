"""Makes a picture with several versions side by side in four views"""
import os

from PIL import Image, ImageDraw, ImageFont

views = ('front', '45', 'side', 'back')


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


def side_by_side(rows, path, box=(220, 125, 805, 845), zoom=.8):
    """rows: [(title, {view: picture or path})]"""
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
