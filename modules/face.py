"""Measures how well the bald face matches the figure. Runs without Blender

It measures the profile after pressing under the hair (the front outline from below the eyes to the chin in the side picture). face_match measures the head and eyes. The person's ok decides in the end
"""
import numpy as np
from PIL import Image, ImageDraw

from common import geometry


def measure(depths, images):
    """depths: {view: 1024 face depth}. All differences are in px"""
    side = np.asarray(images['side'], float)
    backdrop = np.median(side[380:480, 60:160].reshape(-1, 3), 0)
    lines = []
    for y in range(372, 500, 6):
        fig = np.nonzero(np.abs(side[y] - backdrop).max(1) > 26)[0]
        ours = np.nonzero(np.isfinite(depths['side'][y]))[0]
        if len(fig) and len(ours):
            lines.append([y, int(fig[0]), int(ours[0])])
    diff = round(float(np.median([abs(a - b) for _, a, b in lines])), 1) if lines else None
    return {'profile': lines, 'profile_diff': diff}


def compare(images, rendered, values, path):
    """Figure on the left, bald head on the right. The red line is the figure's profile"""
    boxes = {'front': (370, 130, 654, 540), 'side': (330, 130, 640, 540)}
    items = []
    for v, c in boxes.items():
        items += [images[v].crop(c), rendered[v].crop(c)]
    canvas = Image.new('RGB', (sum(i.size[0] for i in items) * 3 // 2, 410 * 3 // 2), 'white')
    d, x = ImageDraw.Draw(canvas), 0
    for k, i in enumerate(items):
        i = i.resize((i.size[0] * 3 // 2, i.size[1] * 3 // 2), 3)
        canvas.paste(i, (x, 0))
        if k == 3:
            d.line([(x + (a - 330) * 1.5, (y - 130) * 1.5) for y, a, _ in values['profile']], fill=(230, 30, 30), width=2)
        x += i.size[0]
    canvas.save(path, quality=92)
