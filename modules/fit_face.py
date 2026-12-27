"""Makes the values that fit the chosen face to the original art or the figure. Runs without Blender. in_blender/fit_face.py does the actual editing

Write only what you want to change in face.json. Positions are [x, y] read from a ruler picture. Give only the eye on the right of the picture (the character's left) and the other one is mirrored
  "base": "slim"                  the face with the most similar eyes. Choose it from faces/overview.jpg
  "scale": 280                    scale of the ruler you read from. Must equal the scale in pictures/pictures.json
  "original": {"eye": [[x, y], [x, y]]}      centers of the two irises in the original art. Used only by "bald"
  "head": {"width": 1, "front_back": 1, "cheek": 1, "jaw": 1, "top": .39}      multipliers. width is the head above the ears, cheek is at mouth height, jaw is at the chin, all left to right. top is the height of the top of the scalp, measured from the figure if left out
  "eye": {"inner_end": [x, y], "outer_end": [x, y], "top": y, "bottom": y, "iris": [left, top, right, bottom]}
        inner_end, outer_end = the two ends of the lash line. top = highest point of the lash line, bottom = lowest point of the white. iris = its outline. Guess the part hidden by the eyelid
  "brow": {"inner": [x, y], "outer": [x, y], "thickness": 1, "color": "r,g,b"}
  "iris_color": {"gradient": ["r,g,b", ...], "rim": "r,g,b", "pupil": "r,g,b", "pupil_place": [x, y, half width, half height], "highlights": [[x, y, half width, half height], ...]}
        gradient = colors from top to bottom. highlights = white dots. They are not mirrored but placed on the same side of both eyes
  "lash": {"thickness": 1, "color": "r,g,b"}      thickness = multiplier for the upper lash line. Making it thinner makes the eyes look that much more open
  "mouth": {"width": 1, "smile": 0}       width = multiplier, smile = px to raise the corners of the mouth
For a closer fit
  "upper_width": 1.04 in "head"           how wide the head may be above the eyes (from the temples to the crown), as a multiple of the width at eye level. 1.04 if left out, and it only narrows. 0 keeps the source face as it is
  "jawline": [[y, half width], ...] and "chin": y in "head"      the outline below the cheeks from the front, in px at each height. They take priority over the cheek and jaw multipliers
  "profile": "picture" in "head"          reads the profile from the tip of the nose to the chin in the figure's side picture and matches it
  "temples": [[y, px to press, x in the side picture where pressing starts], ...] in "head"     presses in only the side of the face at each height, from behind the eye corner to the front of the ear
  "drawn_face": {...}             draws the eyes, brows and mouth exactly where the figure has them. With it, eye, brow, iris_color, lash and mouth above are not used. The top of draw_face.py explains how
  "skin": "r,g,b"                 color of the cheeks. Face, ears, neck and scalp all follow
  "ears": "round"                 smooths angular ears and changes blotchy colors inside them to skin color
"""
import copy
import os

import numpy as np
from PIL import Image, ImageDraw

faces_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'faces')
crown_thickness = .085  # top of the hair to the scalp (head width = 1)


class CannotFit(Exception):
    pass


def available():
    return sorted((n[:-6] for n in os.listdir(faces_dir) if n.endswith('.blend')), key=lambda n: (n != 'default', n))


def base_path(name):
    if name not in available():
        raise CannotFit(f'There is no face called "{name}". Available faces: {", ".join(available())}')
    return os.path.join(faces_dir, name + '.blend')


def values(given, scale, side_cells=None):
    """Fills in what face.json leaves out. side_cells: cells of the figure's side picture that are not background. None if there is no figure yet, and then everything read from the figure is dropped"""
    d = {k: v for k, v in copy.deepcopy(given).items() if k not in ('format', 'original')}
    if d.get('scale', scale) != scale:
        raise CannotFit(f'The positions in face.json were read at scale {d["scale"]}, but the figure has scale {scale}. Read them again from pictures/ruler-face.jpg')
    d['scale'] = scale
    head = d.setdefault('head', {})
    if side_cells is None:
        head.pop('profile', None)
        return d
    head.setdefault('top', round(1 - float(np.median(side_cells[:, 480:545].argmax(0))) / scale - crown_thickness, 4))
    if head.get('profile') == 'picture':
        rows = range(round(1.40 * scale), round((head.get('chin') or 1.76 * scale) - .02 * scale))
        end_x = np.array([side_cells[y].argmax() for y in rows], float)
        smoothed = np.convolve(np.pad(end_x, 2, mode='edge'), [.1, .22, .36, .22, .1], 'valid')
        head['profile'] = [[y, round(float(x), 2)] for y, x in zip(rows, smoothed)]
    return d


def _ruler(image, start_x, start_y, zoom, every=10, bold_every=50):
    D = ImageDraw.Draw(image)
    for start, end, horizontal in ((start_x, image.width, True), (start_y, image.height, False)):
        for v in range(-(-start // every) * every, int(start + end / zoom) + 1, every):
            p = (v - start) * zoom
            D.line([(p, 0), (p, image.height)] if horizontal else [(0, p), (image.width, p)], fill=(0, 130, 60) if v % bold_every == 0 else (170, 200, 180))
            D.text((p + 1, 1) if horizontal else (1, p), str(v), fill=(200, 0, 0))
    return image


def face_boxes(scale):
    k = scale / 280
    return {v: (int(512 - (205 if v == 'side' else 150) * k), int(.92 * scale), int(512 + (75 if v == 'side' else 130) * k), int(.92 * scale + 320 * k)) for v in ('front', '45', 'side')}


def ruler(images, scale, path):
    """Only the figure's face, enlarged. Read the positions for face.json here"""
    crops = []
    for v, c in face_boxes(scale).items():
        g = images[v].crop(c)
        crops.append(_ruler(g.resize((g.width * 4, g.height * 4), 3), c[0], c[1], 4))
    canvas = Image.new('RGB', (sum(g.width for g in crops), crops[0].height), 'white')
    x = 0
    for g in crops:
        canvas.paste(g, (x, 0))
        x += g.width
    canvas.save(path, quality=92)


def original_ruler(original, eye, scale, path):
    """Enlarges the original art with its eyes placed on the bald head's eyes and adds a ruler"""
    (ax, ay), (bx, by) = sorted(eye)
    q = (bx - ax) / (.47 * scale)
    x0, y0, x1, y1 = 512 - round(.42 * scale), round(1.04 * scale), 512 + round(.42 * scale), round(1.88 * scale)
    g = original.convert('RGB').transform(((x1 - x0) * 5, (y1 - y0) * 5), Image.AFFINE, (q / 5, 0, (ax + bx) / 2 + (x0 - 512) * q, 0, q / 5, (ay + by) / 2 + (y0 - 1.3 * scale) * q), Image.BICUBIC, fillcolor=(255, 255, 255))
    _ruler(g, x0, y0, 5).save(path)


def first_face(original, eye, scale, rendered, path):
    """Original art on the left, the bald head from the front and 45° on the right. The eyes of the art are placed on those of the bald head"""
    box, crops = (int(512 - .85 * scale), int(.2 * scale), int(512 + .85 * scale), int(2.4 * scale)), []
    if original is not None and eye:
        (ax, ay), (bx, by) = sorted(eye)
        q = (bx - ax) / (.47 * scale)
        crops.append(original.convert('RGB').transform((1024, 1024), Image.AFFINE, (q, 0, (ax + bx) / 2 - 512 * q, 0, q, (ay + by) / 2 - 1.3 * scale * q), Image.BICUBIC, fillcolor=(255, 255, 255)))
    crops = [g.crop(box).resize(((box[2] - box[0]) * 2, (box[3] - box[1]) * 2), 3) for g in [*crops, rendered['front'], rendered['45']]]
    canvas = Image.new('RGB', (sum(g.width + 6 for g in crops), crops[0].height), 'white')
    for i, g in enumerate(crops):
        canvas.paste(g, (i * (g.width + 6), 0))
    canvas.save(path, quality=92)
