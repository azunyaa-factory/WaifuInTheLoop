"""Prepares the pictures and prompt for an image model. Sends nothing. The AI sends them separately, only after the person agrees"""
import os

from PIL import Image

from common.geometry import layouts

texts = {
    'angles': '''Look at the two attached images. The first is the character's original art, seen from the front. The second is a 2×2 sheet of the same face with a bald head, seen from the front, 45 degrees, the side and the back.
Draw the first character's hair on all four cells of the second image.
- Keep the size, position and angle of the face, the camera, the background and the cell layout exactly as in the second image.
- All four cells must show the same hairstyle. The number of bang locks, the position of their tips, the place where the hair is tied and the length must agree.
- The clothing is a plain black turtleneck. Add no text and no borders.''',
    'figure': '''Turn the attached 2×2 image into what looks like a photo of a well-made PVC figure.
- The hair should look sculpted in thick chunks, with shading that clearly shows the grooves between locks and where one lock overlaps another.
- Keep the position and number of locks, the face, the eyes, the camera, the cell layout and the plain background as they are. Do not draw thin stray hairs.
- Light all four cells softly from the upper front. Add no text and no borders.''',
    'colormap': '''In the attached 2×2 figure image, paint every lock of hair in its own solid color.
- One lock is one continuous piece from the root to its pointed tip. Do not divide shallow grooves inside a wide surface.
- The same lock has the same color in all four cells. Neighboring locks must have clearly different colors. Paint flat, without shade or highlights.
- Leave everything that is not hair, and the cell layout, as they are.''',
    'underlayer': '''In the attached 2×2 figure image, imagine that the topmost bangs and side locks have been lifted away, and paint only the locks hidden beneath them, each in its own solid color.
- Draw each lower lock all the way through, showing where it comes out and where it goes in.
- Leave the face and scalp in skin color where locks were lifted away. Keep the position of the face and the cell layout as they are.''',
}


def for_six(text):
    """The same prompt for a 3×2 sheet"""
    for a, b in (('2×2', '3×2'), ('four cells', 'six cells'), ('seen from the front, 45 degrees, the side and the back', 'seen from the front, 45 degrees left, the left side, the back, the right side and 45 degrees right')):
        text = text.replace(a, b)
    return text


def gather(picture_paths, path, width=1500, backdrop=(200, 200, 200)):
    """Four pictures make a 2×2 sheet (3:4), six make a 3×2 sheet (3:2). Placed like 'tall' and 'six' in pictures.py. Give a backdrop far from the hair color, or gray hair gets lost"""
    six = len(picture_paths) == 6
    across, cell, upper, _ = (3, *layouts['six']) if six else (2, *layouts['tall'])
    w = width // across
    h = w if six else int(w * 4 / 3)
    canvas = Image.new('RGB', (w * across, h * 2), backdrop)
    k = cell * 280 / w  # how many px of the 1024 picture one px of the sheet covers
    for i, p in enumerate(picture_paths):
        a = Image.open(p).convert('RGBA')
        b = Image.new('RGBA', a.size, (*backdrop, 255))
        b.alpha_composite(a)
        cell = b.convert('RGB').transform((w, h), Image.AFFINE, (k, 0, 512 - w / 2 * k, 0, k, (1 - upper) * 280), Image.BICUBIC, fillcolor=backdrop)
        canvas.paste(cell, (i % across * w, i // across * h))
    canvas.save(path)


def write(kind, folder, six=False):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, kind + '-request.txt')
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write((for_six(texts[kind]) if six else texts[kind]) + '\n')
    return path
