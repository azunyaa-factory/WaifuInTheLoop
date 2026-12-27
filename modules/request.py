"""Prepares the pictures and prompt for an image model. Sends nothing. The AI sends them separately, only after the person agrees"""
import os

from PIL import Image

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


def gather(picture_paths, path, width=1500, ratio=4 / 3):
    """Front, 45°, side and back in one 2×2 sheet, placed like the 'tall' layout in pictures.py"""
    w, h = width // 2, int(width // 2 * ratio)
    canvas = Image.new('RGB', (w * 2, h * 2), (200, 200, 200))
    k = 2.1 * 280 / w  # how many px of the 1024 picture one px of the sheet covers
    for i, p in enumerate(picture_paths):
        a = Image.open(p).convert('RGBA')
        b = Image.new('RGBA', a.size, (200, 200, 200, 255))
        b.alpha_composite(a)
        cell = b.convert('RGB').transform((w, h), Image.AFFINE, (k, 0, 512 - w / 2 * k, 0, k, (1 - .72) * 280), Image.BICUBIC, fillcolor=(200, 200, 200))
        canvas.paste(cell, (i % 2 * w, i // 2 * h))
    canvas.save(path)


def write(kind, folder):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, kind + '-request.txt')
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(texts[kind] + '\n')
    return path
