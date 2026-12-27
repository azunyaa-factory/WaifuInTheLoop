"""여러 판을 네 방향으로 나란히 놓은 그림을 만든다"""
import os

from PIL import Image, ImageDraw, ImageFont

보기들 = ('정면', '45도', '옆', '뒤')


def 글꼴(크기):
    for p in (r'C:\Windows\Fonts\malgunbd.ttf', r'C:\Windows\Fonts\malgun.ttf'):
        if os.path.exists(p):
            return ImageFont.truetype(p, 크기)
    return ImageFont.load_default()


def 열기(p, 바탕=(200, 200, 204)):
    a = Image.open(p).convert('RGBA')
    b = Image.new('RGBA', a.size, (*바탕, 255))
    b.alpha_composite(a)
    return b.convert('RGB')


def 나란히(줄들, 길, 칸=(220, 125, 805, 845), 배=.8):
    """줄들: [(제목, {보기: 그림 또는 길})]"""
    w, h = int((칸[2] - 칸[0]) * 배), int((칸[3] - 칸[1]) * 배)
    판 = Image.new('RGB', (w * len(보기들), (h + 40) * len(줄들)), 'white')
    d = ImageDraw.Draw(판)
    for j, (제목, 들) in enumerate(줄들):
        d.text((12, (h + 40) * j + 5), 제목, fill=(30, 30, 30), font=글꼴(22))
        for i, v in enumerate(보기들):
            g = 들.get(v)
            if g is not None:
                g = 열기(g) if isinstance(g, str) else g
                판.paste(g.crop(칸).resize((w, h), 3), (w * i, (h + 40) * j + 40))
    판.save(길, quality=92)
