"""피규어 그림(2×2 한 장)을 네 방향으로 나누고 머리카락인 칸을 찾는다. Blender 없이 돈다

받는 것: 피규어.jpg. 왼쪽 위 정면, 오른쪽 위 45도, 왼쪽 아래 옆, 오른쪽 아래 뒤
내는 것: 그림/그림.json, 정면.png ... (1024, 머리 한가운데가 (512, 배율)), 털-정면.png ...(흰 데가 머리카락), 봄-정면.png ...(견줄 수 있는 데)
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from 공통 import 형식
from 공통.기하 import 보기들, 크기

# 부탁.py가 만드는 각도 그림의 구도. 칸의 폭(머리 폭 = 1), 칸 위끝에서 머리 한가운데까지, 배율(px)
구도들 = {'긴': (2.1, .72, 280), '넓은': (2.8, .72, 280), '짧은': (1.68, .68, 400)}


def 구도(그림, 이름=None):
    if 이름:
        return 이름
    비 = 그림.size[1] / 그림.size[0]
    return '긴' if 비 > 1.15 else '짧은'


def 펴기(그림, i, 이름):
    폭, 위, 배율 = 구도들[이름]
    w, h = 그림.size[0] / 2, 그림.size[1] / 2
    k = w / 폭 / 배율
    칸 = 그림.crop((round(i % 2 * w), round(i // 2 * h), round(i % 2 * w + w), round(i // 2 * h + h)))
    칸.paste(칸.getpixel((8, 8)), (0, 0, 칸.size[0], 7))                       # 이웃 칸과의 이음새
    return 칸.transform((크기, 크기), Image.AFFINE, (k, 0, w / 2 - 512 * k, 0, k, (위 - 1) * 배율 * k), Image.BICUBIC, fillcolor=칸.getpixel((4, 4)))


def 배경아님(그림):
    A = np.asarray(그림.convert('RGB'), float)
    모 = [np.median(A[y:y + 60, x:x + 60].reshape(-1, 3), 0) for y in (4, 960) for x in (4, 960)]
    v = np.linspace(0, 1, 크기)[:, None]
    위, 밑 = 모[0] * (1 - v) + 모[1] * v, 모[2] * (1 - v) + 모[3] * v
    배 = 위[None] * (1 - v[..., None]) + 밑[None] * v[..., None]
    return np.abs(A - 배).max(2) > 16


def 털찾기(그림들, 배율):
    """이마 위에서 머리색을, 볼에서 살색을 배워 가른다. 어느 쪽인지 모르는 데(옷, 눈, 그늘)는 견주지 않는다"""
    잘 = {v: np.asarray(g.filter(ImageFilter.MedianFilter(5)), float) for v, g in 그림들.items()}
    칸 = lambda x0, x1, z1, z0: np.s_[int((1 - z1) * 배율):int((1 - z0) * 배율), int(512 + x0 * 배율):int(512 + x1 * 배율)]
    뽑 = lambda A, qs: A[np.argsort(A.sum(1), kind='stable')[[int(q * (len(A) - 1)) for q in qs]]]
    털 = 뽑(잘['정면'][칸(-.25, .25, .40, .12)].reshape(-1, 3), (.03, .15, .35, .6, .85, .97))
    살 = 뽑(잘['정면'][칸(-.12, .12, -.44, -.56)].reshape(-1, 3), (.05, .3, .6, .95))
    빛깔 = lambda C: C / (C.sum(-1, keepdims=True) + 1e-6)
    멂 = lambda A, 들: np.min([np.abs(빛깔(A) - 빛깔(c)).sum(2) * 260 + np.abs(A.sum(2) - c.sum()) * .05 for c in 들], 0)
    거름 = lambda M, *단: _거름(M, 단)
    Y, X = np.mgrid[:크기, :크기]
    x, z = (X + .5 - 512) / 배율, 1 - (Y + .5) / 배율
    나 = {}
    for v, A in 잘.items():
        a = np.radians(보기들[v])
        눈 = np.zeros(X.shape, bool)
        if v != '뒤':
            for s in (-.235, .235):
                눈 |= ((x - s * np.cos(a) + .42 * np.sin(a)) / (.06 + .13 * np.cos(a))) ** 2 + ((z + .30) / .13) ** 2 < 1
        있 = 배경아님(그림들[v])
        ㅌ, ㅅ = 멂(A, 털), 멂(A, 살)
        센 = 거름(있 & (ㅌ + 7 < ㅅ) & (ㅌ < 34) & ~눈, ('작', 5), ('큰', 5))
        둘레 = 거름(센, ('큰', 13), ('작', 13))
        살칸 = 있 & (ㅅ + 7 < ㅌ) & (ㅅ < 34)
        M = 센 | (둘레 & 있 & ~눈 & ~살칸)
        나[v] = M, M | ~있 | (살칸 & ~눈)
    return 나


def _거름(M, 단):
    g = Image.fromarray(M.astype('uint8') * 255)
    for 쪽, k in 단:
        g = g.filter((ImageFilter.MinFilter if 쪽 == '작' else ImageFilter.MaxFilter)(k))
    return np.asarray(g) > 0


def 나누기(피규어길, 폴더, 이름=None):
    피 = Image.open(피규어길).convert('RGB')
    이름 = 구도(피, 이름)
    배율 = 구도들[이름][2]
    그림들 = {v: 펴기(피, i, 이름) for i, v in enumerate(보기들)}
    os.makedirs(폴더, exist_ok=True)
    for v, g in 그림들.items():
        g.save(os.path.join(폴더, v + '.png'))
    for v, (털, 봄) in 털찾기(그림들, 배율).items():
        Image.fromarray(털.astype('uint8') * 255).save(os.path.join(폴더, f'털-{v}.png'))
        Image.fromarray(봄.astype('uint8') * 255).save(os.path.join(폴더, f'봄-{v}.png'))
    return 형식.쓰기('그림', os.path.join(폴더, '그림.json'), {'배율': 배율, '구도': 이름, '보기': {v: v + '.png' for v in 보기들}})


def 열기(폴더):
    """(배율, {보기: 그림}, {보기: (털, 봄)})"""
    d = 형식.읽기('그림', os.path.join(폴더, '그림.json'))
    그 = {v: Image.open(os.path.join(폴더, p)).convert('RGB') for v, p in d['보기'].items()}
    칸 = {v: tuple(np.asarray(Image.open(os.path.join(폴더, f'{k}-{v}.png'))) > 128 for k in ('털', '봄')) for v in d['보기']}
    return d['배율'], 그, 칸


def 눈금(그림, 칸, 길, 배=4):
    """점을 찍을 때 보는 그림. 20px마다 줄, 숫자는 1024 그림의 자리다"""
    x0, y0, x1, y1 = 칸
    g = 그림.crop(칸).resize(((x1 - x0) * 배, (y1 - y0) * 배), 3)
    d = ImageDraw.Draw(g)
    for x in range(-(-x0 // 20) * 20, x1, 20):
        d.line([((x - x0) * 배, 0), ((x - x0) * 배, g.size[1])], fill=(0, 90, 255) if x % 100 == 0 else (150, 190, 255))
        d.text(((x - x0) * 배 + 2, 2), str(x), fill=(200, 0, 0))
    for y in range(-(-y0 // 20) * 20, y1, 20):
        d.line([(0, (y - y0) * 배), (g.size[0], (y - y0) * 배)], fill=(0, 90, 255) if y % 100 == 0 else (150, 190, 255))
        d.text((2, (y - y0) * 배 + 1), str(y), fill=(200, 0, 0))
    g.save(길, quality=92)
