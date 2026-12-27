"""고른 얼굴을 원화나 피규어에 맞출 값을 만든다. Blender 없이 돈다. 실제로 고치는 것은 블렌더안/얼굴맞추기.py다

얼굴.json에 바꿀 것만 적는다. 자리는 눈금 그림에서 읽은 [x, y]다. 그림의 오른쪽 눈(캐릭터의 왼쪽)만 적으면 반대쪽은 거울로 옮긴다
  "바탕": "갸름"                  눈매가 가장 비슷한 얼굴. 얼굴들/보기.jpg를 보고 고른다
  "배율": 280                     자리를 읽은 눈금의 배율. 그림/그림.json의 배율과 같아야 한다
  "원화": {"눈": [[x, y], [x, y]]}      원화 그림에서 읽은 두 눈동자의 한가운데. "민머리"에서만 쓴다
  "두상": {"폭": 1, "앞뒤": 1, "볼": 1, "턱": 1, "위": .39}      배수. 폭은 귀 위 두상의 좌우, 볼은 입 높이, 턱은 턱끝의 좌우. 위는 두피 꼭대기의 높이이고 안 적으면 피규어에서 잰다
  "눈": {"앞끝": [x, y], "꼬리끝": [x, y], "위": y, "아래": y, "동자": [왼, 위, 오른, 아래]}
        앞끝, 꼬리끝 = 속눈썹 줄의 양쪽 끝. 위 = 속눈썹 줄의 가장 높은 데, 아래 = 흰자의 밑. 동자 = 눈동자의 둘레. 눈꺼풀에 가린 위쪽은 짐작한다
  "눈썹": {"안": [x, y], "밖": [x, y], "굵기": 1, "색": "r,g,b"}
  "동자색": {"결": ["r,g,b", ...], "테": "r,g,b", "동공": "r,g,b", "동공자리": [x, y, 가로반, 세로반], "빛": [[x, y, 가로반, 세로반], ...]}
        결 = 위에서 아래로 가는 색. 빛 = 흰 점. 빛은 거울로 옮기지 않고 두 눈의 같은 쪽에 찍는다
  "속눈썹": {"굵기": 1, "색": "r,g,b"}      굵기 = 윗속눈썹 줄의 두께를 몇 배로. 줄이면 눈이 그만큼 크게 떠 보인다
  "입": {"폭": 1, "웃음": 0}              폭 = 몇 배로, 웃음 = 입꼬리를 올릴 px
더 꼭 맞출 때
  "두상"에 "윗폭": 1.04           눈 위쪽(관자놀이에서 정수리까지)의 좌우를 눈높이 너비의 몇 배까지 둘지. 안 적으면 1.04이고, 넓은 것을 좁히기만 한다. 0이면 받은 얼굴 그대로 둔다
  "두상"에 "턱선": [[y, 반폭], ...]과 "턱끝": y      정면에서 볼 아래 윤곽을 높이마다 px로. 적으면 볼과 턱의 배수보다 먼저다
  "두상"에 "옆선": "그림"         코끝부터 턱까지의 옆 윤곽을 피규어의 옆 그림에서 읽어 맞춘다
  "두상"에 "관자": [[y, 누를 px, 누르기 시작할 옆 그림의 x], ...]     눈꼬리 뒤에서 귀 앞까지의 옆면만 높이마다 안으로 누른다
  "그린얼굴": {...}               눈, 눈썹, 입을 피규어의 자리 그대로 그려 얹는다. 적으면 위의 눈, 눈썹, 동자색, 속눈썹, 입은 쓰지 않는다. 쓰는 법은 얼굴그리기.py 맨 위
  "살색": "r,g,b"                 볼의 색. 얼굴, 귀, 목, 두피가 모두 따라온다
  "귀": "둥글게"                  각진 귀를 부드럽게 나누고 귀 안의 얼룩진 색을 살색으로 고친다
"""
import copy
import os

import numpy as np
from PIL import Image, ImageDraw

얼굴칸 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '얼굴들')
정수리두께 = .085                                                          # 머리카락의 꼭대기에서 두피까지(머리 폭 = 1)


class 못맞춤(Exception):
    pass


def 있는():
    return sorted((n[:-6] for n in os.listdir(얼굴칸) if n.endswith('.blend')), key=lambda n: (n != '기본', n))


def 바탕길(이름):
    if 이름 not in 있는():
        raise 못맞춤(f'"{이름}"이라는 얼굴이 없다. 있는 얼굴: {", ".join(있는())}')
    return os.path.join(얼굴칸, 이름 + '.blend')


def 값(적은, 배율, 옆칸=None):
    """얼굴.json의 빈 데를 채운다. 옆칸: 피규어의 옆 그림에서 배경이 아닌 칸. 피규어가 아직 없으면 None이고, 그때는 피규어에서 읽을 것을 뺀다"""
    d = {k: v for k, v in copy.deepcopy(적은).items() if k not in ('형식', '원화')}
    if d.get('배율', 배율) != 배율:
        raise 못맞춤(f'얼굴.json의 자리는 배율 {d["배율"]}에서 읽었는데 피규어는 배율 {배율}이다. 그림/눈금-얼굴.jpg에서 다시 읽는다')
    d['배율'] = 배율
    두 = d.setdefault('두상', {})
    if 옆칸 is None:
        두.pop('옆선', None)
        return d
    두.setdefault('위', round(1 - float(np.median(옆칸[:, 480:545].argmax(0))) / 배율 - 정수리두께, 4))
    if 두.get('옆선') == '그림':
        줄들 = range(round(1.40 * 배율), round((두.get('턱끝') or 1.76 * 배율) - .02 * 배율))
        끝x = np.array([옆칸[y].argmax() for y in 줄들], float)
        매 = np.convolve(np.pad(끝x, 2, mode='edge'), [.1, .22, .36, .22, .1], 'valid')
        두['옆선'] = [[y, round(float(x), 2)] for y, x in zip(줄들, 매)]
    return d


def _눈금(그림, 처x, 처y, 배, 칸=10, 굵=50):
    D = ImageDraw.Draw(그림)
    for 처, 끝, 가로 in ((처x, 그림.width, True), (처y, 그림.height, False)):
        for v in range(-(-처 // 칸) * 칸, int(처 + 끝 / 배) + 1, 칸):
            p = (v - 처) * 배
            D.line([(p, 0), (p, 그림.height)] if 가로 else [(0, p), (그림.width, p)], fill=(0, 130, 60) if v % 굵 == 0 else (170, 200, 180))
            D.text((p + 1, 1) if 가로 else (1, p), str(v), fill=(200, 0, 0))
    return 그림


def 얼굴칸들(배율):
    k = 배율 / 280
    return {v: (int(512 - (205 if v == '옆' else 150) * k), int(.92 * 배율), int(512 + (75 if v == '옆' else 130) * k), int(.92 * 배율 + 320 * k)) for v in ('정면', '45도', '옆')}


def 눈금(그림들, 배율, 길):
    """피규어의 얼굴만 크게. 얼굴.json의 자리를 여기서 읽는다"""
    장 = []
    for v, c in 얼굴칸들(배율).items():
        g = 그림들[v].crop(c)
        장.append(_눈금(g.resize((g.width * 4, g.height * 4), 3), c[0], c[1], 4))
    판 = Image.new('RGB', (sum(g.width for g in 장), 장[0].height), 'white')
    x = 0
    for g in 장:
        판.paste(g, (x, 0))
        x += g.width
    판.save(길, quality=92)


def 원화눈금(원화, 눈, 배율, 길):
    """원화의 두 눈을 민머리의 두 눈 자리에 맞춰 크게 펴고 눈금을 넣는다"""
    (ax, ay), (bx, by) = sorted(눈)
    q = (bx - ax) / (.47 * 배율)
    x0, y0, x1, y1 = 512 - round(.42 * 배율), round(1.04 * 배율), 512 + round(.42 * 배율), round(1.88 * 배율)
    g = 원화.convert('RGB').transform(((x1 - x0) * 5, (y1 - y0) * 5), Image.AFFINE, (q / 5, 0, (ax + bx) / 2 + (x0 - 512) * q, 0, q / 5, (ay + by) / 2 + (y0 - 1.3 * 배율) * q), Image.BICUBIC, fillcolor=(255, 255, 255))
    _눈금(g, x0, y0, 5).save(길)


def 첫얼굴(원화, 눈, 배율, 찍은, 길):
    """왼쪽 원화, 오른쪽에 민머리의 정면과 45도. 원화는 두 눈의 자리를 민머리에 맞춘다"""
    칸, 장 = (int(512 - .85 * 배율), int(.2 * 배율), int(512 + .85 * 배율), int(2.4 * 배율)), []
    if 원화 is not None and 눈:
        (ax, ay), (bx, by) = sorted(눈)
        q = (bx - ax) / (.47 * 배율)
        장.append(원화.convert('RGB').transform((1024, 1024), Image.AFFINE, (q, 0, (ax + bx) / 2 - 512 * q, 0, q, (ay + by) / 2 - 1.3 * 배율 * q), Image.BICUBIC, fillcolor=(255, 255, 255)))
    장 = [g.crop(칸).resize(((칸[2] - 칸[0]) * 2, (칸[3] - 칸[1]) * 2), 3) for g in [*장, 찍은['정면'], 찍은['45도']]]
    판 = Image.new('RGB', (sum(g.width + 6 for g in 장), 장[0].height), 'white')
    for i, g in enumerate(장):
        판.paste(g, (i * (g.width + 6), 0))
    판.save(길, quality=92)
