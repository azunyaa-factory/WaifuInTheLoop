"""민머리의 얼굴이 피규어와 얼마나 맞는지 잰다. Blender 없이 돈다

재는 것은 옆선(옆 그림에서 눈 밑부터 턱까지의 앞 윤곽)뿐이다. 정면의 턱선은 목과 색이 같아 믿을 만하게 재지 못한다. 견줌 그림으로 본다
눈은 다시 그리지 않는다. 눈까지 맞춘 민머리를 받는다. 마지막 판단은 유저의 오케이다
"""
import numpy as np
from PIL import Image, ImageDraw

from 공통 import 기하


def 재기(깊이들, 그림들):
    """깊이들: {보기: 1024 얼굴 깊이}. 차이는 모두 px"""
    옆 = np.asarray(그림들['옆'], float)
    바탕 = np.median(옆[380:480, 60:160].reshape(-1, 3), 0)
    선 = []
    for y in range(372, 500, 6):
        피 = np.nonzero(np.abs(옆[y] - 바탕).max(1) > 26)[0]
        내 = np.nonzero(np.isfinite(깊이들['옆'][y]))[0]
        if len(피) and len(내):
            선.append([y, int(피[0]), int(내[0])])
    차 = round(float(np.median([abs(a - b) for _, a, b in 선])), 1) if 선 else None
    return {'옆선': 선, '옆선 차': 차}


def 견줌(그림들, 찍은, 값, 길):
    """왼쪽 피규어, 오른쪽 민머리. 빨간 선은 피규어의 옆선"""
    칸 = {'정면': (370, 130, 654, 540), '옆': (330, 130, 640, 540)}
    들 = []
    for v, c in 칸.items():
        들 += [그림들[v].crop(c), 찍은[v].crop(c)]
    판 = Image.new('RGB', (sum(i.size[0] for i in 들) * 3 // 2, 410 * 3 // 2), 'white')
    d, x = ImageDraw.Draw(판), 0
    for k, i in enumerate(들):
        i = i.resize((i.size[0] * 3 // 2, i.size[1] * 3 // 2), 3)
        판.paste(i, (x, 0))
        if k == 3:
            d.line([(x + (a - 330) * 1.5, (y - 130) * 1.5) for y, a, _ in 값['옆선']], fill=(230, 30, 30), width=2)
        x += i.size[0]
    판.save(길, quality=92)
