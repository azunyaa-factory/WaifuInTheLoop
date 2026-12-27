"""민머리의 겉면과 머리카락의 윤곽에서 다발이 놓일 면을 만든다. Blender 없이 돈다

받는 것: 머리.npz(민머리의 삼각형), 다발.json의 "윤곽"과 "꼬리통"(그림의 px)
내는 것: 받침.npz. 머리 = 두피, 덩어리 = 꼬리를 뺀 머리카락 전체의 매끈한 겉면, 꼬리통-이름 = 묶은 꼬리의 부피
"""
import numpy as np
from scipy import ndimage as nd

from 공통 import 셈
from 공통.받침면 import 각들, 높들, 둥근면, 방향들, 통면


def _윤곽(점, 배율):
    """[[가운데에서 옆으로 px, 그림 y], ...] → 높이각마다의 반지름"""
    p = np.array(점, float)
    a, z = p[:, 0] / 배율, 1 - p[:, 1] / 배율
    e, r = np.arctan2(z, a), np.hypot(a, z)
    o = np.argsort(e)
    return np.interp(높들, e[o], r[o])


def 만들기(삼각형, 계획, 배율):
    D = 방향들()
    r = 셈.광선(삼각형, D.reshape(-1, 3)).reshape(D.shape[:2])
    A = np.abs(np.degrees(각들))[:, None]
    E = np.degrees(높들)[None]
    P = D * r[..., None]
    귀 = (np.abs(P[..., 0]) > .44) & (np.abs(E) < 45) & (A > 60) & (A < 125) & (P[..., 2] < -.10)
    부 = lambda m, s: nd.gaussian_filter(m, s, mode=('wrap', 'nearest'))
    메 = np.where(귀 | (r < .05) | (r > .8), 0, 1.)                            # 귀와 어깨는 두피로 치지 않는다
    머리 = 부(np.where(메 > 0, r, 0), 2.5) / np.maximum(부(메, 2.5), 1e-3)
    머리 = 부(np.where(메 > 0, r, 머리), .7)
    나 = {'머리': 둥근면(머리)}
    윤 = 계획.get('윤곽')
    if 윤:                                                                  # 앞, 옆, 뒤의 윤곽을 타원으로 잇는다
        앞, 옆, 뒤 = (_윤곽(윤[k], 배율)[None] for k in ('앞', '옆', '뒤'))
        c, s = np.cos(각들)[:, None], np.sin(각들)[:, None]
        덩 = 1 / np.sqrt(c ** 2 / np.where(c > 0, 앞, 뒤) ** 2 + s ** 2 / 옆 ** 2)
    else:
        덩 = 머리 + .06
    나['덩어리'] = 둥근면(np.maximum(부(np.maximum(덩, 머리 + .012), 1.2), 머리 + .010))
    for 이름, 줄 in 계획.get('꼬리통', {}).items():
        나['꼬리통-' + 이름] = 통면(통표(줄, 배율))
        나['꼬리통-' + 이름 + '-거울'] = 통면(통표(줄, 배율) * [1, -1, 1, 1, 1])
    return 나


def 통표(줄, 배율):
    """[[y, 옆 그림의 앞, 뒤, 정면 그림의 안, 밖], ...]"""
    p = np.array(줄, float)
    x = lambda v: (v - 512) / 배율
    return np.stack([1 - p[:, 0] / 배율, (x(p[:, 3]) + x(p[:, 4])) / 2, (x(p[:, 1]) + x(p[:, 2])) / 2, (p[:, 4] - p[:, 3]) / 2 / 배율, (p[:, 2] - p[:, 1]) / 2 / 배율], 1)
