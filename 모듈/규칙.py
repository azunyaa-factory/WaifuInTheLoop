"""다발의 규칙을 본다: C나 S 하나까지, 폭은 한 번 늘었다 한 번 준다, 끝은 한 점. Blender 없이 돈다

긴 꼬리는 머리끈 위의 굽이와 덩어리에 붙은 데를 빼고, 떨어진 데만 센다(면의 "떨어짐" 뒤)
"""
import numpy as np

from 공통 import 기하


def 보기(면, 배율, 푼=()):
    G = 면['격자']
    나 = []
    if 면['끝열림']:
        return 나
    R = len(G)
    k = int(R * 면.get('떨어짐', 0))
    가 = G[k:, G.shape[1] // 2]
    for v in 기하.보기들 if 면['무리'] not in 푼 else ():                      # 눈에 보이는 방향에서 센다
        p = 기하.투영(가, v, 배율)[:, :2]
        if np.linalg.norm(p[-1] - p[0]) > 40 and 기하.휨수(p, 10) > 1:
            나.append(f'{v}에서 두 번 넘게 휜다')
    w = np.linalg.norm(G[:, -1] - G[:, 0], axis=1)
    k = max(k, *면['붙음'])                                                  # 이웃과 한 장인 위쪽은 폭을 따로 세지 않는다
    v = 기하.한봉우리(w[k:]) if R - k > 3 else w[k:]
    if np.abs(v - w[k:]).max() > .12 * w.max():
        나.append('폭이 두 번 는다')
    if w[-1] > .02 * w.max() + 1e-6:
        나.append('끝이 뾰족하지 않다')
    남 = 1 - 기하.길이표((G[:, 0] + G[:, -1]) / 2)
    if np.interp(-.08, -남, w) > .55 * np.interp(-.35, -남, w):
        나.append('끝이 끌처럼 뭉툭하다')
    return 나


def 모두(면들, 배율, 푼=()):
    """푼: C/S를 보지 않는 무리. 나눔부터의 꼬리에 쓴다"""
    return {m['이름']: r for m in 면들 if not m['거울'] for r in [보기(m, 배율, 푼)] if r}
